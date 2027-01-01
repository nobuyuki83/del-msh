use num_traits::AsPrimitive;

pub fn pix2tri_by_raycast<Index>(
    pix2tri: &mut [Index],
    tri2vtx: &[[Index; 3]],
    vtx2xyz: &[[f32; 3]],
    node2tri_btree: &[[Index; 3]],
    node2aabb: &[[f32; 6]],
    img_shape: (usize, usize), // (width, height)
    transform_ndc2world: &[f32; 16],
) where
    Index: num_traits::PrimInt + AsPrimitive<usize> + Sync + Send,
    usize: AsPrimitive<Index>,
{
    assert_eq!(pix2tri.len(), img_shape.0 * img_shape.1);
    let tri_for_pix = |i_pix: usize| -> Index {
        let i_h = i_pix / img_shape.0;
        let i_w = i_pix - i_h * img_shape.0;
        //
        let (ray_org, ray_dir) =
            del_geo_core::mat4_col_major::ray_from_transform_ndc2world_and_pixel_coordinates(
                (i_w as f32 + 0.5, i_h as f32 + 0.5),
                &(img_shape.0 as f32, img_shape.1 as f32),
                transform_ndc2world,
            );
        if let Some((_t, point)) = crate::trimesh3_intersection_ray::first_intersection_ray(
            &ray_org,
            &ray_dir,
            &crate::trimesh3_intersection_ray::TriMesh3WithBvhRef {
                tri2vtx,
                vtx2xyz,
                node2tri_btree,
                node2aabb,
            },
            0,
            f32::INFINITY,
        ) {
            point.i_tri.as_()
        } else {
            Index::max_value()
        }
    };
    use rayon::prelude::*;
    pix2tri
        .par_iter_mut()
        .enumerate()
        .for_each(|(i_pix, i_tri)| *i_tri = tri_for_pix(i_pix));
}

/// Linearly interpolate two vertices in homogeneous clip space at parameter `t`.
/// This preserves correct perspective when vertices are later divided by `hw`.
fn interp_hom(ndc_a: [f32; 3], hw_a: f32, ndc_b: [f32; 3], hw_b: f32, t: f32) -> ([f32; 3], f32) {
    let hw_c = hw_a + t * (hw_b - hw_a);
    let inv = 1.0 / hw_c;
    let ndc_c = [
        (ndc_a[0] * hw_a + t * (ndc_b[0] * hw_b - ndc_a[0] * hw_a)) * inv,
        (ndc_a[1] * hw_a + t * (ndc_b[1] * hw_b - ndc_a[1] * hw_a)) * inv,
        (ndc_a[2] * hw_a + t * (ndc_b[2] * hw_b - ndc_a[2] * hw_a)) * inv,
    ];
    (ndc_c, hw_c)
}

/// Rasterize one projected triangle given its NDC coordinates.
fn rasterize_projected_tri<Index>(
    pix2tri: &mut [Index],
    pix2depth: &mut [f32],
    img_shape: (usize, usize),
    i_tri_val: Index,
    ndc: [[f32; 3]; 3],
) where
    Index: Copy,
{
    let (width, height) = img_shape;
    let px: [[f32; 2]; 3] = [
        [
            (ndc[0][0] + 1.) * 0.5 * width as f32,
            (1. - ndc[0][1]) * 0.5 * height as f32,
        ],
        [
            (ndc[1][0] + 1.) * 0.5 * width as f32,
            (1. - ndc[1][1]) * 0.5 * height as f32,
        ],
        [
            (ndc[2][0] + 1.) * 0.5 * width as f32,
            (1. - ndc[2][1]) * 0.5 * height as f32,
        ],
    ];
    if px.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
        return;
    }
    let min_x = px[0][0].min(px[1][0]).min(px[2][0]);
    let max_x = px[0][0].max(px[1][0]).max(px[2][0]);
    let min_y = px[0][1].min(px[1][1]).min(px[2][1]);
    let max_y = px[0][1].max(px[1][1]).max(px[2][1]);
    if max_x < 0. || min_x >= width as f32 || max_y < 0. || min_y >= height as f32 {
        return;
    }
    for [ix, iy] in del_geo_core::tri2_scanline::TriangleScanlineIter::new(px[0], px[1], px[2]) {
        if ix < 0 || iy < 0 || ix >= width as i32 || iy >= height as i32 {
            continue;
        }
        let i_pix = iy as usize * width + ix as usize;
        let pix_center = [ix as f32 + 0.5, iy as f32 + 0.5];
        let Some((b0, b1, b2)) =
            del_geo_core::tri2::barycentric_coords(&px[0], &px[1], &px[2], &pix_center)
        else {
            continue;
        };
        const EPS: f32 = 1e-5;
        if b0 < -EPS || b1 < -EPS || b2 < -EPS {
            continue;
        }
        // NDC z is affine in screen space, so plain screen-space barycentrics are exact.
        let depth = b0 * ndc[0][2] + b1 * ndc[1][2] + b2 * ndc[2][2];
        if depth > pix2depth[i_pix] {
            pix2depth[i_pix] = depth;
            pix2tri[i_pix] = i_tri_val;
        }
    }
}

/// Sign of the homogeneous `w` of the points in front of the camera
///
/// This is the sign of `w` at a point on the near plane (NDC z = +1), i.e., the sign of the
/// `w` component of `M^{-1} * [0,0,1,1]`, obtained with Cramer's rule. The element `m[11]`
/// cannot be used for this because it depends on the view direction when `M` includes the view.
fn sign_w_in_front_of_camera(transform_world2ndc: &[f32; 16]) -> f32 {
    let m = transform_world2ndc.map(|v| v as f64);
    // determinant of the first three columns without the row that is not in the arguments
    let minor = |i: usize, j: usize, k: usize| {
        m[i] * (m[j + 4] * m[k + 8] - m[k + 4] * m[j + 8])
            - m[j] * (m[i + 4] * m[k + 8] - m[k + 4] * m[i + 8])
            + m[k] * (m[i + 4] * m[j + 8] - m[j + 4] * m[i + 8])
    };
    let (m0, m1, m2, m3) = (
        minor(1, 2, 3),
        minor(0, 2, 3),
        minor(0, 1, 3),
        minor(0, 1, 2),
    );
    let det = -m[12] * m0 + m[13] * m1 - m[14] * m2 + m[15] * m3;
    if (m3 - m2) * det < 0. {
        -1.
    } else {
        1.
    }
}

/// Rasterize triangles, keeping the one with the largest NDC z for each pixel.
///
/// * `img_shape` - (width, height)
/// * `transform_world2ndc` - column-major projection matrix, which may include the view.
///   The near plane must be at NDC z = +1, as in `camera_perspective_blender`.
pub fn pix2tri_by_rasterization<Index>(
    pix2tri: &mut [Index],
    pix2depth: &mut [f32],
    tri2vtx: &[[Index; 3]],
    vtx2xyz: &[[f32; 3]],
    img_shape: (usize, usize), // (width, height)
    transform_world2ndc: &[f32; 16],
) where
    Index: num_traits::PrimInt + AsPrimitive<usize> + Sync + Send,
    usize: AsPrimitive<Index>,
{
    assert_eq!(pix2tri.len(), img_shape.0 * img_shape.1);
    // `w` is constant for the orthographic projection.
    let is_ortho = [3, 7, 11].iter().all(|&i| transform_world2ndc[i] == 0.);
    // For perspective: hw * sign_w > 0 means "in front of camera".
    // Near-clip score c = hw * sign_w * (1 - ndc_z): c >= 0 means vertex is at or beyond
    // the near clip plane (valid).
    let sign_w = sign_w_in_front_of_camera(transform_world2ndc);
    for (i_tri, node2vtx) in tri2vtx.iter().enumerate() {
        let i0: usize = node2vtx[0].as_();
        let i1: usize = node2vtx[1].as_();
        let i2: usize = node2vtx[2].as_();
        let Some((ndc0, hw0)) =
            del_geo_core::mat4_col_major::transform_homogeneous(transform_world2ndc, &vtx2xyz[i0])
        else {
            continue;
        };
        let Some((ndc1, hw1)) =
            del_geo_core::mat4_col_major::transform_homogeneous(transform_world2ndc, &vtx2xyz[i1])
        else {
            continue;
        };
        let Some((ndc2, hw2)) =
            del_geo_core::mat4_col_major::transform_homogeneous(transform_world2ndc, &vtx2xyz[i2])
        else {
            continue;
        };

        // Skip any triangle with a vertex behind the camera plane.
        if !is_ortho && (hw0 * sign_w <= 0. || hw1 * sign_w <= 0. || hw2 * sign_w <= 0.) {
            continue;
        }

        let i_tri_val: Index = i_tri.as_();

        if is_ortho {
            // Orthographic: no near-clip homogeneous issue.
            rasterize_projected_tri(pix2tri, pix2depth, img_shape, i_tri_val, [ndc0, ndc1, ndc2]);
            continue;
        }

        // Near-clip scores (>= 0 means valid).
        let c0 = hw0 * sign_w * (1. - ndc0[2]);
        let c1 = hw1 * sign_w * (1. - ndc1[2]);
        let c2 = hw2 * sign_w * (1. - ndc2[2]);

        if c0 >= 0. && c1 >= 0. && c2 >= 0. {
            // All vertices at or beyond near clip: rasterize whole triangle.
            rasterize_projected_tri(pix2tri, pix2depth, img_shape, i_tri_val, [ndc0, ndc1, ndc2]);
        } else if c0 < 0. && c1 < 0. && c2 < 0. {
            // All vertices between camera and near clip: skip.
        } else {
            // Mixed: clip against the near plane.
            // clip_t(ca, cb) gives the parameter where c = 0 on edge a→b.
            let clip_t = |ca: f32, cb: f32| ca / (ca - cb);
            let v = [(ndc0, hw0, c0), (ndc1, hw1, c1), (ndc2, hw2, c2)];
            let n_valid = v.iter().filter(|&&(_, _, c)| c >= 0.).count();
            if n_valid == 1 {
                // 1 inside vertex → 1 output triangle.
                let (ia, ib, ic) = if v[0].2 >= 0. {
                    (0, 1, 2)
                } else if v[1].2 >= 0. {
                    (1, 0, 2)
                } else {
                    (2, 0, 1)
                };
                let (ndc_a, hw_a, ca) = v[ia];
                let (ndc_b, hw_b, cb) = v[ib];
                let (ndc_c, hw_c, cc) = v[ic];
                let (ndc_ab, _) = interp_hom(ndc_a, hw_a, ndc_b, hw_b, clip_t(ca, cb));
                let (ndc_ac, _) = interp_hom(ndc_a, hw_a, ndc_c, hw_c, clip_t(ca, cc));
                rasterize_projected_tri(
                    pix2tri,
                    pix2depth,
                    img_shape,
                    i_tri_val,
                    [ndc_a, ndc_ab, ndc_ac],
                );
            } else {
                // 2 inside vertices → 2 output triangles.
                let (ic, ia, ib) = if v[0].2 < 0. {
                    (0, 1, 2)
                } else if v[1].2 < 0. {
                    (1, 0, 2)
                } else {
                    (2, 0, 1)
                };
                let (ndc_c, hw_c, cc) = v[ic];
                let (ndc_a, hw_a, ca) = v[ia];
                let (ndc_b, hw_b, cb) = v[ib];
                let (ndc_ac, _) = interp_hom(ndc_a, hw_a, ndc_c, hw_c, clip_t(ca, cc));
                let (ndc_bc, _) = interp_hom(ndc_b, hw_b, ndc_c, hw_c, clip_t(cb, cc));
                rasterize_projected_tri(
                    pix2tri,
                    pix2depth,
                    img_shape,
                    i_tri_val,
                    [ndc_a, ndc_b, ndc_ac],
                );
                rasterize_projected_tri(
                    pix2tri,
                    pix2depth,
                    img_shape,
                    i_tri_val,
                    [ndc_b, ndc_bc, ndc_ac],
                );
            }
        }
    }
}

#[test]
fn test_pix2tri() {
    const IMG_RES: usize = 256;
    let path_dir_asset = std::path::Path::new("../asset/");
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    assert!(path_dir_asset.exists());
    assert!(path_dir_out.exists());

    let img_shape = (IMG_RES, IMG_RES);
    let (tri2vtx, vtx2xyz) =
        crate::io::wavefront_obj::load_tri_mesh(path_dir_asset.join("bunny_50k.obj"), Some(1.0))
            .unwrap();
    let node2tri_btree = crate::bvhnodes_morton::from_triangle_mesh(&tri2vtx, &vtx2xyz);
    let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
        0,
        &node2tri_btree,
        &tri2vtx,
        &vtx2xyz,
        None,
    );
    const NUM_ITR: usize = 4;
    for i_itr in 0..NUM_ITR {
        let transform_world2ndc = {
            let transform0 =
                del_geo_core::mat4_col_major::camera_perspective_blender(1.0, 35.0, 0.1, 3.0, true);
            let transform1 = del_geo_core::mat4_col_major::from_translate(&[
                0.0,
                0.0,
                -2.0 * ((NUM_ITR - i_itr - 1) as f32) / NUM_ITR as f32,
            ]);
            del_geo_core::mat4_col_major::mult_mat_col_major(&transform0, &transform1)
        };
        let transform_ndc2world =
            del_geo_core::mat4_col_major::try_inverse_with_pivot(&transform_world2ndc).unwrap();
        let pix2tri_raycast = {
            let mut pix2tri = vec![u32::MAX; IMG_RES * IMG_RES];
            pix2tri_by_raycast(
                &mut pix2tri,
                &tri2vtx,
                &vtx2xyz,
                &node2tri_btree,
                &node2aabb,
                img_shape,
                &transform_ndc2world,
            );
            pix2tri
        };
        let pix2tri_rasterization = {
            let mut pix2tri = vec![u32::MAX; IMG_RES * IMG_RES];
            let mut pix2depth = vec![f32::NEG_INFINITY; IMG_RES * IMG_RES];
            pix2tri_by_rasterization(
                &mut pix2tri,
                &mut pix2depth,
                &tri2vtx,
                &vtx2xyz,
                img_shape,
                &transform_world2ndc,
            );
            pix2tri
        };
        // Foreground/background must agree exactly; specific triangle identity may differ
        // by at most a handful of pixels at shared edges (boundary tie-breaking differs
        // between 2D rasterization and 3D ray casting).
        let mut num_mismatch = 0usize;
        pix2tri_raycast
            .iter()
            .zip(pix2tri_rasterization.iter())
            .for_each(|(i_tri_raycast, i_tri_rasterization)| {
                let ray_bg = *i_tri_raycast == u32::MAX;
                let rst_bg = *i_tri_rasterization == u32::MAX;
                assert_eq!(ray_bg, rst_bg, "foreground/background mismatch");
                if i_tri_raycast != i_tri_rasterization {
                    num_mismatch += 1;
                }
            });
        assert!(
            num_mismatch <= 10,
            "too many triangle-identity mismatches: {num_mismatch}"
        );
        let pix2rgb = pix2tri_raycast
            //let pix2rgb = pix2tri_rasterization
            .iter()
            .map(|&i_tri| {
                if i_tri == u32::MAX {
                    [0., 0., 0.]
                } else {
                    let d = (i_tri as f32) / tri2vtx.len() as f32;
                    del_canvas::colormap::apply_colormap(
                        d,
                        0.,
                        1.,
                        del_canvas::colormap::COLORMAP_JET,
                    )
                }
            })
            .collect::<Vec<_>>();
        del_canvas::write_png_from_float_image(
            path_dir_out.join(format!("pix2tri__pix2tri__{i_itr}.png")),
            img_shape,
            3,
            pix2rgb.as_flattened(),
        )
        .unwrap()
    }
}

/// The rasterization must agree with the ray casting for any camera direction.
/// The near plane cuts the bunny (`dist` 1.0) or the camera is inside of it (`dist` 0.1).
#[test]
fn test_pix2tri_rotated_camera() {
    const IMG_RES: usize = 128;
    let img_shape = (IMG_RES, IMG_RES);
    let (tri2vtx, vtx2xyz) =
        crate::io::wavefront_obj::load_tri_mesh("../asset/bunny_1k.obj", Some(1.0)).unwrap();
    let node2tri_btree = crate::bvhnodes_morton::from_triangle_mesh(&tri2vtx, &vtx2xyz);
    let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
        0,
        &node2tri_btree,
        &tri2vtx,
        &vtx2xyz,
        None,
    );
    use del_geo_core::mat4_col_major;
    for (dist, near) in [(2.0, 0.1), (1.0, 0.9), (0.1, 0.05)] {
        for i_azimuth in 0..12 {
            // the cosine and sine are exact at the multiples of 90 degrees
            let (c, s) = match i_azimuth {
                0 => (1f32, 0f32),
                3 => (0., 1.),
                6 => (-1., 0.),
                9 => (0., -1.),
                _ => {
                    let theta = i_azimuth as f32 * std::f32::consts::PI / 6.;
                    (theta.cos(), theta.sin())
                }
            };
            #[rustfmt::skip]
            let rot_y = [
                c, 0., -s, 0.,
                0., 1., 0., 0.,
                s, 0., c, 0.,
                0., 0., 0., 1.,
            ];
            let projection = mat4_col_major::camera_perspective_blender(1.0, 35.0, near, 5.0, true);
            let translation = mat4_col_major::from_translate(&[0.0, 0.0, -dist]);
            let view = mat4_col_major::mult_mat_col_major(&translation, &rot_y);
            let world2ndc = mat4_col_major::mult_mat_col_major(&projection, &view);
            let ndc2world = mat4_col_major::try_inverse_with_pivot(&world2ndc).unwrap();
            let mut pix2tri_raycast = vec![u32::MAX; IMG_RES * IMG_RES];
            pix2tri_by_raycast(
                &mut pix2tri_raycast,
                &tri2vtx,
                &vtx2xyz,
                &node2tri_btree,
                &node2aabb,
                img_shape,
                &ndc2world,
            );
            assert!(pix2tri_raycast.iter().any(|&i_tri| i_tri != u32::MAX));
            // the sign of a homogeneous matrix has no meaning
            for world2ndc in [world2ndc, world2ndc.map(|v| -v)] {
                let mut pix2tri = vec![u32::MAX; IMG_RES * IMG_RES];
                let mut pix2depth = vec![f32::NEG_INFINITY; IMG_RES * IMG_RES];
                pix2tri_by_rasterization(
                    &mut pix2tri,
                    &mut pix2depth,
                    &tri2vtx,
                    &vtx2xyz,
                    img_shape,
                    &world2ndc,
                );
                let num_mismatch = pix2tri
                    .iter()
                    .zip(&pix2tri_raycast)
                    .filter(|(a, b)| a != b)
                    .count();
                assert!(
                    num_mismatch <= 10,
                    "dist: {dist}, azimuth: {}, mismatch: {num_mismatch}",
                    i_azimuth * 30
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn interpolate<Index, Real>(
    (img_w, img_h): (usize, usize),
    pix2tri: &[Index],
    tri2vtx: &[[Index; 3]],
    vtx2xyz: &[[Real; 3]],
    num_vdim: usize,
    vtx2val: &[Real],
    transform_ndc2world: &[Real; 16],
    pix2val: &mut [Real],
) where
    Index: AsPrimitive<usize> + num_traits::PrimInt + Sync + Send,
    Real: num_traits::Float + Send + 'static + std::marker::Sync,
    usize: AsPrimitive<Real>,
{
    assert_eq!(pix2tri.len(), img_w * img_h);
    assert!(num_vdim > 0);
    assert_eq!(vtx2xyz.len(), vtx2val.len() / num_vdim);
    assert_eq!(pix2val.len(), img_w * img_h * num_vdim);
    let one = Real::one();
    let half = one / (one + one);
    use rayon::prelude::*;
    pix2tri
        .par_iter()
        .zip(pix2val.par_chunks_mut(num_vdim))
        .enumerate()
        .for_each(|(i_pix, (&i_tri, val)): (usize, (&Index, &mut [Real]))| {
            if i_tri == Index::max_value() {
                return;
            }
            let i_h = i_pix / img_w;
            let i_w = i_pix - i_h * img_w;
            let (ray_org, ray_dir) =
                del_geo_core::mat4_col_major::ray_from_transform_ndc2world_and_pixel_coordinates(
                    (i_w.as_() + half, i_h.as_() + half),
                    &(img_w.as_(), img_h.as_()),
                    transform_ndc2world,
                );
            let i0 = tri2vtx[i_tri.as_()][0].as_();
            let i1 = tri2vtx[i_tri.as_()][1].as_();
            let i2 = tri2vtx[i_tri.as_()][2].as_();
            let p0 = &vtx2xyz[i0];
            let p1 = &vtx2xyz[i1];
            let p2 = &vtx2xyz[i2];
            let (_q, bc) = del_geo_core::tri3::intersection_plane_of_tri3_against_line(
                p0, p1, p2, &ray_org, &ray_dir,
            );
            for i_vdim in 0..num_vdim {
                val[i_vdim] = bc[0] * vtx2val[i0 * num_vdim + i_vdim]
                    + bc[1] * vtx2val[i1 * num_vdim + i_vdim]
                    + bc[2] * vtx2val[i2 * num_vdim + i_vdim];
            }
        });
}

#[allow(clippy::too_many_arguments)]
pub fn interpolate_bwd<Index, Real>(
    (img_w, img_h): (usize, usize),
    pix2tri: &[Index],
    tri2vtx: &[[Index; 3]],
    vtx2xyz: &[[Real; 3]],
    num_vdim: usize,
    vtx2val: &[Real],
    transform_ndc2world: &[Real; 16],
    dldw_pix2val: &[Real],
    dldw_vtx2xyz: &mut [[Real; 3]],
    dldw_vtx2val: &mut [Real],
) where
    Index: AsPrimitive<usize> + num_traits::PrimInt + Sync + Send + std::fmt::Debug,
    Real: num_traits::Float + 'static,
    usize: AsPrimitive<Real>,
{
    assert_eq!(pix2tri.len(), img_w * img_h);
    assert!(num_vdim > 0);
    assert_eq!(vtx2val.len() / num_vdim, vtx2xyz.len());
    assert_eq!(dldw_vtx2xyz.len(), vtx2xyz.len());
    assert_eq!(dldw_vtx2val.len() / num_vdim, vtx2xyz.len());
    let one = Real::one();
    let half = one / (one + one);
    let zero = Real::zero();
    for i_pix in 0..img_w * img_h {
        let i_tri = pix2tri[i_pix];
        if i_tri == Index::max_value() {
            continue;
        }
        let i_w = i_pix % img_w;
        let i_h = i_pix / img_w;
        let (ray_org, ray_dir) =
            del_geo_core::mat4_col_major::ray_from_transform_ndc2world_and_pixel_coordinates(
                (i_w.as_() + half, i_h.as_() + half),
                &(img_w.as_(), img_h.as_()),
                transform_ndc2world,
            );
        let i0 = tri2vtx[i_tri.as_()][0].as_();
        let i1 = tri2vtx[i_tri.as_()][1].as_();
        let i2 = tri2vtx[i_tri.as_()][2].as_();
        let p0 = &vtx2xyz[i0];
        let p1 = &vtx2xyz[i1];
        let p2 = &vtx2xyz[i2];
        let (mut dldw_bc0, mut dldw_bc1, mut dldw_bc2) = (zero, zero, zero);
        for i_vdim in 0..num_vdim {
            dldw_bc0 = dldw_bc0
                + vtx2val[i0 * num_vdim + i_vdim] * dldw_pix2val[i_pix * num_vdim + i_vdim];
            dldw_bc1 = dldw_bc1
                + vtx2val[i1 * num_vdim + i_vdim] * dldw_pix2val[i_pix * num_vdim + i_vdim];
            dldw_bc2 = dldw_bc2
                + vtx2val[i2 * num_vdim + i_vdim] * dldw_pix2val[i_pix * num_vdim + i_vdim];
        }
        dldw_bc1 = dldw_bc1 - dldw_bc0;
        dldw_bc2 = dldw_bc2 - dldw_bc0;
        let (_t, bc1, bc2, dldw_p0, dldw_p1, dldw_p2) =
            del_geo_core::tri3::intersection_against_line_bwd_wrt_tri(
                p0, p1, p2, &ray_org, &ray_dir, zero, dldw_bc1, dldw_bc2,
            );
        let bc0 = one - bc1 - bc2;
        for i_dim in 0..3 {
            dldw_vtx2xyz[i0][i_dim] = dldw_vtx2xyz[i0][i_dim] + dldw_p0[i_dim];
            dldw_vtx2xyz[i1][i_dim] = dldw_vtx2xyz[i1][i_dim] + dldw_p1[i_dim];
            dldw_vtx2xyz[i2][i_dim] = dldw_vtx2xyz[i2][i_dim] + dldw_p2[i_dim];
        }
        for i_vdim in 0..num_vdim {
            dldw_vtx2val[i0 * num_vdim + i_vdim] = dldw_vtx2val[i0 * num_vdim + i_vdim]
                + dldw_pix2val[i_pix * num_vdim + i_vdim] * bc0;
            dldw_vtx2val[i1 * num_vdim + i_vdim] = dldw_vtx2val[i1 * num_vdim + i_vdim]
                + dldw_pix2val[i_pix * num_vdim + i_vdim] * bc1;
            dldw_vtx2val[i2 * num_vdim + i_vdim] = dldw_vtx2val[i2 * num_vdim + i_vdim]
                + dldw_pix2val[i_pix * num_vdim + i_vdim] * bc2;
        }
    }
}

#[test]
fn test_interpolate() {
    const IMG_RES: usize = 128;
    type Real = f64;
    use num_traits::Zero;
    let img_shape = (IMG_RES, IMG_RES);
    //    let (tri2vtx, vtx2xyz, transform_world2ndc, dxyz) = geometry(0.);
    let (tri2vtx, vtx2xyz0) = crate::trimesh3_primitive::torus_zup::<u32, Real>(1.3, 0.4, 64, 32);
    let vtx2xyz0 = {
        let transform0 = del_geo_core::mat4_col_major::from_rot_x(1.15);
        let transform1 = del_geo_core::mat4_col_major::from_translate(&[0.01, 0.61, 0.03]);
        let transform = del_geo_core::mat4_col_major::mult_mat_col_major(&transform1, &transform0);
        crate::vtx2xyz::transform_homogeneous(&vtx2xyz0, &transform)
    };
    let transform_world2ndc = del_geo_core::mat4_col_major::from_diagonal(0.5, 0.5, 0.5, 1.0);
    let transform_ndc2world: [Real; 16] =
        del_geo_core::mat4_col_major::try_inverse_with_pivot(&transform_world2ndc).unwrap();
    let pix2tri = {
        let vtx2xyz0: Vec<_> = vtx2xyz0
            .iter()
            .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
            .collect();
        let node2tri_btree = crate::bvhnodes_morton::from_triangle_mesh(&tri2vtx, &vtx2xyz0);
        let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
            0,
            &node2tri_btree,
            &tri2vtx,
            &vtx2xyz0,
            None,
        );
        let mut pix2tri = vec![u32::MAX; IMG_RES * IMG_RES];
        let transform_ndc2world: [f32; 16] = std::array::from_fn(|i| transform_ndc2world[i] as f32);
        pix2tri_by_raycast(
            &mut pix2tri,
            &tri2vtx,
            &vtx2xyz0,
            &node2tri_btree,
            &node2aabb,
            img_shape,
            &transform_ndc2world,
        );
        pix2tri
    };
    use rand::RngExt;
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let num_vdim = 4;
    let dldw_pix2val: Vec<_> = (0..img_shape.0 * img_shape.1 * num_vdim)
        .map(|_| rng.random_range(-1. ..1.))
        .collect();
    let vtx2val0: Vec<_> = (0..vtx2xyz0.len() * num_vdim)
        .map(|_| rng.random_range(-1. ..1.))
        .collect();
    let mut pix2val0 = vec![Real::zero(); img_shape.0 * img_shape.1 * num_vdim];
    interpolate(
        img_shape,
        &pix2tri,
        &tri2vtx,
        &vtx2xyz0,
        num_vdim,
        &vtx2val0,
        &transform_ndc2world,
        &mut pix2val0,
    );
    let loss0: Real = pix2val0
        .iter()
        .zip(dldw_pix2val.iter())
        .map(|(v, w)| v * w)
        .sum();
    let mut dldw_vtx2xyz = vec![Real::zero(); vtx2xyz0.len() * 3];
    let mut dldw_vtx2val = vec![Real::zero(); vtx2val0.len()];
    interpolate_bwd(
        img_shape,
        &pix2tri,
        &tri2vtx,
        &vtx2xyz0,
        num_vdim,
        &vtx2val0,
        &transform_ndc2world,
        &dldw_pix2val,
        dldw_vtx2xyz.as_chunks_mut::<3>().0,
        &mut dldw_vtx2val,
    );
    {
        let mut max_difference = 0.0;
        let mut max_signal = 0.0;
        let eps = 1.0e-8;
        for i_vtx in 0..vtx2xyz0.len() {
            for i_dim in 0..3 {
                let mut vtx2xyz1 = vtx2xyz0.clone();
                vtx2xyz1[i_vtx][i_dim] += eps;
                let mut pix2val1 = vec![Real::zero(); img_shape.0 * img_shape.1 * num_vdim];
                interpolate(
                    img_shape,
                    &pix2tri,
                    &tri2vtx,
                    &vtx2xyz1,
                    num_vdim,
                    &vtx2val0,
                    &transform_ndc2world,
                    &mut pix2val1,
                );
                let loss1: Real = pix2val1
                    .iter()
                    .zip(dldw_pix2val.iter())
                    .map(|(v, w)| v * w)
                    .sum();
                let diff_num = (loss1 - loss0) / eps;
                let diff_ana = dldw_vtx2xyz[i_vtx * 3 + i_dim];
                //println!("{} {} --> {} {}", i_vtx, i_dim, diff_num, diff_ana);
                max_difference = (diff_num - diff_ana).abs().max(max_difference);
                max_signal = diff_num.abs().max(max_signal);
            }
        }
        //dbg!(max_difference / max_signal);
        assert!(
            max_difference / max_signal < 3.0e-5,
            "{}",
            max_difference / max_signal
        );
    }
    {
        let mut max_difference = 0.0;
        let mut max_signal = 0.0;
        let eps = 1.0e-7;
        for i_vtx in 0..vtx2xyz0.len() {
            for i_vdim in 0..num_vdim {
                let mut vtx2val1 = vtx2val0.clone();
                vtx2val1[i_vtx * num_vdim + i_vdim] += eps;
                let mut pix2val1 = vec![Real::zero(); img_shape.0 * img_shape.1 * num_vdim];
                interpolate(
                    img_shape,
                    &pix2tri,
                    &tri2vtx,
                    &vtx2xyz0,
                    num_vdim,
                    &vtx2val1,
                    &transform_ndc2world,
                    &mut pix2val1,
                );
                let loss1: Real = pix2val1
                    .iter()
                    .zip(dldw_pix2val.iter())
                    .map(|(v, w)| v * w)
                    .sum();
                let diff_num = (loss1 - loss0) / eps;
                let diff_ana = dldw_vtx2val[i_vtx * num_vdim + i_vdim];
                //println!("{} {} --> {} {}", i_vtx, i_vdim, diff_num, diff_ana);
                max_difference = (diff_num - diff_ana).abs().max(max_difference);
                max_signal = diff_num.abs().max(max_signal);
            }
        }
        // dbg!(max_difference / max_signal);
        assert!(
            max_difference / max_signal < 1.2e-7,
            "{}",
            max_difference / max_signal
        );
    }
}
