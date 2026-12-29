struct Neighbour {
    i_cnt: usize,
    is_horizontal: bool,
    list_i_pix: [usize; 5],
    list_pos_c: [[f32; 2]; 5],
}

impl Neighbour {
    /// The index of the pixel outside the image is `usize::MAX`
    fn new(i_pix: usize, (img_width, img_height): (usize, usize), is_horizontal: bool) -> Self {
        let (iw1, ih1) = (i_pix % img_width, i_pix / img_width);
        let pix = |is_in_image: bool, i_pix: usize| if is_in_image { i_pix } else { usize::MAX };
        let list_i_pix = [
            i_pix,                                        // c
            pix(iw1 > 0, i_pix.wrapping_sub(1)),          // w
            pix(iw1 + 1 < img_width, i_pix + 1),          // e
            pix(ih1 > 0, i_pix.wrapping_sub(img_width)),  // s
            pix(ih1 + 1 < img_height, i_pix + img_width), // n
        ];
        let list_pos_c = [
            [iw1 as f32 + 0.5, ih1 as f32 + 0.5], // c
            [iw1 as f32 - 0.5, ih1 as f32 + 0.5], // w
            [iw1 as f32 + 1.5, ih1 as f32 + 0.5], // e
            [iw1 as f32 + 0.5, ih1 as f32 - 0.5], // s
            [iw1 as f32 + 0.5, ih1 as f32 + 1.5], // n
        ];
        Neighbour {
            i_cnt: 0,
            list_i_pix,
            list_pos_c,
            is_horizontal,
        }
    }
}

impl Iterator for Neighbour {
    type Item = (usize, [f32; 2], usize, [f32; 2]);
    fn next(&mut self) -> Option<Self::Item> {
        if self.i_cnt >= 4 {
            return None;
        }
        let list_index = if self.is_horizontal {
            [(0, 1), (1, 0), (0, 2), (2, 0)]
        } else {
            [(0, 3), (3, 0), (0, 4), (4, 0)]
        };
        let (idx0, idx1) = list_index[self.i_cnt];
        let i_pix0 = self.list_i_pix[idx0];
        let i_pix1 = self.list_i_pix[idx1];
        let c0 = self.list_pos_c[idx0];
        let c1 = self.list_pos_c[idx1];
        self.i_cnt += 1;
        Some((i_pix0, c0, i_pix1, c1))
    }
}

/// Pixels in the image on the line segment, one for each column or row
///
/// This includes the pixel next to the end of the segment to make the contour connected.
/// `del_geo_core::edge2::overlapping_pixels_dda` is not used here because it adds that pixel
/// even if it is outside the image, where the index is the one of an unrelated pixel.
fn pixels_on_edge(
    (img_w, img_h): (usize, usize),
    q0: &[f32; 2],
    q1: &[f32; 2],
) -> impl Iterator<Item = usize> {
    let d = del_geo_core::vec2::sub(q1, q0);
    let len = d[0].abs().max(d[1].abs());
    // the direction is not defined for the edge with zero length
    let num_pix = if len > 0. { len as usize + 2 } else { 0 };
    let (x0, y0) = (q0[0], q0[1]);
    (0..num_pix).filter_map(move |i| {
        let x = x0 + d[0] / len * i as f32;
        let y = y0 + d[1] / len * i as f32;
        let is_in_image = x >= 0. && x < img_w as f32 && y >= 0. && y < img_h as f32;
        is_in_image.then_some(y as usize * img_w + x as usize)
    })
}

/// Call `f(i_edge, i_pix, j_pix, ratio)` for each blending
/// `pix2vout[i_pix] = ratio * pix2vin[i_pix] + (1 - ratio) * pix2vin[j_pix]`.
///
/// If `f` is called several times for the same `i_pix`, the last one is effective.
fn for_each_blend(
    cedge2vtx: &[[u32; 2]],
    vtx2xyz: &[[f32; 3]],
    transform_world2pix: &[f32; 16],
    img_shape: (usize, usize),
    pix2tri: &[u32],
    mut f: impl FnMut(usize, usize, usize, f32),
) {
    for (i_edge, node2vtx) in cedge2vtx.iter().enumerate() {
        use del_geo_core::vec3::Vec3;
        let (i0_vtx, i1_vtx) = (node2vtx[0], node2vtx[1]);
        let q0 = vtx2xyz[i0_vtx as usize]
            .transform_homogeneous(transform_world2pix)
            .unwrap()
            .0
            .xy();
        let q1 = vtx2xyz[i1_vtx as usize]
            .transform_homogeneous(transform_world2pix)
            .unwrap()
            .0
            .xy();
        let v01 = del_geo_core::vec2::sub(&q1, &q0);
        let is_horizontal = v01[0].abs() < v01[1].abs();
        for i_pix in pixels_on_edge(img_shape, &q0, &q1) {
            for (i_pix0, c0, i_pix1, c1) in Neighbour::new(i_pix, img_shape, is_horizontal) {
                if i_pix0 == usize::MAX || i_pix1 == usize::MAX {
                    continue; // outside the image
                }
                if pix2tri[i_pix0] == u32::MAX || pix2tri[i_pix1] != u32::MAX {
                    continue;
                }
                // pix1 is background, pix0 is foreground
                let Some((rc, _re)) = del_geo_core::edge2::intersection_edge2(&c0, &c1, &q1, &q0)
                else {
                    continue;
                };
                assert!((0. ..=1.0).contains(&rc));
                if rc < 0.5 {
                    f(i_edge, i_pix0, i_pix1, 0.5 + rc);
                } else {
                    f(i_edge, i_pix1, i_pix0, 1.5 - rc);
                }
            }
        }
    }
}

pub fn antialias(
    cedge2vtx: &[[u32; 2]],
    vtx2xyz: &[[f32; 3]],
    transform_world2pix: &[f32; 16],
    img_shape: (usize, usize),
    pix2tri: &[u32],
    pix2vin: &[f32],
    pix2vout: &mut [f32],
) {
    for_each_blend(
        cedge2vtx,
        vtx2xyz,
        transform_world2pix,
        img_shape,
        pix2tri,
        |_i_edge, i_pix, j_pix, ratio| {
            pix2vout[i_pix] = ratio * pix2vin[i_pix] + (1.0 - ratio) * pix2vin[j_pix];
        },
    );
}

/// Backward of [`antialias`] for the input image, where the geometry is fixed.
/// See [`bwd_antialias`] for the gradient of the vertex positions.
/// * `dldw_pix2vin` - the gradient is added to this array
pub fn bwd_antialias_pix2vin(
    cedge2vtx: &[[u32; 2]],
    vtx2xyz: &[[f32; 3]],
    transform_world2pix: &[f32; 16],
    img_shape: (usize, usize),
    pix2tri: &[u32],
    dldw_pix2vout: &[f32],
    dldw_pix2vin: &mut [f32],
) {
    // keep only the last blending of each pixel, as the forward does
    let mut pix2blend: Vec<Option<(usize, f32)>> = vec![None; pix2tri.len()];
    for_each_blend(
        cedge2vtx,
        vtx2xyz,
        transform_world2pix,
        img_shape,
        pix2tri,
        |_i_edge, i_pix, j_pix, ratio| pix2blend[i_pix] = Some((j_pix, ratio)),
    );
    for (i_pix, blend) in pix2blend.iter().enumerate() {
        let dldv = dldw_pix2vout[i_pix];
        if let &Some((j_pix, ratio)) = blend {
            dldw_pix2vin[i_pix] += ratio * dldv;
            dldw_pix2vin[j_pix] += (1.0 - ratio) * dldv;
        } else {
            dldw_pix2vin[i_pix] += dldv;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn bwd_antialias(
    cedge2vtx: &[[u32; 2]],
    vtx2xyz: &[[f32; 3]],
    dldw_vtx2xyz: &mut [[f32; 3]],
    transform_world2pix: &[f32; 16],
    img_shape: (usize, usize),
    pix2val: &[f32],
    dldw_pix2val: &[f32],
    pix2tri: &[u32],
) {
    use del_geo_core::mat2x3_col_major;
    use del_geo_core::mat3_col_major;
    use del_geo_core::mat4_col_major;
    // the pair of the edge and the pixel to blend with that is effective for each pixel
    let mut pix2writer: Vec<Option<(usize, usize)>> = vec![None; pix2tri.len()];
    for_each_blend(
        cedge2vtx,
        vtx2xyz,
        transform_world2pix,
        img_shape,
        pix2tri,
        |i_edge, i_pix, j_pix, _ratio| pix2writer[i_pix] = Some((i_edge, j_pix)),
    );
    for (i_edge, node2vtx) in cedge2vtx.iter().enumerate() {
        use del_geo_core::vec3::Vec3;
        let (i0_vtx, i1_vtx) = (node2vtx[0], node2vtx[1]);
        let p0 = &vtx2xyz[i0_vtx as usize];
        let p1 = &vtx2xyz[i1_vtx as usize];
        let q0 = p0
            .transform_homogeneous(transform_world2pix)
            .unwrap()
            .0
            .xy();
        let q1 = p1
            .transform_homogeneous(transform_world2pix)
            .unwrap()
            .0
            .xy();
        let v01 = del_geo_core::vec2::sub(&q1, &q0);
        let is_horizontal = v01[0].abs() < v01[1].abs();
        for i_pix in pixels_on_edge(img_shape, &q0, &q1) {
            let hoge = Neighbour::new(i_pix, img_shape, is_horizontal);
            for (i_pix0, c0, i_pix1, c1) in hoge {
                if i_pix0 == usize::MAX || i_pix1 == usize::MAX {
                    continue; // outside the image
                }
                if pix2tri[i_pix0] == u32::MAX || pix2tri[i_pix1] != u32::MAX {
                    continue;
                } // zero in && one out
                let Some((rc, _re)) = del_geo_core::edge2::intersection_edge2(&c0, &c1, &q1, &q0)
                else {
                    continue;
                };
                // ---------------------------------
                assert!((0. ..=1.0).contains(&rc));
                let (i_pix, j_pix) = if rc < 0.5 {
                    (i_pix0, i_pix1)
                } else {
                    (i_pix1, i_pix0)
                };
                if pix2writer[i_pix] != Some((i_edge, j_pix)) {
                    continue; // overwritten in the forward
                }
                pix2writer[i_pix] = None; // do not count the same blending twice
                let dv = pix2val[i_pix0] - pix2val[i_pix1];
                let dldr0 = dldw_pix2val[i_pix] * dv;
                let (_dlc0, _dlc1, dldq1, dldq0) =
                    del_geo_core::edge2::dldw_intersection_edge2(&c0, &c1, &q1, &q0, dldr0, 0.0);
                let dqdp0 = mat4_col_major::jacobian_transform(transform_world2pix, p0);
                let dqdp1 = mat4_col_major::jacobian_transform(transform_world2pix, p1);
                let dqdp0 = mat3_col_major::to_mat2x3_col_major_xy(&dqdp0);
                let dqdp1 = mat3_col_major::to_mat2x3_col_major_xy(&dqdp1);
                let dldp0 = mat2x3_col_major::vec3_from_mult_transpose_vec2(&dqdp0, &dldq0);
                let dldp1 = mat2x3_col_major::vec3_from_mult_transpose_vec2(&dqdp1, &dldq1);
                use del_geo_core::vec3::Vec3;
                dldw_vtx2xyz[i0_vtx as usize].add_in_place(&dldp0);
                dldw_vtx2xyz[i1_vtx as usize].add_in_place(&dldp1);
            }
        }
    }
}

#[test]
fn test_bwd_antialias() -> anyhow::Result<()> {
    use del_geo_core::{mat3_col_major, mat4_col_major, vec3::Vec3};
    use rand::{RngExt, SeedableRng};

    let mesh = crate::trimesh3_primitive::sphere_yup::<u32, f32>(0.8, 64, 64);
    let tri2vtx = &mesh.tri2vtx;
    let vtx2xyz = &mesh.vtx2xyz;
    let img_shape = (96, 96);
    let projection = mat4_col_major::camera_perspective_blender(1., 24., 0.3, 10., true);
    let modelview = mat4_col_major::camera_external_blender(&[0., 0., 2.], 0., 0., 0.);
    let world2ndc = mat4_col_major::mult_mat_col_major(&projection, &modelview);
    let world2pix = |shape| {
        let ndc2pix = mat3_col_major::from_transform_ndc2pix(shape);
        let ndc2pix = mat4_col_major::from_mat3_col_major_adding_z(&ndc2pix);
        mat4_col_major::mult_mat_col_major(&ndc2pix, &world2ndc)
    };
    let transform = world2pix(img_shape);
    let pix2tri = {
        let node2tri_btree = crate::bvhnodes_morton::from_triangle_mesh(tri2vtx, vtx2xyz);
        let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
            0,
            &node2tri_btree,
            tri2vtx,
            vtx2xyz,
            None,
        );
        let mut pix2tri = vec![u32::MAX; img_shape.0 * img_shape.1];
        crate::pix2tri::pix2tri_by_raycast(
            &mut pix2tri,
            tri2vtx,
            vtx2xyz,
            &node2tri_btree,
            &node2aabb,
            img_shape,
            &mat4_col_major::try_inverse(&world2ndc).unwrap(),
        );
        pix2tri
    };
    let contour = {
        let edges = crate::edge2vtx::from_triangle_mesh(tri2vtx, vtx2xyz.len());
        let edge2tri = crate::edge2elem::from_edge2vtx_of_tri2vtx(&edges, tri2vtx, vtx2xyz.len());
        crate::edge2vtx::contour_for_triangle_mesh(tri2vtx, vtx2xyz, &world2ndc, &edges, &edge2tri)
    };
    // Differentiate only the antialiasing step, holding visibility and contour topology fixed.
    let pix2vin: Vec<f32> = pix2tri
        .iter()
        .map(|&i| if i == u32::MAX { 0. } else { 1. })
        .collect();
    let render = |xyz: &[[f32; 3]]| {
        let mut pix2vout = pix2vin.clone();
        antialias(
            &contour,
            xyz,
            &transform,
            img_shape,
            &pix2tri,
            &pix2vin,
            &mut pix2vout,
        );
        pix2vout
    };
    {
        let out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(out)?;
        let normals = crate::pix2nrm::render_normalmap_from_pix2tri(
            img_shape, &modelview, tri2vtx, vtx2xyz, &pix2tri,
        );
        let image = render(vtx2xyz);
        assert!(image.iter().any(|&v| v > 0. && v < 1.));
        del_canvas::write_png_from_float_image(
            out.join("antialias__bwd_antialias__normalmap.png"),
            img_shape,
            3,
            &normals,
        )?;
        del_canvas::write_png_from_float_image(
            out.join("antialias__bwd_antialias__lowres.png"),
            img_shape,
            1,
            &image,
        )?;
        let rgb: Vec<_> = image.iter().flat_map(|&v| [v; 3]).collect();
        let (shape, mut enlarged) = del_canvas::expand_image(img_shape, &rgb, 3, 9);
        let transform = world2pix(shape);
        for edge in &contour {
            let [p, q] = edge.map(|i| {
                vtx2xyz[i as usize]
                    .transform_homogeneous(&transform)
                    .unwrap()
                    .0
                    .xy()
            });
            del_canvas::rasterize::line2::draw_dda_pixel_coordinate(
                enlarged.as_chunks_mut::<3>().0,
                shape.0,
                &p,
                &q,
                [0., 1., 1.],
            );
        }
        del_canvas::write_png_from_float_image(
            out.join("antialias__bwd_antialias__hires.png"),
            shape,
            3,
            &enlarged,
        )?;
    }

    // L = dot(antialias(xyz), weights). Accumulate in f64 to resolve small changes in L.
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let weights: Vec<f32> = pix2tri.iter().map(|_| rng.random()).collect();
    let loss = |xyz: &[[f32; 3]]| {
        render(xyz)
            .iter()
            .zip(&weights)
            .map(|(&v, &w)| f64::from(v) * f64::from(w))
            .sum::<f64>()
    };
    let mut gradient = vec![[0.; 3]; vtx2xyz.len()];
    bwd_antialias(
        &contour,
        vtx2xyz,
        &mut gradient,
        &transform,
        img_shape,
        &pix2vin,
        &weights,
        &pix2tri,
    );
    let vertices: std::collections::BTreeSet<_> = contour.iter().flatten().copied().collect();
    let eps = 8.0e-4;
    let mut xyz = vtx2xyz.clone();
    let mut passed = 0;
    for &v in &vertices {
        let i = v as usize;
        for k in 0..3 {
            let x = vtx2xyz[i][k];
            xyz[i][k] = x + eps;
            let plus = loss(&xyz);
            xyz[i][k] = x - eps;
            let minus = loss(&xyz);
            xyz[i][k] = x;
            let numerical = (plus - minus) / (2. * f64::from(eps));
            let analytical = f64::from(gradient[i][k]);
            let ratio = (numerical - analytical).abs() / (analytical.abs() + 0.1);
            if ratio < 0.08 {
                passed += 1;
            }
        }
    }
    // A perturbation can change which pixels the projected contour crosses.
    let total = vertices.len() * 3;
    println!("Antialias gradient checks passed: {passed}/{total}");
    assert!(
        passed * 100 > total * 85,
        "{passed}/{total} gradient checks passed"
    );
    Ok(())
}

/// Rotated rectangle in the pixel coordinates, which is a loop of four edges.
/// Returns `vtx2xyz` and `pix2tri`, which is zero inside the rectangle.
#[cfg(test)]
fn rectangle(
    center: [f32; 2],
    half_size: [f32; 2],
    angle: f32,
    (img_w, img_h): (usize, usize),
) -> (Vec<[f32; 3]>, Vec<u32>) {
    let (s, c) = angle.sin_cos();
    let vtx2xyz = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]
        .map(|[x, y]: [f32; 2]| [x * half_size[0], y * half_size[1]])
        .map(|[x, y]| [center[0] + c * x - s * y, center[1] + s * x + c * y, 0.])
        .to_vec();
    let pix2tri = (0..img_w * img_h)
        .map(|i_pix| {
            let x = (i_pix % img_w) as f32 + 0.5 - center[0];
            let y = (i_pix / img_w) as f32 + 0.5 - center[1];
            let is_inside =
                (c * x + s * y).abs() < half_size[0] && (c * y - s * x).abs() < half_size[1];
            if is_inside {
                0
            } else {
                u32::MAX
            }
        })
        .collect();
    (vtx2xyz, pix2tri)
}

/// The result should be the same as the one with the larger image except at the border,
/// where the pixels outside the image are not available.
#[test]
fn test_antialias_at_image_border() {
    use rand::{RngExt, SeedableRng};
    const PAD: usize = 40; // the rectangles are inside the larger image
    let (img_w, img_h) = (24, 17);
    let (img_w1, img_h1) = (img_w + PAD * 2, img_h + PAD * 2);
    let cedge2vtx = [[0, 1], [1, 2], [2, 3], [3, 0]];
    let translation = |d: f32| {
        let mut m = del_geo_core::mat4_col_major::from_identity::<f32>();
        (m[12], m[13]) = (d, d);
        m
    };
    let occupancy = |pix2tri: &[u32]| -> Vec<f32> {
        let f = |&i: &u32| if i == u32::MAX { 0. } else { 1. };
        pix2tri.iter().map(f).collect()
    };
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let mut num_changed = 0;
    for i_case in 0..500 {
        let center = [rng.random_range(0. ..24.), rng.random_range(0. ..17.)];
        let half_size = [rng.random_range(1. ..25.), rng.random_range(1. ..18.)];
        // include the rectangles whose edges are parallel to the border
        let angle = if i_case % 4 == 0 {
            0.
        } else {
            rng.random_range(0. ..3.)
        };
        let run = |shape: (usize, usize), pad: f32, pix2weight: &[f32]| {
            let center1 = center.map(|v| v + pad);
            let (_, pix2tri) = rectangle(center1, half_size, angle, shape);
            let (vtx2xyz, _) = rectangle(center, half_size, angle, (0, 0));
            let transform = translation(pad);
            let pix2vin = occupancy(&pix2tri);
            let mut pix2vout = pix2vin.clone();
            antialias(
                &cedge2vtx,
                &vtx2xyz,
                &transform,
                shape,
                &pix2tri,
                &pix2vin,
                &mut pix2vout,
            );
            let mut dldw_vtx2xyz = vec![[0f32; 3]; 4];
            bwd_antialias(
                &cedge2vtx,
                &vtx2xyz,
                &mut dldw_vtx2xyz,
                &transform,
                shape,
                &pix2vin,
                pix2weight,
                &pix2tri,
            );
            (pix2vin, pix2vout, dldw_vtx2xyz)
        };
        let mut weight = vec![0f32; img_w * img_h];
        let mut weight1 = vec![0f32; img_w1 * img_h1];
        let interior: Vec<(usize, usize)> = (1..img_h - 1)
            .flat_map(|ih| (1..img_w - 1).map(move |iw| (iw, ih)))
            .map(|(iw, ih)| (ih * img_w + iw, (ih + PAD) * img_w1 + iw + PAD))
            .collect();
        for &(i_pix, i_pix1) in &interior {
            weight[i_pix] = rng.random();
            weight1[i_pix1] = weight[i_pix];
        }
        let (vin, vout, grad) = run((img_w, img_h), 0., &weight);
        let (_, vout1, grad1) = run((img_w1, img_h1), PAD as f32, &weight1);
        for &(i_pix, i_pix1) in &interior {
            let (v, v1) = (vout[i_pix], vout1[i_pix1]);
            assert!((v - v1).abs() < 1.0e-3, "case {i_case}, {i_pix}: {v} {v1}");
            num_changed += usize::from(v != vin[i_pix]);
        }
        for (g, g1) in grad.as_flattened().iter().zip(grad1.as_flattened()) {
            assert!(
                (g - g1).abs() < 1.0e-3 * (1. + g1.abs()),
                "case {i_case}: {grad:?} {grad1:?}"
            );
        }
    }
    assert!(num_changed > 1000);
}

#[test]
fn test_antialias_zero_length_edge() {
    let (mut vtx2xyz, pix2tri) = rectangle([4., 4.], [2., 2.], 0.3, (8, 8));
    vtx2xyz[1] = vtx2xyz[0];
    let pix2vin = vec![0f32; 64];
    let mut pix2vout = pix2vin.clone();
    let transform = del_geo_core::mat4_col_major::from_identity::<f32>();
    antialias(
        &[[0, 1]],
        &vtx2xyz,
        &transform,
        (8, 8),
        &pix2tri,
        &pix2vin,
        &mut pix2vout,
    );
    assert_eq!(pix2vin, pix2vout);
}

/// The antialiasing is linear for the input image `v`. Hence, `w.(A v) = (A^T w).v`
#[test]
fn test_bwd_antialias_pix2vin() {
    use rand::{RngExt, SeedableRng};
    let img_shape = (24, 17);
    let num_pix = img_shape.0 * img_shape.1;
    let cedge2vtx = [[0, 1], [1, 2], [2, 3], [3, 0]];
    let transform = del_geo_core::mat4_col_major::from_identity::<f32>();
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let (mut num_changed, mut num_overwritten) = (0, 0);
    for i_case in 0..500 {
        let center = [rng.random_range(0. ..24.), rng.random_range(0. ..17.)];
        // include thin rectangles where several edges write to the same pixel
        let half_size = [rng.random_range(0.6..12.), rng.random_range(0.6..9.)];
        let angle = rng.random_range(0. ..3.);
        let (vtx2xyz, pix2tri) = rectangle(center, half_size, angle, img_shape);
        let pix2vin: Vec<f32> = (0..num_pix).map(|_| rng.random_range(-1. ..1.)).collect();
        let weight: Vec<f32> = (0..num_pix).map(|_| rng.random_range(-1. ..1.)).collect();
        let mut pix2vout = pix2vin.clone();
        antialias(
            &cedge2vtx,
            &vtx2xyz,
            &transform,
            img_shape,
            &pix2tri,
            &pix2vin,
            &mut pix2vout,
        );
        let mut grad = vec![0f32; num_pix];
        bwd_antialias_pix2vin(
            &cedge2vtx, &vtx2xyz, &transform, img_shape, &pix2tri, &weight, &mut grad,
        );
        let dot = |a: &[f32], b: &[f32]| -> f64 {
            let f = |(&a, &b): (&f32, &f32)| f64::from(a) * f64::from(b);
            a.iter().zip(b).map(f).sum()
        };
        let (fwd, bwd) = (dot(&weight, &pix2vout), dot(&grad, &pix2vin));
        assert!((fwd - bwd).abs() < 1.0e-4, "case {i_case}: {fwd} {bwd}");
        num_changed += pix2vin
            .iter()
            .zip(&pix2vout)
            .filter(|(a, b)| a != b)
            .count();
        let mut pix2ratio = std::collections::HashMap::new();
        for_each_blend(
            &cedge2vtx,
            &vtx2xyz,
            &transform,
            img_shape,
            &pix2tri,
            |_i_edge, i_pix, j_pix, ratio| {
                let old = pix2ratio.insert(i_pix, (j_pix, ratio));
                num_overwritten += usize::from(old.is_some_and(|v| v != (j_pix, ratio)));
            },
        );
    }
    assert!(num_changed > 1000 && num_overwritten > 100);
}

/// Compare the gradient of the vertices with the finite difference,
/// where several edges write to the same pixel.
#[test]
fn test_bwd_antialias_overwritten_pixels() {
    use rand::{RngExt, SeedableRng};
    let img_shape = (24, 17);
    let num_pix = img_shape.0 * img_shape.1;
    let cedge2vtx = [[0, 1], [1, 2], [2, 3], [3, 0]];
    let transform = del_geo_core::mat4_col_major::from_identity::<f32>();
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let (mut num_checked, mut num_passed) = (0, 0);
    for _ in 0..500 {
        let center = [rng.random_range(8. ..16.), rng.random_range(6. ..11.)];
        let half_size = [rng.random_range(2. ..6.), rng.random_range(0.5..0.9)];
        let angle = rng.random_range(0. ..3.);
        let (vtx2xyz, pix2tri) = rectangle(center, half_size, angle, img_shape);
        let mut pix2count = vec![0; num_pix];
        for_each_blend(
            &cedge2vtx,
            &vtx2xyz,
            &transform,
            img_shape,
            &pix2tri,
            |_i_edge, i_pix, _j_pix, _ratio| pix2count[i_pix] += 1,
        );
        // look at only the pixels where the blending is overwritten
        let weight: Vec<f32> = pix2count
            .iter()
            .map(|&c| if c > 1 { rng.random_range(0.5..1.) } else { 0. })
            .collect();
        let pix2vin: Vec<f32> = pix2tri
            .iter()
            .map(|&i| if i == u32::MAX { 0. } else { 1. })
            .collect();
        let loss = |xyz: &[[f32; 3]]| -> f64 {
            let mut vout = pix2vin.clone();
            antialias(
                &cedge2vtx, xyz, &transform, img_shape, &pix2tri, &pix2vin, &mut vout,
            );
            let f = |(&a, &b): (&f32, &f32)| f64::from(a) * f64::from(b);
            vout.iter().zip(&weight).map(f).sum()
        };
        let mut grad = vec![[0f32; 3]; 4];
        bwd_antialias(
            &cedge2vtx, &vtx2xyz, &mut grad, &transform, img_shape, &pix2vin, &weight, &pix2tri,
        );
        let eps = 2.0e-3;
        let l0 = loss(&vtx2xyz);
        for (i, k) in (0..4).flat_map(|i| [(i, 0), (i, 1)]) {
            let diff = |d: f32| {
                let mut xyz = vtx2xyz.clone();
                xyz[i][k] += d;
                (loss(&xyz) - l0) / f64::from(xyz[i][k] - vtx2xyz[i][k])
            };
            let (d0, d1) = (diff(eps), diff(-eps));
            if (d0 - d1).abs() > 0.02 || (d0 + d1).abs() < 0.1 {
                continue; // the crossing changes, or the gradient is too small
            }
            num_checked += 1;
            num_passed += usize::from((0.5 * (d0 + d1) - f64::from(grad[i][k])).abs() < 0.02);
        }
    }
    println!("{num_passed}/{num_checked}");
    assert!(num_checked > 300);
    assert!(num_passed * 100 >= num_checked * 99);
}
