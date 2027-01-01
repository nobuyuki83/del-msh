use num_traits::AsPrimitive;
#[allow(clippy::too_many_arguments)]
pub fn render_texture_from_pix2tri<Index>(
    img_shape: (usize, usize),
    transform_ndc2world: &[f32; 16],
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f32; 3]],
    vtx2uv: &[[f32; 2]],
    pix2tri: &[Index],
    tex_shape: (usize, usize),
    tex_data: &[f32],
    interpolation: &crate::grid2::Interpolation,
) -> Vec<f32>
where
    Index: num_traits::PrimInt + AsPrimitive<usize>,
{
    let (width, height) = img_shape;
    let mut img = vec![0f32; height * width * 3];
    for ih in 0..height {
        for iw in 0..width {
            let (ray_org, ray_dir) =
                del_geo_core::mat4_col_major::ray_from_transform_ndc2world_and_pixel_coordinates(
                    (iw as f32 + 0.5, ih as f32 + 0.5),
                    &(img_shape.0 as f32, img_shape.1 as f32),
                    transform_ndc2world,
                );
            let i_tri = pix2tri[ih * width + iw];
            if i_tri == Index::max_value() {
                continue;
            }
            let i_tri: usize = i_tri.as_();
            let tri = crate::trimesh3::to_tri3(tri2vtx, vtx2xyz, i_tri);
            let Some((a, _bc)) = tri.intersection_against_ray(&ray_org, &ray_dir) else {
                continue;
            };
            let q = del_geo_core::vec3::axpy(a, &ray_dir, &ray_org);
            let bc = del_geo_core::tri3::to_barycentric_coords(tri.p0, tri.p1, tri.p2, &q);
            let uv0 = &vtx2uv[tri2vtx[i_tri][0]];
            let uv1 = &vtx2uv[tri2vtx[i_tri][1]];
            let uv2 = &vtx2uv[tri2vtx[i_tri][2]];
            let uv = [
                uv0[0] * bc[0] + uv1[0] * bc[1] + uv2[0] * bc[2],
                uv0[1] * bc[0] + uv1[1] * bc[1] + uv2[1] * bc[2],
            ];
            let pix = [
                uv[0] * tex_shape.0 as f32,
                (1. - uv[1]) * tex_shape.1 as f32,
            ];
            let res = match interpolation {
                crate::grid2::Interpolation::Nearest => {
                    crate::grid2::nearest_integer_center::<3>(&pix, &tex_shape, tex_data)
                }
                crate::grid2::Interpolation::Bilinear => {
                    crate::grid2::bilinear_integer_center::<3>(&pix, &tex_shape, tex_data)
                }
            };
            img[(ih * width + iw) * 3] = res[0];
            img[(ih * width + iw) * 3 + 1] = res[1];
            img[(ih * width + iw) * 3 + 2] = res[2];
        }
    }
    img
}

#[cfg(test)]
mod tests {
    use super::render_texture_from_pix2tri;
    use crate::grid2::Interpolation::{Bilinear, Nearest};
    use del_geo_core::mat4_col_major;

    #[test]
    fn test_texture_interpolation() {
        // The center ray hits with barycentric weights (1/4, 1/4, 1/2).
        // UV (1/8, 5/8) maps to (1/4, 3/4) in the 2x2 texture.
        let texture = [
            1., 0., 0., 0., 1., 0., // red, green
            0., 0., 1., 1., 1., 1., // blue, white
        ];
        let render = |interpolation| {
            render_texture_from_pix2tri(
                (1, 1),
                &mat4_col_major::from_identity(),
                &[[0, 1, 2]],
                &[[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]],
                &[[0., 0.5], [0.5, 0.5], [0., 0.75]],
                &[0usize],
                (2, 2),
                &texture,
                &interpolation,
            )
        };
        assert_eq!(render(Nearest), [0., 0., 1.]);
        assert_eq!(render(Bilinear), [0.375, 0.25, 0.75]);
    }

    #[test]
    fn test_raycast_trimesh3() -> anyhow::Result<()> {
        let (tri2vtx, vtx2xyz, vtx2uv) = {
            let mut obj = crate::io::wavefront_obj::WavefrontObj::<usize, f32>::new();
            obj.load("../asset/spot/spot_triangulated.obj")?;
            let (tri2vtx, xyz, uv) = obj.unified_xyz_uv_as_trimesh();
            assert_eq!(xyz.len(), uv.len());
            assert_eq!(tri2vtx.len() * 3, obj.idx2vtx_xyz.len());
            for (i, &v) in tri2vtx.as_flattened().iter().enumerate() {
                assert_eq!(xyz[v], obj.vtx2xyz[obj.idx2vtx_xyz[i]]);
                assert_eq!(uv[v], obj.vtx2uv[obj.idx2vtx_uv[i]]);
            }
            (tri2vtx, xyz, uv)
        };
        let img_shape = (448, 448);
        let projection = mat4_col_major::camera_perspective_blender(1., 24., 0.5, 3., true);
        let modelview = mat4_col_major::camera_external_blender(&[0., 0., 2.], 0., 0., 0.);
        let world2ndc = mat4_col_major::mult_mat_col_major(&projection, &modelview);
        let ndc2world = mat4_col_major::try_inverse(&world2ndc).unwrap();
        let node2tri_btree = crate::bvhnodes_morton::from_triangle_mesh(&tri2vtx, &vtx2xyz);
        let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
            0,
            &node2tri_btree,
            &tri2vtx,
            &vtx2xyz,
            None,
        );
        let mut pix2tri = vec![usize::MAX; img_shape.0 * img_shape.1];
        crate::pix2tri::pix2tri_by_raycast(
            &mut pix2tri,
            &tri2vtx,
            &vtx2xyz,
            &node2tri_btree,
            &node2aabb,
            img_shape,
            &ndc2world,
        );
        assert!(pix2tri.contains(&usize::MAX));
        assert!(pix2tri.iter().any(|&i| i < tri2vtx.len()));

        let out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(out)?;
        let normals = crate::pix2nrm::render_normalmap_from_pix2tri(
            img_shape, &modelview, &tri2vtx, &vtx2xyz, &pix2tri,
        );
        let mut depth = vec![0.; pix2tri.len()];
        crate::pix2depth::render_depth_bvh(
            img_shape,
            &mut depth,
            &ndc2world,
            &tri2vtx,
            &vtx2xyz,
            &node2tri_btree,
            &node2aabb,
        );
        for (i, &tri) in pix2tri.iter().enumerate() {
            let rgb = &normals[3 * i..3 * i + 3];
            if tri == usize::MAX {
                assert_eq!(rgb, &[0.; 3]);
                assert_eq!(depth[i], 0.);
            } else {
                let norm_sq: f32 = rgb.iter().map(|x| (2. * x - 1.).powi(2)).sum();
                assert!((norm_sq - 1.).abs() < 1.0e-5);
                assert!(depth[i] > 0. && depth[i] <= 1.);
            }
        }
        del_canvas::write_png_from_float_image(
            out.join("pix2tex__raycast_trimesh3__normalmap.png"),
            img_shape,
            3,
            &normals,
        )?;
        del_canvas::write_png_from_float_image(
            out.join("pix2tex__raycast_trimesh3__depth.png"),
            img_shape,
            1,
            &depth,
        )?;

        let (texture, tex_shape, channels) =
            del_canvas::load_image_as_float_array("../asset/spot/spot_texture.png")?;
        assert_eq!(channels, 3);
        for (mode, name) in [(Nearest, "nearest"), (Bilinear, "bilinear")] {
            let rgb = render_texture_from_pix2tri(
                img_shape, &ndc2world, &tri2vtx, &vtx2xyz, &vtx2uv, &pix2tri, tex_shape, &texture,
                &mode,
            );
            assert!(rgb.iter().all(|x| x.is_finite()));
            assert!(rgb.iter().any(|&x| x > 0.));
            del_canvas::write_png_from_float_image(
                out.join(format!("pix2tex__raycast_trimesh3__texture_{name}.png")),
                img_shape,
                3,
                &rgb,
            )?;
        }
        Ok(())
    }
}
