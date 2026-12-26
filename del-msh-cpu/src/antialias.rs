struct Neighbour {
    i_cnt: usize,
    is_horizontal: bool,
    list_i_pix: [usize; 5],
    list_pos_c: [[f32; 2]; 5],
}

impl Neighbour {
    fn new(i_pix: usize, img_width: usize, is_horizontal: bool) -> Self {
        let (iw1, ih1) = (i_pix % img_width, i_pix / img_width);
        let list_i_pix = [
            ih1 * img_width + iw1,       // c
            ih1 * img_width + iw1 - 1,   // w
            ih1 * img_width + iw1 + 1,   // e
            (ih1 - 1) * img_width + iw1, // s
            (ih1 + 1) * img_width + iw1, // n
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
pub fn antialias(
    cedge2vtx: &[[u32; 2]],
    vtx2xyz: &[[f32; 3]],
    transform_world2pix: &[f32; 16],
    img_shape: (usize, usize),
    pix2tri: &[u32],
    pix2vin: &[f32],
    pix2vout: &mut [f32],
) {
    for node2vtx in cedge2vtx {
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
        let list_pix = del_geo_core::edge2::overlapping_pixels_dda(img_shape, &q0, &q1);
        for &i_pix in list_pix.iter() {
            let hoge = Neighbour::new(i_pix, img_shape.0, is_horizontal);
            for (i_pix0, c0, i_pix1, c1) in hoge {
                if pix2tri[i_pix0] == u32::MAX || pix2tri[i_pix1] != u32::MAX {
                    continue;
                }
                // pix1 is background, pix0 is foreground
                let Some((rc, _re)) = del_geo_core::edge2::intersection_edge2(&c0, &c1, &q1, &q0)
                else {
                    continue;
                };
                assert!((0. ..1.0).contains(&rc));
                if rc < 0.5 {
                    let r0 = 0.5 + rc;
                    pix2vout[i_pix0] = r0 * pix2vin[i_pix0] + (1.0 - r0) * pix2vin[i_pix1];
                } else {
                    let r0 = rc - 0.5;
                    pix2vout[i_pix1] = r0 * pix2vin[i_pix0] + (1.0 - r0) * pix2vin[i_pix1];
                }
            }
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
    for node2vtx in cedge2vtx {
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
        let list_pix = del_geo_core::edge2::overlapping_pixels_dda(img_shape, &q0, &q1);
        for &i_pix in list_pix.iter() {
            let hoge = Neighbour::new(i_pix, img_shape.0, is_horizontal);
            for (i_pix0, c0, i_pix1, c1) in hoge {
                if pix2tri[i_pix0] == u32::MAX || pix2tri[i_pix1] != u32::MAX {
                    continue;
                } // zero in && one out
                let Some((rc, _re)) = del_geo_core::edge2::intersection_edge2(&c0, &c1, &q1, &q0)
                else {
                    continue;
                };
                // ---------------------------------
                assert!((0. ..=1.0).contains(&rc));
                let dv = pix2val[i_pix0] - pix2val[i_pix1];
                let dldr0 = if rc < 0.5 {
                    dldw_pix2val[i_pix0] * dv
                } else {
                    dldw_pix2val[i_pix1] * dv
                };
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
