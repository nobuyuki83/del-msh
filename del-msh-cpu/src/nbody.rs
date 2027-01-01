pub trait Model {
    fn eval(&self, pos_relative: &[f32; 3], rhs: &[f32; 3]) -> [f32; 3];
}

pub enum NBodyModel {
    ScreenedPoison { lambda: f32, sqrt_lambda: f32 },
    Elastic { nu: f32, a: f32, b: f32 },
}

impl NBodyModel {
    pub fn screened_poisson(lambda: f32) -> Self {
        let sqrt_lambda = lambda.sqrt();
        Self::ScreenedPoison {
            lambda,
            sqrt_lambda,
        }
    }

    pub fn elastic(nu: f32) -> Self {
        let a = 1. / (4. * std::f32::consts::PI);
        let b = a / (4. * (1. - nu));
        Self::Elastic { nu, a, b }
    }

    fn eval(&self, r: &[f32; 3], rhs_j: &[f32; 3], eps: f32) -> [f32; 3] {
        self.eval_kernel(r, rhs_j, eps, false)
    }

    fn eval_kernel(&self, r: &[f32; 3], rhs_j: &[f32; 3], eps: f32, preweighted: bool) -> [f32; 3] {
        match self {
            NBodyModel::ScreenedPoison { sqrt_lambda, .. } => {
                let dist_squared = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                let r_eps = (dist_squared + eps * eps).sqrt();
                let norm = if preweighted {
                    1.
                } else {
                    eps / (-eps / sqrt_lambda).exp()
                };
                let k = norm * (-r_eps / sqrt_lambda).exp() / r_eps;
                del_geo_core::vec3::scale(rhs_j, k)
            }
            NBodyModel::Elastic { a, b, .. } => {
                let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                let r_eps = (r2 + eps * eps).sqrt();
                let r_eps_inv = 1. / r_eps;
                let r_eps3_inv = 1. / (r_eps * r_eps * r_eps);
                let norm = (if preweighted { 1. } else { eps }) / (1.5 * a - b);
                let coeff_i = norm * ((a - b) * r_eps_inv + 0.5 * a * eps * eps * r_eps3_inv);
                let coeff_rr_t = norm * b * r_eps3_inv;
                let dot_rg = r[0] * rhs_j[0] + r[1] * rhs_j[1] + r[2] * rhs_j[2];
                [
                    coeff_i * rhs_j[0] + coeff_rr_t * dot_rg * r[0],
                    coeff_i * rhs_j[1] + coeff_rr_t * dot_rg * r[1],
                    coeff_i * rhs_j[2] + coeff_rr_t * dot_rg * r[2],
                ]
            }
        }
    }
}

pub struct ScreenedPoison {
    eps: f32,
    norm: f32,
    sqrt_lambda: f32,
}

impl ScreenedPoison {
    pub fn new(lambda: f32, eps: f32) -> Self {
        let sqrt_lambda = lambda.sqrt();
        let norm = eps / (-eps / sqrt_lambda).exp(); // normalization factor
        ScreenedPoison {
            eps,
            norm,
            sqrt_lambda,
        }
    }
}

impl Model for ScreenedPoison {
    fn eval(&self, r: &[f32; 3], rhs_j: &[f32; 3]) -> [f32; 3] {
        let dist_squared = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        let r_eps = (dist_squared + self.eps * self.eps).sqrt();
        let k = self.norm * (-r_eps / self.sqrt_lambda).exp() / r_eps;
        del_geo_core::vec3::scale(rhs_j, k)
    }
}

pub struct Elastic {
    eps: f32,
    norm: f32,
    a: f32,
    b: f32,
}

impl Elastic {
    pub fn new(nu: f32, eps: f32) -> Self {
        let a = 1. / (4. * std::f32::consts::PI);
        let b = a / (4. * (1. - nu));
        let norm = eps / (1.5 * a - b);
        Elastic { eps, norm, a, b }
    }
}

impl Model for Elastic {
    fn eval(&self, r: &[f32; 3], rhs_j: &[f32; 3]) -> [f32; 3] {
        let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        let r_eps = (r2 + self.eps * self.eps).sqrt();
        let r_eps_inv = 1. / r_eps;
        let r_eps3_inv = 1. / (r_eps * r_eps * r_eps);
        let coeff_i = self.norm
            * ((self.a - self.b) * r_eps_inv + 0.5 * self.a * self.eps * self.eps * r_eps3_inv);
        let coeff_rr_t = self.norm * self.b * r_eps3_inv;
        let dot_rg = r[0] * rhs_j[0] + r[1] * rhs_j[1] + r[2] * rhs_j[2];
        [
            coeff_i * rhs_j[0] + coeff_rr_t * dot_rg * r[0],
            coeff_i * rhs_j[1] + coeff_rr_t * dot_rg * r[1],
            coeff_i * rhs_j[2] + coeff_rr_t * dot_rg * r[2],
        ]
    }
}

/// Kernel distribution radius of the source points
#[derive(Clone, Copy, Debug)]
pub enum Radius<'a> {
    /// the same radius for all the source points
    Fixed(f32),
    /// one radius per source point
    PerVertex(&'a [f32]),
}

impl Radius<'_> {
    /// radius of the `j_vtx`-th source point
    pub fn at(&self, j_vtx: usize) -> f32 {
        match self {
            Radius::Fixed(rad) => *rad,
            Radius::PerVertex(vtx2rad) => vtx2rad[j_vtx],
        }
    }

    /// Adaptive nodes use the unregularized kernel with preweighted source sums.
    pub fn far_field(&self, _dist_world: f32) -> f32 {
        match self {
            Radius::Fixed(rad) => *rad,
            Radius::PerVertex(_) => 0.,
        }
    }
}

pub fn filter_bruteforce(
    model: &NBodyModel,
    wtx2co: &[[f32; 3]],
    wtx2lhs: &mut [[f32; 3]],
    vtx2co: &[[f32; 3]],
    vtx2rhs: &[[f32; 3]],
    radius: Radius,
) {
    let num_wtx = wtx2co.len();
    let num_vtx = vtx2co.len();
    assert_eq!(vtx2rhs.len(), num_vtx);
    assert_eq!(wtx2lhs.len(), num_wtx);
    if let Radius::PerVertex(vtx2rad) = radius {
        assert_eq!(vtx2rad.len(), num_vtx);
    }
    for i_wtx in 0..num_wtx {
        let mut result = [0f32; 3];
        let co_i = &wtx2co[i_wtx];
        for j_vtx in 0..num_vtx {
            let co_j = &vtx2co[j_vtx];
            use del_geo_core::vec3;
            let xyz_diff = vec3::sub(co_i, co_j);
            let rhs_j = &vtx2rhs[j_vtx];
            let lhs_i = model.eval(&xyz_diff, rhs_j, radius.at(j_vtx));
            vec3::add_in_place(&mut result, &lhs_i);
        }
        wtx2lhs[i_wtx] = result;
    }
}

pub struct Octree<'a> {
    pub onodes: &'a [[u32; 9]],
    pub onode2center: &'a [[f32; 3]],
    pub onode2depth: &'a [u32],
}

/// For fixed radii, sum the original source vectors in `onode2rhs`.
/// For per-vertex radii, weight each vector before summing by its radius
/// (elastic) or by `radius * exp(radius / sqrt(lambda))` (screened Poisson).
/// Leaf interactions always use the original `vtx2rhs`.
#[allow(clippy::too_many_arguments)]
pub fn filter_acceleration(
    model: &NBodyModel,
    vtx2xyz: &[[f32; 3]],
    vtx2rhs: &[[f32; 3]],
    wtx2xyz: &[[f32; 3]],
    wtx2lhs: &mut [[f32; 3]],
    transform_world2unit: &[f32; 16],
    octree: Octree,
    idx2jdx_offset: &[u32],
    jdx2vtx: &[u32],
    onode2gcunit: &[[f32; 3]],
    onode2rhs: &[[f32; 3]],
    theta: f32,
    radius: Radius,
) {
    let transform_unit2world =
        del_geo_core::mat4_col_major::try_inverse_with_pivot(transform_world2unit).unwrap();
    let num_vtx = vtx2xyz.len();
    assert_eq!(vtx2rhs.len(), num_vtx);
    if let Radius::PerVertex(vtx2rad) = radius {
        assert_eq!(vtx2rad.len(), num_vtx);
    }
    let num_wtx = wtx2xyz.len();
    assert_eq!(wtx2lhs.len(), num_wtx);
    let num_onode = onode2gcunit.len();
    assert_eq!(octree.onodes.len(), num_onode);
    assert_eq!(octree.onode2depth.len(), num_onode);
    assert_eq!(octree.onode2center.len(), num_onode);
    #[allow(clippy::too_many_arguments)]
    fn get_force(
        model: &NBodyModel,
        vtx2xyz: &[[f32; 3]],
        vtx2rhs: &[[f32; 3]],
        radius: Radius,
        pos_i_world: &[f32; 3],
        lhs_i: &mut [f32; 3],
        pos_i_unit: &[f32; 3],
        j_onode: usize,
        onodes: &[[u32; 9]],
        onode2center: &[[f32; 3]],
        onode2depth: &[u32],
        onode2cogunit: &[[f32; 3]],
        onode2rhs: &[[f32; 3]],
        theta: f32,
        transform_unit2world: [f32; 16],
        idx2jdx_offset: &[u32],
        jdx2vtx: &[u32],
    ) {
        let num_onode = onode2center.len();
        let num_vtx = vtx2xyz.len();
        assert_eq!(vtx2rhs.len(), num_vtx);
        assert_eq!(jdx2vtx.len(), num_vtx);
        assert!(j_onode < num_onode);
        let center_unit = &onode2center[j_onode];
        let cog_unit = onode2cogunit[j_onode];
        let celllen_unit = 1.0 / (1 << onode2depth[j_onode]) as f32;
        let dist_unit = del_geo_core::edge3::length(pos_i_unit, &cog_unit);
        let delta_unit = del_geo_core::edge3::length(center_unit, &cog_unit);
        if dist_unit - delta_unit > 0. && celllen_unit < (dist_unit - delta_unit) * theta {
            // cell is enough far
            let (pos_cog_world, _hw) = del_geo_core::mat4_col_major::transform_homogeneous(
                &transform_unit2world,
                &cog_unit,
            )
            .unwrap();
            let pos_relative_world = del_geo_core::vec3::sub(pos_i_world, &pos_cog_world);
            let dist_world = del_geo_core::vec3::norm(&pos_relative_world);
            let rhs_j = &onode2rhs[j_onode];
            let force_i = model.eval_kernel(
                &pos_relative_world,
                rhs_j,
                radius.far_field(dist_world),
                matches!(radius, Radius::PerVertex(_)),
            );
            lhs_i[0] += force_i[0];
            lhs_i[1] += force_i[1];
            lhs_i[2] += force_i[2];
            return;
        }
        for j_child in 0..8 {
            let j_onode_child = onodes[j_onode][1 + j_child];
            if j_onode_child == u32::MAX {
                continue;
            }
            let j_onode_child = j_onode_child as usize;
            if j_onode_child >= num_onode {
                let idx = j_onode_child - num_onode;
                for jdx in idx2jdx_offset[idx]..idx2jdx_offset[idx + 1] {
                    let j_vtx = jdx2vtx[jdx as usize] as usize;
                    let pos_j_world = &vtx2xyz[j_vtx];
                    let pos_relative_world = del_geo_core::vec3::sub(pos_i_world, pos_j_world);
                    let rhs_j = &vtx2rhs[j_vtx];
                    let res = model.eval(&pos_relative_world, rhs_j, radius.at(j_vtx));
                    lhs_i[0] += res[0];
                    lhs_i[1] += res[1];
                    lhs_i[2] += res[2];
                }
            } else {
                get_force(
                    model,
                    vtx2xyz,
                    vtx2rhs,
                    radius,
                    pos_i_world,
                    lhs_i,
                    pos_i_unit,
                    j_onode_child,
                    onodes,
                    onode2center,
                    onode2depth,
                    onode2cogunit,
                    onode2rhs,
                    theta,
                    transform_unit2world,
                    idx2jdx_offset,
                    jdx2vtx,
                );
            }
        }
    }
    for i_wtx in 0..num_wtx {
        let pos_world = &wtx2xyz[i_wtx];
        let (pos_unit, _hw) =
            del_geo_core::mat4_col_major::transform_homogeneous(transform_world2unit, pos_world)
                .unwrap();
        get_force(
            model,
            vtx2xyz,
            vtx2rhs,
            radius,
            pos_world,
            &mut wtx2lhs[i_wtx],
            &pos_unit,
            0,
            octree.onodes,
            octree.onode2center,
            octree.onode2depth,
            onode2gcunit,
            onode2rhs,
            theta,
            transform_unit2world,
            idx2jdx_offset,
            jdx2vtx,
        );
    }
}

#[test]
fn test_screened_poisson_with_duplicate_points() -> anyhow::Result<()> {
    use crate::quad_oct_tree;
    use del_geo_core::{mat4_col_major, vec3::Vec3};
    use rand::{RngExt, SeedableRng};

    let vtx2xyz = {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        let mut xyz: Vec<[f32; 3]> = (0..1000)
            .map(|_| {
                [
                    3.0 * rng.random::<f32>() - 1.0,
                    5.0 * rng.random::<f32>() - 2.0,
                    2.0 * rng.random::<f32>() - 3.0,
                ]
            })
            .collect();
        // Repeated positions share a Morton code but have independent source vectors.
        for _ in 0..500 {
            let i = 3 * rng.random_range(0..xyz.len() / 3);
            xyz.extend_from_within(i..i + 3);
        }
        xyz
    };
    let num_vtx = vtx2xyz.len();
    let vtx2rhs: Vec<[f32; 3]> = {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        (0..num_vtx)
            .map(|_| std::array::from_fn(|_| rng.random::<f32>() * 2.0 - 1.0))
            .collect()
    };
    let model = NBodyModel::screened_poisson(10.0);
    let radius = Radius::Fixed(1.0e-3);
    let mut direct = vec![[0.; 3]; num_vtx];
    filter_bruteforce(&model, &vtx2xyz, &mut direct, &vtx2xyz, &vtx2rhs, radius);

    let accelerated = {
        let world2unit = mat4_col_major::from_aabb3_fit_into_unit_preserve_asp(
            &crate::vtx2xyz::aabb3(&vtx2xyz, 0.),
        );
        let (jdx2vtx, idx2morton, idx2jdx_offset) = {
            let mut jdx2vtx = vec![0u32; num_vtx];
            let mut morton = vec![0u32; num_vtx];
            let mut vtx2morton = vec![0u32; num_vtx];
            crate::mortons::sorted_morten_code3(
                &mut jdx2vtx,
                &mut morton,
                &mut vtx2morton,
                &vtx2xyz,
                &world2unit,
            );
            let mut jdx2idx = vec![0u32; num_vtx];
            crate::array1d::unique_for_sorted_array(&morton, &mut jdx2idx);
            morton.dedup();
            assert!(morton.len() < num_vtx);
            let mut offsets = vec![0u32; morton.len() + 1];
            crate::map_idx::inverse(&jdx2idx, &mut offsets);
            (jdx2vtx, morton, offsets)
        };
        let max_depth = 10;
        let (onodes, onode2center, onode2depth, idx2onode, idx2center) =
            quad_oct_tree::construct_octree(&idx2morton, max_depth);
        quad_oct_tree::check_octree_vtx2xyz(
            &vtx2xyz,
            &world2unit,
            &idx2jdx_offset,
            &jdx2vtx,
            &idx2onode,
            &idx2center,
            max_depth,
            &onode2center,
            &onode2depth,
        );
        let mut onode2gcunit = vec![[0.; 3]; onodes.len()];
        quad_oct_tree::onode2gcuint_for_octree(
            &idx2jdx_offset,
            &jdx2vtx,
            &idx2onode,
            &vtx2xyz,
            &world2unit,
            onodes.as_flattened(),
            &mut onode2gcunit,
        );
        // The root centroid must include every copy of a repeated point.
        let centroid = vtx2xyz
            .iter()
            .fold([0.; 3], |sum, p| sum.add(p))
            .scale(1. / num_vtx as f32);
        let (center_unit, _) = centroid.transform_homogeneous(&world2unit).unwrap();
        assert!(center_unit.sub(&onode2gcunit[0]).norm() < 1.0e-6);

        let mut onode2rhs = vec![[0.; 3]; onodes.len()];
        quad_oct_tree::aggregate_with_map(
            &idx2jdx_offset,
            3,
            &jdx2vtx,
            &vtx2rhs,
            &idx2onode,
            &onodes,
            &mut onode2rhs,
        );
        let mut lhs = vec![[0.; 3]; num_vtx];
        filter_acceleration(
            &model,
            &vtx2xyz,
            &vtx2rhs,
            &vtx2xyz,
            &mut lhs,
            &world2unit,
            Octree {
                onodes: &onodes,
                onode2center: &onode2center,
                onode2depth: &onode2depth,
            },
            &idx2jdx_offset,
            &jdx2vtx,
            &onode2gcunit,
            &onode2rhs,
            0.3,
            radius,
        );
        lhs
    };

    // Relative infinity-norm error over all points and vector components.
    let mut max_error = 0f32;
    let mut scale = 0f32;
    for (&a, &b) in direct.as_flattened().iter().zip(accelerated.as_flattened()) {
        assert!(a.is_finite() && b.is_finite());
        max_error = max_error.max((a - b).abs());
        scale = scale.max(a.abs());
    }
    let relative_error = max_error / scale;
    println!("max error = {max_error:e}, scale = {scale:e}, relative error = {relative_error:e}");
    assert!(
        relative_error < 0.006,
        "relative error = {relative_error:e}"
    );

    let out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(out)?;
    let edges: Vec<_> = (0..num_vtx).map(|i| [2 * i, 2 * i + 1]).collect();
    for (name, field) in [
        (
            "nbody__screened_poisson_with_duplicate_points__direct.obj",
            &direct,
        ),
        (
            "nbody__screened_poisson_with_duplicate_points__accelerated.obj",
            &accelerated,
        ),
    ] {
        let xyz: Vec<_> = vtx2xyz
            .iter()
            .zip(field)
            .flat_map(|(p, v)| [*p, p.add(v)])
            .collect();
        crate::io::wavefront_obj::save_edge2vtx_vtx2xyz(out.join(name), &edges, &xyz)?;
    }
    Ok(())
}
