use crate::launch::{inverse_mat4, launch};
use del_cudarc::{cu, Builder, CuVec, CuVecMut};
use del_msh_cpu::nbody::NBodyModel;

/// Kernel distribution radius of the source points
#[derive(Clone, Copy)]
pub enum Radius<'a> {
    /// the same radius for all the source points
    Fixed(f32),
    /// one radius per source point
    PerVertex(&'a CuVec<f32>),
}

impl Radius<'_> {
    /// the radius is passed to the kernel as `float` (fixed) or `const float*` (per vertex)
    fn set_arg(&self, builder: &mut Builder) {
        match self {
            Radius::Fixed(rad) => builder.arg_f32(*rad),
            Radius::PerVertex(vtx2rad) => builder.arg_dptr(vtx2rad.dptr),
        }
    }

    fn check_size(&self, num_vtx: usize) {
        if let Radius::PerVertex(vtx2rad) = self {
            assert_eq!(vtx2rad.n, num_vtx);
        }
    }
}

/// Octree over the source points
#[derive(Clone, Copy)]
pub struct Octree<'a> {
    pub onodes: &'a CuVec<[u32; 9]>,
    pub onode2center: &'a CuVec<[f32; 3]>,
    pub onode2depth: &'a CuVec<u32>,
}

/// kernel in `nbody.cu` and its model parameter for the given combination
fn kernel_and_param(
    model: &NBodyModel,
    radius: Radius,
    is_acceleration: bool,
) -> (&'static str, f32) {
    let is_fixed = matches!(radius, Radius::Fixed(_));
    match model {
        NBodyModel::ScreenedPoison { lambda, .. } => (
            match (is_acceleration, is_fixed) {
                (false, true) => "filter_bruteforce_fixed_rad_spoisson",
                (false, false) => "filter_bruteforce_adaptive_rad_spoisson",
                (true, true) => "filter_acceleration_fixed_rad_spoisson",
                (true, false) => "filter_acceleration_adaptive_rad_spoisson",
            },
            *lambda,
        ),
        NBodyModel::Elastic { nu, .. } => (
            match (is_acceleration, is_fixed) {
                (false, true) => "filter_bruteforce_fixed_rad_elastic",
                (false, false) => "filter_bruteforce_adaptive_rad_elastic",
                (true, true) => "filter_acceleration_fixed_rad_elastic",
                (true, false) => "filter_acceleration_adaptive_rad_elastic",
            },
            *nu,
        ),
    }
}

/// CUDA version of `del_msh_cpu::nbody::filter_bruteforce`
#[allow(clippy::too_many_arguments)]
pub fn filter_bruteforce(
    stream: cu::CUstream,
    model: &NBodyModel,
    wtx2co: &CuVec<[f32; 3]>,
    wtx2lhs: &CuVecMut<[f32; 3]>,
    vtx2co: &CuVec<[f32; 3]>,
    vtx2rhs: &CuVec<[f32; 3]>,
    radius: Radius,
) -> Result<(), String> {
    assert_eq!(wtx2co.n, wtx2lhs.n);
    assert_eq!(vtx2co.n, vtx2rhs.n);
    radius.check_size(vtx2co.n);
    let (kernel, param) = kernel_and_param(model, radius, false);
    launch(stream, "del_msh::nbody", kernel, wtx2co.n, |b| {
        b.arg_u32(wtx2co.n as u32);
        b.arg_dptr(wtx2co.dptr);
        b.arg_dptr(wtx2lhs.dptr);
        b.arg_u32(vtx2co.n as u32);
        b.arg_dptr(vtx2co.dptr);
        b.arg_dptr(vtx2rhs.dptr);
        b.arg_f32(param);
        radius.set_arg(b);
    })
}

/// CUDA version of `del_msh_cpu::nbody::filter_acceleration`
#[allow(clippy::too_many_arguments)]
pub fn filter_acceleration(
    stream: cu::CUstream,
    model: &NBodyModel,
    vtx2xyz: &CuVec<[f32; 3]>,
    vtx2rhs: &CuVec<[f32; 3]>,
    wtx2xyz: &CuVec<[f32; 3]>,
    wtx2lhs: &CuVecMut<[f32; 3]>,
    transform_world2unit: &CuVec<f32>,
    octree: Octree,
    idx2jdx_offset: &CuVec<u32>,
    jdx2vtx: &CuVec<u32>,
    onode2gcunit: &CuVec<[f32; 3]>,
    onode2rhs: &CuVec<[f32; 3]>,
    theta: f32,
    radius: Radius,
) -> Result<(), String> {
    let num_onode = octree.onodes.n;
    assert_eq!(wtx2xyz.n, wtx2lhs.n);
    assert_eq!(vtx2xyz.n, vtx2rhs.n);
    assert_eq!(vtx2xyz.n, jdx2vtx.n);
    assert_eq!(octree.onode2center.n, num_onode);
    assert_eq!(octree.onode2depth.n, num_onode);
    assert_eq!(onode2gcunit.n, num_onode);
    assert_eq!(onode2rhs.n, num_onode);
    radius.check_size(vtx2xyz.n);
    let transform_unit2world = inverse_mat4(transform_world2unit)?;
    let (kernel, param) = kernel_and_param(model, radius, true);
    launch(stream, "del_msh::nbody", kernel, wtx2xyz.n, |b| {
        b.arg_u32(wtx2xyz.n as u32);
        b.arg_dptr(wtx2xyz.dptr);
        b.arg_dptr(wtx2lhs.dptr);
        b.arg_u32(vtx2xyz.n as u32);
        b.arg_dptr(vtx2xyz.dptr);
        b.arg_dptr(vtx2rhs.dptr);
        b.arg_f32(param);
        radius.set_arg(b);
        b.arg_dptr(transform_world2unit.dptr);
        b.arg_dptr(transform_unit2world.dptr);
        b.arg_u32(num_onode as u32);
        b.arg_dptr(octree.onodes.dptr);
        b.arg_dptr(octree.onode2center.dptr);
        b.arg_dptr(octree.onode2depth.dptr);
        b.arg_dptr(idx2jdx_offset.dptr);
        b.arg_dptr(jdx2vtx.dptr);
        b.arg_dptr(onode2gcunit.dptr);
        b.arg_dptr(onode2rhs.dptr);
        b.arg_f32(theta);
    })
}

#[test]
fn test_nbody() {
    use crate::test_util::*;
    use del_geo_core::mat4_col_major;
    use del_msh_cpu::{nbody, quad_oct_tree};
    let num_vtx = 500;
    let vtx2xyz = random3(num_vtx, 0);
    let vtx2rhs = random3(num_vtx, 1);
    let wtx2xyz = random3(300, 2);
    let vtx2rad: Vec<f32> = random(num_vtx, 3).iter().map(|v| 0.02 + 0.01 * v).collect();
    let world2unit = mat4_col_major::from_aabb3_fit_into_unit_preserve_asp(
        &del_msh_cpu::vtx2xyz::aabb3(&vtx2xyz, 0.),
    );
    let mut jdx2vtx = vec![0u32; num_vtx];
    let mut idx2morton = vec![0u32; num_vtx];
    del_msh_cpu::mortons::sorted_morten_code3(
        &mut jdx2vtx,
        &mut idx2morton,
        &mut vec![0u32; num_vtx],
        &vtx2xyz,
        &world2unit,
    );
    // the Morton codes are unique, so that `idx` and `jdx` are the same
    assert!(idx2morton.windows(2).all(|w| w[0] < w[1]));
    let idx2jdx_offset: Vec<u32> = (0..=num_vtx as u32).collect();
    let (onodes, onode2center, onode2depth, idx2onode, _) =
        quad_oct_tree::construct_octree(&idx2morton, 10);
    let mut onode2gcunit = vec![[0f32; 3]; onodes.len()];
    quad_oct_tree::onode2gcuint_for_octree(
        &idx2jdx_offset,
        &jdx2vtx,
        &idx2onode,
        &vtx2xyz,
        &world2unit,
        onodes.as_flattened(),
        &mut onode2gcunit,
    );
    let mut onode2rhs = vec![[0f32; 3]; onodes.len()];
    quad_oct_tree::aggregate_with_map(
        &idx2jdx_offset,
        3,
        &jdx2vtx,
        &vtx2rhs,
        &idx2onode,
        &onodes,
        &mut onode2rhs,
    );
    let theta = 0.5;
    with_stream(|stream| {
        let (d_vtx2xyz, d_vtx2rhs) = (gpu(&vtx2xyz), gpu(&vtx2rhs));
        let (d_wtx2xyz, d_vtx2rad) = (gpu(&wtx2xyz), gpu(&vtx2rad));
        for model in [NBodyModel::screened_poisson(0.5), NBodyModel::elastic(0.3)] {
            for (radius, d_radius) in [
                (nbody::Radius::Fixed(0.02), Radius::Fixed(0.02)),
                (
                    nbody::Radius::PerVertex(&vtx2rad),
                    Radius::PerVertex(&d_vtx2rad),
                ),
            ] {
                let mut expected = vec![[0f32; 3]; wtx2xyz.len()];
                nbody::filter_bruteforce(
                    &model,
                    &wtx2xyz,
                    &mut expected,
                    &vtx2xyz,
                    &vtx2rhs,
                    radius,
                );
                let wtx2lhs = CuVecMut::alloc_zeros(wtx2xyz.len(), stream).unwrap();
                filter_bruteforce(
                    stream, &model, &d_wtx2xyz, &wtx2lhs, &d_vtx2xyz, &d_vtx2rhs, d_radius,
                )
                .unwrap();
                assert_close(
                    cpu(&wtx2lhs).as_flattened(),
                    expected.as_flattened(),
                    1.0e-5,
                );
                //
                let mut expected = vec![[0f32; 3]; wtx2xyz.len()];
                nbody::filter_acceleration(
                    &model,
                    &vtx2xyz,
                    &vtx2rhs,
                    &wtx2xyz,
                    &mut expected,
                    &world2unit,
                    nbody::Octree {
                        onodes: &onodes,
                        onode2center: &onode2center,
                        onode2depth: &onode2depth,
                    },
                    &idx2jdx_offset,
                    &jdx2vtx,
                    &onode2gcunit,
                    &onode2rhs,
                    theta,
                    radius,
                );
                let wtx2lhs = CuVecMut::alloc_zeros(wtx2xyz.len(), stream).unwrap();
                filter_acceleration(
                    stream,
                    &model,
                    &d_vtx2xyz,
                    &d_vtx2rhs,
                    &d_wtx2xyz,
                    &wtx2lhs,
                    &gpu(&world2unit),
                    Octree {
                        onodes: &gpu(&onodes),
                        onode2center: &gpu(&onode2center),
                        onode2depth: &gpu(&onode2depth),
                    },
                    &gpu(&idx2jdx_offset),
                    &gpu(&jdx2vtx),
                    &gpu(&onode2gcunit),
                    &gpu(&onode2rhs),
                    theta,
                    d_radius,
                )
                .unwrap();
                assert_close(
                    cpu(&wtx2lhs).as_flattened(),
                    expected.as_flattened(),
                    1.0e-5,
                );
            }
        }
    });
}
