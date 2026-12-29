use crate::launch::{launch, launch_with_config, to_u32};
use del_cudarc::{cu, CuVec, CuVecMut};

/// `(node2elem_btree, node2aabb)`
type Bvh<'a> = (&'a CuVec<[u32; 3]>, &'a CuVec<[f32; 6]>);

const MODULE: &str = "del_msh::polygon_mesh3";

/// CUDA version of `del_msh_cpu::polygon_mesh3::find_nearest_bruteforce`
/// * `wtx2elem` - set to `u32::MAX` if the mesh has no polygon
pub fn find_nearest_bruteforce(
    stream: cu::CUstream,
    elem2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    vtx2xyz: &CuVec<[f32; 3]>,
    wtx2xyz: &CuVec<[f32; 3]>,
    wtx2elem: &CuVecMut<u32>,
    wtx2uv: &CuVecMut<[f32; 2]>,
) -> Result<(), String> {
    find_nearest(
        stream,
        elem2idx_offset,
        idx2vtx,
        vtx2xyz,
        wtx2xyz,
        None,
        wtx2elem,
        wtx2uv,
    )
}

/// CUDA version of `del_msh_cpu::polygon_mesh3::find_nearest_with_bvh`
/// * `wtx2elem` - set to `u32::MAX` if the mesh has no polygon
#[allow(clippy::too_many_arguments)]
pub fn find_nearest_with_bvh(
    stream: cu::CUstream,
    elem2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    vtx2xyz: &CuVec<[f32; 3]>,
    wtx2xyz: &CuVec<[f32; 3]>,
    node2elem_btree: &CuVec<[u32; 3]>,
    node2aabb: &CuVec<[f32; 6]>,
    wtx2elem: &CuVecMut<u32>,
    wtx2uv: &CuVecMut<[f32; 2]>,
) -> Result<(), String> {
    find_nearest(
        stream,
        elem2idx_offset,
        idx2vtx,
        vtx2xyz,
        wtx2xyz,
        Some((node2elem_btree, node2aabb)),
        wtx2elem,
        wtx2uv,
    )
}

#[allow(clippy::too_many_arguments)]
fn find_nearest(
    stream: cu::CUstream,
    elem2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    vtx2xyz: &CuVec<[f32; 3]>,
    wtx2xyz: &CuVec<[f32; 3]>,
    bvh: Option<Bvh>,
    wtx2elem: &CuVecMut<u32>,
    wtx2uv: &CuVecMut<[f32; 2]>,
) -> Result<(), String> {
    assert_eq!(wtx2xyz.n, wtx2elem.n);
    assert_eq!(wtx2xyz.n, wtx2uv.n);
    let num_elem = to_u32(elem2idx_offset.n - 1)?;
    if let Some((node2elem_btree, node2aabb)) = bvh {
        assert_eq!(node2elem_btree.n, (2 * num_elem as usize).saturating_sub(1));
        assert_eq!(node2elem_btree.n, node2aabb.n);
    }
    if wtx2xyz.n == 0 {
        return Ok(());
    }
    let num_wtx = to_u32(wtx2xyz.n)?;
    let num_idx = to_u32(idx2vtx.n)?;
    let num_vtx = to_u32(vtx2xyz.n)?;
    // The BVH kernel uses one thread per query, the brute-force kernel one warp.
    let (kernel, num_query_per_block) = if bvh.is_some() {
        ("find_nearest_with_bvh", 128)
    } else {
        ("find_nearest_bruteforce", 4)
    };
    launch_with_config(
        stream,
        MODULE,
        kernel,
        (num_wtx.div_ceil(num_query_per_block), 1, 1),
        (128, 1, 1),
        |b| {
            b.arg_u32(num_wtx);
            b.arg_u32(num_elem);
            b.arg_u32(num_idx);
            b.arg_u32(num_vtx);
            b.arg_dptr(elem2idx_offset.dptr);
            b.arg_dptr(idx2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(wtx2xyz.dptr);
            b.arg_dptr(wtx2elem.dptr);
            b.arg_dptr(wtx2uv.dptr);
            if let Some((node2elem_btree, node2aabb)) = bvh {
                b.arg_dptr(node2elem_btree.dptr);
                b.arg_dptr(node2aabb.dptr);
            }
        },
    )
}

/// CUDA version of `del_msh_cpu::polygon_mesh3::interpolate_values_at_points`
#[allow(clippy::too_many_arguments)]
pub fn interpolate_values_at_points(
    stream: cu::CUstream,
    elem2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    vtx2value: &CuVec<f32>,
    wtx2elem: &CuVec<u32>,
    wtx2uv: &CuVec<[f32; 2]>,
    num_value_dim: usize,
    wtx2value: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_wtx = wtx2elem.n;
    assert_eq!(wtx2uv.n, num_wtx);
    assert_eq!(wtx2value.n, num_wtx * num_value_dim);
    if wtx2value.n == 0 {
        return Ok(());
    }
    assert_eq!(vtx2value.n % num_value_dim, 0);
    let num_elem = to_u32(elem2idx_offset.n.saturating_sub(1))?;
    let num_idx = to_u32(idx2vtx.n)?;
    let num_vtx = to_u32(vtx2value.n / num_value_dim)?;
    let num_value_dim = to_u32(num_value_dim)?;
    launch(
        stream,
        MODULE,
        "interpolate_values_at_points",
        num_wtx,
        |b| {
            b.arg_u32(num_wtx as u32);
            b.arg_u32(num_elem);
            b.arg_u32(num_idx);
            b.arg_u32(num_vtx);
            b.arg_u32(num_value_dim);
            b.arg_dptr(elem2idx_offset.dptr);
            b.arg_dptr(idx2vtx.dptr);
            b.arg_dptr(vtx2value.dptr);
            b.arg_dptr(wtx2elem.dptr);
            b.arg_dptr(wtx2uv.dptr);
            b.arg_dptr(wtx2value.dptr);
        },
    )
}

#[test]
fn test_polygon_mesh3() {
    use crate::test_util::*;
    // triangles and quads
    let (elem2idx_offset, idx2vtx, vtx2xyz) = {
        let (elem2idx_offset, idx2vtx, vtx2xyz) = polyhedron_mesh();
        let (vtx2kdx_offset, kdx2elem) =
            del_msh_cpu::vtx2elem::from_polygon_mesh(&elem2idx_offset, &idx2vtx, vtx2xyz.len());
        let (elem2jdx_offset, jdx2elem) = del_msh_cpu::polyhedron_mesh::elem2elem_with_vtx2elem(
            &elem2idx_offset,
            &idx2vtx,
            &vtx2kdx_offset,
            &kdx2elem,
        );
        let (face2idx_offset, idx2vtx) = del_msh_cpu::polyhedron_mesh::extract_boundary(
            &elem2idx_offset,
            &idx2vtx,
            &elem2jdx_offset,
            &jdx2elem,
        );
        (face2idx_offset, idx2vtx, vtx2xyz)
    };
    let (node2elem_btree, node2aabb) = bvh(&elem2idx_offset, &idx2vtx, &vtx2xyz);
    let wtx2xyz = random3(200, 0);
    let to_usize = |v: &[u32]| v.iter().map(|&i| i as usize).collect::<Vec<_>>();
    let (wtx2elem, wtx2uv) = del_msh_cpu::polygon_mesh3::find_nearest_bruteforce(
        &to_usize(&elem2idx_offset),
        &to_usize(&idx2vtx),
        &vtx2xyz,
        &wtx2xyz,
    );
    let wtx2elem: Vec<u32> = wtx2elem.iter().map(|&i| i as u32).collect();
    let num_vdim = 2;
    let vtx2value = random(vtx2xyz.len() * num_vdim, 1);
    let mut wtx2value = vec![0f32; wtx2xyz.len() * num_vdim];
    del_msh_cpu::polygon_mesh3::interpolate_values_at_points(
        &elem2idx_offset,
        &idx2vtx,
        &vtx2value,
        &wtx2elem,
        &wtx2uv,
        num_vdim,
        &mut wtx2value,
    );
    with_stream(|stream| {
        let (elem2idx_offset, idx2vtx) = (gpu(&elem2idx_offset), gpu(&idx2vtx));
        let (vtx2xyz, d_wtx2xyz) = (gpu(&vtx2xyz), gpu(&wtx2xyz));
        for is_bvh in [false, true] {
            let d_wtx2elem = CuVecMut::with_capacity(wtx2xyz.len()).unwrap();
            let d_wtx2uv = CuVecMut::with_capacity(wtx2xyz.len()).unwrap();
            if is_bvh {
                find_nearest_with_bvh(
                    stream,
                    &elem2idx_offset,
                    &idx2vtx,
                    &vtx2xyz,
                    &d_wtx2xyz,
                    &gpu(&node2elem_btree),
                    &gpu(&node2aabb),
                    &d_wtx2elem,
                    &d_wtx2uv,
                )
            } else {
                find_nearest_bruteforce(
                    stream,
                    &elem2idx_offset,
                    &idx2vtx,
                    &vtx2xyz,
                    &d_wtx2xyz,
                    &d_wtx2elem,
                    &d_wtx2uv,
                )
            }
            .unwrap();
            assert_eq!(cpu(&d_wtx2elem), wtx2elem);
            assert_close(cpu(&d_wtx2uv).as_flattened(), wtx2uv.as_flattened(), 1.0e-5);
        }
        let d_wtx2value = CuVecMut::with_capacity(wtx2value.len()).unwrap();
        interpolate_values_at_points(
            stream,
            &elem2idx_offset,
            &idx2vtx,
            &gpu(&vtx2value),
            &gpu(&wtx2elem),
            &gpu(&wtx2uv),
            num_vdim,
            &d_wtx2value,
        )
        .unwrap();
        assert_close(&cpu(&d_wtx2value), &wtx2value, 1.0e-5);
    });
}
