use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

const MODULE: &str = "del_msh::polyhedron_mesh";

/// CUDA version of `del_msh_cpu::polyhedron_mesh::search_elem_contain_points`
/// * `wtx2elem` - set to `u32::MAX` if the point is outside the mesh
#[allow(clippy::too_many_arguments)]
pub fn search_elem_contain_points(
    stream: cu::CUstream,
    node2elem_btree: &CuVec<[u32; 3]>,
    node2aabb: &CuVec<[f32; 6]>,
    elem2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    vtx2xyz: &CuVec<[f32; 3]>,
    wtx2xyz: &CuVec<[f32; 3]>,
    wtx2elem: &CuVecMut<u32>,
    wtx2param: &CuVecMut<[f32; 3]>,
) -> Result<(), String> {
    let num_wtx = wtx2xyz.n;
    assert_eq!(node2elem_btree.n, node2aabb.n);
    assert_eq!(wtx2elem.n, num_wtx);
    assert_eq!(wtx2param.n, num_wtx);
    launch(stream, MODULE, "search_elem_contain_points", num_wtx, |b| {
        b.arg_u32((elem2idx_offset.n - 1) as u32);
        b.arg_dptr(elem2idx_offset.dptr);
        b.arg_dptr(idx2vtx.dptr);
        b.arg_dptr(vtx2xyz.dptr);
        b.arg_dptr(node2elem_btree.dptr);
        b.arg_dptr(node2aabb.dptr);
        b.arg_u32(num_wtx as u32);
        b.arg_dptr(wtx2xyz.dptr);
        b.arg_dptr(wtx2elem.dptr);
        b.arg_dptr(wtx2param.dptr);
    })
}

/// CUDA version of `del_msh_cpu::polyhedron_mesh::interpolate_values_at_points`
#[allow(clippy::too_many_arguments)]
pub fn interpolate_values_at_points(
    stream: cu::CUstream,
    elem2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    vtx2value: &CuVec<f32>,
    wtx2elem: &CuVec<u32>,
    wtx2param: &CuVec<[f32; 3]>,
    num_value_dim: usize,
    wtx2value: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_wtx = wtx2elem.n;
    assert_eq!(wtx2param.n, num_wtx);
    assert_eq!(wtx2value.n, num_wtx * num_value_dim);
    launch(
        stream,
        MODULE,
        "interpolate_values_at_points",
        num_wtx,
        |b| {
            b.arg_u32(num_wtx as u32);
            b.arg_dptr(elem2idx_offset.dptr);
            b.arg_dptr(idx2vtx.dptr);
            b.arg_dptr(vtx2value.dptr);
            b.arg_dptr(wtx2elem.dptr);
            b.arg_dptr(wtx2param.dptr);
            b.arg_u32(num_value_dim as u32);
            b.arg_dptr(wtx2value.dptr);
        },
    )
}

#[test]
fn test_polyhedron_mesh() {
    use crate::test_util::*;
    let (elem2idx_offset, idx2vtx, vtx2xyz) = polyhedron_mesh();
    let (node2elem_btree, node2aabb) = bvh(&elem2idx_offset, &idx2vtx, &vtx2xyz);
    let wtx2xyz: Vec<[f32; 3]> = random3(300, 0)
        .iter()
        .map(|p| {
            std::array::from_fn(|i| {
                let (min, max) = (node2aabb[0][i], node2aabb[0][i + 3]);
                min + (max - min) * (0.5 + 0.55 * p[i])
            })
        })
        .collect();
    let (wtx2elem, wtx2param) = del_msh_cpu::polyhedron_mesh::search_elem_contain_points(
        node2elem_btree.as_flattened(),
        node2aabb.as_flattened(),
        &elem2idx_offset,
        &idx2vtx,
        &vtx2xyz,
        &wtx2xyz,
    );
    assert!(wtx2elem.contains(&u32::MAX));
    assert!(wtx2elem.iter().any(|&i| i != u32::MAX));
    let num_vdim = 2;
    let vtx2value = random(vtx2xyz.len() * num_vdim, 1);
    let mut wtx2value = vec![0f32; wtx2xyz.len() * num_vdim];
    del_msh_cpu::polyhedron_mesh::interpolate_values_at_points(
        &elem2idx_offset,
        &idx2vtx,
        &vtx2value,
        &wtx2elem,
        &wtx2param,
        num_vdim,
        &mut wtx2value,
    );
    with_stream(|stream| {
        let (elem2idx_offset, idx2vtx) = (gpu(&elem2idx_offset), gpu(&idx2vtx));
        let d_wtx2elem = CuVecMut::with_capacity(wtx2xyz.len()).unwrap();
        let d_wtx2param = CuVecMut::with_capacity(wtx2xyz.len()).unwrap();
        search_elem_contain_points(
            stream,
            &gpu(&node2elem_btree),
            &gpu(&node2aabb),
            &elem2idx_offset,
            &idx2vtx,
            &gpu(&vtx2xyz),
            &gpu(&wtx2xyz),
            &d_wtx2elem,
            &d_wtx2param,
        )
        .unwrap();
        assert_eq!(cpu(&d_wtx2elem), wtx2elem);
        assert_close(cpu(&d_wtx2param).as_flattened(), &wtx2param, 1.0e-5);
        let d_wtx2value = CuVecMut::with_capacity(wtx2value.len()).unwrap();
        interpolate_values_at_points(
            stream,
            &elem2idx_offset,
            &idx2vtx,
            &gpu(&vtx2value),
            &d_wtx2elem,
            &d_wtx2param,
            num_vdim,
            &d_wtx2value,
        )
        .unwrap();
        assert_close(&cpu(&d_wtx2value), &wtx2value, 1.0e-5);
    });
}
