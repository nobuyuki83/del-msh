use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

/// CUDA version of `del_msh_cpu::elem2center::from_polygon_mesh_as_points`
/// * `vtx2xyz`, `elem2center` - flat arrays with `num_dim` values for each vertex and element
pub fn from_polygon_mesh_as_points(
    stream: cu::CUstream,
    elem2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    num_dim: usize,
    vtx2xyz: &CuVec<f32>,
    elem2center: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_elem = elem2idx_offset.n - 1;
    assert_eq!(elem2center.n, num_elem * num_dim);
    launch(
        stream,
        "del_msh::elem2center",
        "from_polygon_mesh_as_points",
        num_elem,
        |b| {
            b.arg_u32(num_elem as u32);
            b.arg_dptr(elem2idx_offset.dptr);
            b.arg_dptr(idx2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_u32(num_dim as u32);
            b.arg_dptr(elem2center.dptr);
        },
    )
}

#[test]
fn test_from_polygon_mesh_as_points() {
    use crate::test_util::*;
    let (elem2idx_offset, idx2vtx, vtx2xyz) = polyhedron_mesh();
    let expected = del_msh_cpu::elem2center::from_polygon_mesh_as_points::<f32, u32, 3>(
        &elem2idx_offset,
        &idx2vtx,
        &vtx2xyz,
    );
    with_stream(|stream| {
        let elem2center = CuVecMut::with_capacity(expected.len() * 3).unwrap();
        from_polygon_mesh_as_points(
            stream,
            &gpu(&elem2idx_offset),
            &gpu(&idx2vtx),
            3,
            &gpu(vtx2xyz.as_flattened()),
            &elem2center,
        )
        .unwrap();
        assert_close(&cpu(&elem2center), expected.as_flattened(), 1.0e-6);
    });
}
