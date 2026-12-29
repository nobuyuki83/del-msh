use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

const MODULE: &str = "del_msh::uniform_mesh";

/// CUDA version of `del_msh_cpu::vtx2elem::from_uniform_mesh`
/// * `elem2vtx` - flat array with the same number of vertices for each element
///
/// Returns `(vtx2idx_offset, idx2elem)`
pub fn from_uniform_mesh(
    stream: cu::CUstream,
    elem2vtx: &CuVec<u32>,
    num_elem: usize,
    num_vtx: usize,
) -> Result<(CuVecMut<u32>, CuVecMut<u32>), String> {
    let num_node = elem2vtx.n / num_elem;
    assert_eq!(elem2vtx.n, num_elem * num_node);
    let vtx2valence = CuVecMut::<u32>::alloc_zeros(num_vtx + 1, stream)?;
    launch(stream, MODULE, "vtx2nelem", num_elem, |b| {
        b.arg_u32(num_elem as u32);
        b.arg_dptr(elem2vtx.dptr);
        b.arg_u32(num_node as u32);
        b.arg_dptr(vtx2valence.dptr);
    })?;
    let vtx2idx0 = CuVecMut::<u32>::with_capacity(vtx2valence.n)?;
    del_cudarc::cumsum::exclusive_scan(stream, &vtx2valence, &vtx2idx0);
    let num_idx = vtx2idx0.last()?;
    let idx2elem = CuVecMut::<u32>::with_capacity(num_idx as usize)?;
    // `vtx2idx0` is shifted to the left by this kernel
    launch(stream, MODULE, "fill_idx2elem", num_elem, |b| {
        b.arg_u32(num_elem as u32);
        b.arg_dptr(elem2vtx.dptr);
        b.arg_u32(num_node as u32);
        b.arg_dptr(vtx2idx0.dptr);
        b.arg_dptr(idx2elem.dptr);
    })?;
    let vtx2idx = del_cudarc::array1d::shift_array_right(stream, &vtx2idx0);
    del_cudarc::offset_array::sort(stream, &vtx2idx, &idx2elem);
    Ok((vtx2idx, idx2elem))
}

#[test]
fn test_from_uniform_mesh() {
    use crate::test_util::*;
    let s = Scene::new();
    let num_vtx = s.vtx2xyz.len();
    let expected = del_msh_cpu::vtx2elem::from_uniform_mesh(&s.tri2vtx, num_vtx);
    with_stream(|stream| {
        let tri2vtx = gpu(s.tri2vtx.as_flattened());
        let (vtx2idx_offset, idx2elem) =
            from_uniform_mesh(stream, &tri2vtx, s.tri2vtx.len(), num_vtx).unwrap();
        assert_eq!((cpu(&vtx2idx_offset), cpu(&idx2elem)), expected);
    });
}
