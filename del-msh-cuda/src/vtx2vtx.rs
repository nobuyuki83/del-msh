use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

const MODULE: &str = "del_msh::vtx2vtx";

/// CUDA version of `del_msh_cpu::vtx2vtx::from_uniform_mesh`
/// * `elem2vtx` - flat array with the same number of vertices for each element
///
/// Returns `(vtx2idx_offset, idx2vtx)`
pub fn from_uniform_mesh(
    stream: cu::CUstream,
    elem2vtx: &CuVec<u32>,
    num_elem: usize,
    num_vtx: usize,
    is_self: bool,
) -> Result<(CuVecMut<u32>, CuVecMut<u32>), String> {
    let (vtx2jdx, jdx2elem) =
        crate::vtx2elem::from_uniform_mesh(stream, elem2vtx, num_elem, num_vtx)?;
    from_uniform_mesh_with_vtx2elem(stream, elem2vtx, num_elem, &vtx2jdx, &jdx2elem, is_self)
}

/// CUDA version of `del_msh_cpu::vtx2vtx::from_uniform_mesh_with_vtx2elem`
/// * `elem2vtx` - flat array with the same number of vertices for each element
/// * `vtx2jdx`, `jdx2elem` - elements around each vertex
///
/// Returns `(vtx2idx_offset, idx2vtx)`
pub fn from_uniform_mesh_with_vtx2elem(
    stream: cu::CUstream,
    elem2vtx: &CuVec<u32>,
    num_elem: usize,
    vtx2jdx: &CuVec<u32>,
    jdx2elem: &CuVec<u32>,
    is_self: bool,
) -> Result<(CuVecMut<u32>, CuVecMut<u32>), String> {
    let num_vtx = vtx2jdx.n - 1;
    let num_node = elem2vtx.n / num_elem;
    assert_eq!(elem2vtx.n, num_elem * num_node);
    let num_buff = if is_self {
        jdx2elem.n * num_node
    } else {
        jdx2elem.n * (num_node - 1)
    };
    let jdx2buff = CuVecMut::<u32>::with_capacity(num_buff)?;
    let vtx2nvtx = CuVecMut::<u32>::alloc_zeros(num_vtx + 1, stream)?;
    launch(stream, MODULE, "vtx2nvtx_from_uniform_mesh", num_vtx, |b| {
        b.arg_u32(num_vtx as u32);
        b.arg_dptr(elem2vtx.dptr);
        b.arg_u32(num_node as u32);
        b.arg_bool(is_self);
        b.arg_dptr(vtx2jdx.dptr);
        b.arg_dptr(jdx2elem.dptr);
        b.arg_dptr(vtx2nvtx.dptr);
        b.arg_dptr(jdx2buff.dptr);
    })?;
    let vtx2idx = CuVecMut::<u32>::with_capacity(vtx2nvtx.n)?;
    del_cudarc::cumsum::exclusive_scan(stream, &vtx2nvtx, &vtx2idx);
    let num_idx = vtx2idx.last()?;
    let idx2vtx = CuVecMut::<u32>::with_capacity(num_idx as usize)?;
    launch(
        stream,
        MODULE,
        "idx2vtx_from_vtx2buff_for_uniform_mesh",
        num_vtx,
        |b| {
            b.arg_u32(num_vtx as u32);
            b.arg_dptr(vtx2jdx.dptr);
            b.arg_u32(num_node as u32);
            b.arg_bool(is_self);
            b.arg_dptr(vtx2idx.dptr);
            b.arg_dptr(jdx2buff.dptr);
            b.arg_dptr(idx2vtx.dptr);
        },
    )?;
    Ok((vtx2idx, idx2vtx))
}

/// CUDA version of `del_msh_cpu::vtx2vtx::graph_screened_poisson`
/// * `num_vdim` - number of the values for each vertex
#[allow(clippy::too_many_arguments)]
pub fn graph_screened_poisson(
    stream: cu::CUstream,
    vtx2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    lambda: f32,
    num_vdim: usize,
    vtx2lhs: &CuVecMut<f32>,
    vtx2rhs: &CuVec<f32>,
    num_iter: usize,
    vtx2lhstmp: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_vtx = vtx2idx_offset.n - 1;
    assert_eq!(vtx2lhs.n, num_vtx * num_vdim);
    assert_eq!(vtx2rhs.n, num_vtx * num_vdim);
    assert_eq!(vtx2lhstmp.n, num_vtx * num_vdim);
    for _iter in 0..num_iter {
        for (next, prev) in [(vtx2lhstmp, vtx2lhs), (vtx2lhs, vtx2lhstmp)] {
            launch(stream, MODULE, "graph_screened_poisson", num_vtx, |b| {
                b.arg_u32(num_vtx as u32);
                b.arg_dptr(vtx2idx_offset.dptr);
                b.arg_dptr(idx2vtx.dptr);
                b.arg_f32(lambda);
                b.arg_u32(num_vdim as u32);
                b.arg_dptr(next.dptr);
                b.arg_dptr(prev.dptr);
                b.arg_dptr(vtx2rhs.dptr);
            })?;
        }
    }
    Ok(())
}

/// CUDA version of `del_msh_cpu::vtx2vtx::laplacian_smoothing`
#[allow(clippy::too_many_arguments)]
pub fn laplacian_smoothing(
    stream: cu::CUstream,
    vtx2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    lambda: f32,
    num_vdim: usize,
    vtx2val: &CuVecMut<f32>,
    vtx2ave: &CuVecMut<f32>,
    num_iter: usize,
) -> Result<(), String> {
    let num_vtx = vtx2idx_offset.n - 1;
    assert_eq!(vtx2val.n, num_vtx * num_vdim);
    assert_eq!(vtx2ave.n, num_vtx * num_vdim);
    for _iter in 0..num_iter {
        launch(stream, MODULE, "laplacian_smoothing", num_vtx, |b| {
            b.arg_u32(num_vtx as u32);
            b.arg_dptr(vtx2idx_offset.dptr);
            b.arg_dptr(idx2vtx.dptr);
            b.arg_f32(lambda);
            b.arg_u32(num_vdim as u32);
            b.arg_dptr(vtx2val.dptr);
            b.arg_dptr(vtx2ave.dptr);
        })?;
        del_cudarc::memcpy_d2d_32(vtx2val.dptr, vtx2ave.dptr, vtx2val.n, stream)?;
    }
    Ok(())
}

/// CUDA version of `del_msh_cpu::vtx2vtx::multiply_graph_laplacian`
pub fn multiply_graph_laplacian(
    stream: cu::CUstream,
    vtx2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    num_vdim: usize,
    vtx2rhs: &CuVec<f32>,
    vtx2lhs: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_vtx = vtx2idx_offset.n - 1;
    assert_eq!(vtx2rhs.n, num_vtx * num_vdim);
    assert_eq!(vtx2lhs.n, num_vtx * num_vdim);
    launch(stream, MODULE, "multiply_graph_laplacian", num_vtx, |b| {
        b.arg_u32(num_vtx as u32);
        b.arg_dptr(vtx2idx_offset.dptr);
        b.arg_dptr(idx2vtx.dptr);
        b.arg_u32(num_vdim as u32);
        b.arg_dptr(vtx2rhs.dptr);
        b.arg_dptr(vtx2lhs.dptr);
    })
}

#[test]
fn test_from_uniform_mesh() {
    use crate::test_util::*;
    let s = Scene::new();
    let num_vtx = s.vtx2xyz.len();
    with_stream(|stream| {
        let tri2vtx = gpu(s.tri2vtx.as_flattened());
        for is_self in [false, true] {
            let expected = del_msh_cpu::vtx2vtx::from_uniform_mesh(&s.tri2vtx, num_vtx, is_self);
            let (vtx2idx_offset, idx2vtx) =
                from_uniform_mesh(stream, &tri2vtx, s.tri2vtx.len(), num_vtx, is_self).unwrap();
            assert_eq!((cpu(&vtx2idx_offset), cpu(&idx2vtx)), expected);
        }
    });
}

#[test]
fn test_graph_screened_poisson() {
    use crate::test_util::*;
    use del_msh_cpu::vtx2vtx as cpu_vtx2vtx;
    let s = Scene::new();
    let num_vtx = s.vtx2xyz.len();
    let (lambda, num_iter) = (0.7, 5);
    let (vtx2idx_offset, idx2vtx) =
        cpu_vtx2vtx::from_uniform_mesh::<u32, 3>(&s.tri2vtx, num_vtx, false);
    // scalar, 2D and 3D vectors, and 3x4 affine matrix
    for num_vdim in [1, 2, 3, 12] {
        let vtx2rhs = random(num_vtx * num_vdim, 0);
        let vtx2lhs0 = random(num_vtx * num_vdim, 1);
        let mut expected = vtx2lhs0.clone();
        cpu_vtx2vtx::graph_screened_poisson(
            &vtx2idx_offset,
            &idx2vtx,
            lambda,
            num_vdim,
            &mut expected,
            &vtx2rhs,
            num_iter,
            &mut vec![0f32; num_vtx * num_vdim],
        );
        with_stream(|stream| {
            let vtx2lhs = gpu(&vtx2lhs0);
            graph_screened_poisson(
                stream,
                &gpu(&vtx2idx_offset),
                &gpu(&idx2vtx),
                lambda,
                num_vdim,
                &vtx2lhs,
                &gpu(&vtx2rhs),
                num_iter,
                &CuVecMut::with_capacity(num_vtx * num_vdim).unwrap(),
            )
            .unwrap();
            assert_close(&cpu(&vtx2lhs), &expected, 1.0e-5);
        });
    }
}

#[test]
fn test_smoothing() {
    use crate::test_util::*;
    use del_msh_cpu::vtx2vtx as cpu_vtx2vtx;
    let s = Scene::new();
    let num_vtx = s.vtx2xyz.len();
    let (lambda, num_iter) = (0.7, 5);
    let (vtx2idx_offset, idx2vtx) =
        cpu_vtx2vtx::from_uniform_mesh::<u32, 3>(&s.tri2vtx, num_vtx, false);
    let vtx2rhs = random3(num_vtx, 0);
    let vtx2lhs0 = random3(num_vtx, 1);
    // the averaged values keep the influence of the initial `vtx2ave`
    let mut smoothing = vtx2rhs.clone();
    cpu_vtx2vtx::laplacian_smoothing(
        &vtx2idx_offset,
        &idx2vtx,
        lambda,
        3,
        smoothing.as_flattened_mut(),
        vtx2lhs0.clone().as_flattened_mut(),
        num_iter,
    );
    let mut laplacian = vec![0f32; num_vtx * 3];
    cpu_vtx2vtx::multiply_graph_laplacian(
        &vtx2idx_offset,
        &idx2vtx,
        3,
        vtx2rhs.as_flattened(),
        &mut laplacian,
    );
    with_stream(|stream| {
        let (vtx2idx_offset, idx2vtx) = (gpu(&vtx2idx_offset), gpu(&idx2vtx));
        let vtx2val = gpu(vtx2rhs.as_flattened());
        laplacian_smoothing(
            stream,
            &vtx2idx_offset,
            &idx2vtx,
            lambda,
            3,
            &vtx2val,
            &gpu(vtx2lhs0.as_flattened()),
            num_iter,
        )
        .unwrap();
        assert_close(&cpu(&vtx2val), smoothing.as_flattened(), 1.0e-5);
        let vtx2lhs = CuVecMut::with_capacity(num_vtx * 3).unwrap();
        multiply_graph_laplacian(
            stream,
            &vtx2idx_offset,
            &idx2vtx,
            3,
            &gpu(vtx2rhs.as_flattened()),
            &vtx2lhs,
        )
        .unwrap();
        assert_close(&cpu(&vtx2lhs), &laplacian, 1.0e-5);
    });
}
