use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};
use del_msh_cpu::vtx2color_pbd::MAX_NUM_COLOR;

const MODULE: &str = "del_msh::vtx2color_pbd";

/// The number of rounds between the checks of the termination, which wait for the device.
/// The rounds after all the vertices are colored do not change the result.
const NUM_ROUND_PER_CHECK: u32 = 4;

/// CUDA version of `del_msh_cpu::vtx2color_pbd::from_vtx2vtx`. The result is the same as the CPU version.
///
/// Returns `(num_color, vtx2color)`
pub fn from_vtx2vtx(
    stream: cu::CUstream,
    vtx2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    seed: u32,
) -> Result<(usize, CuVecMut<u32>), String> {
    let num_vtx = vtx2idx_offset.n - 1;
    let vtx2color = CuVecMut::<u32>::with_capacity(num_vtx)?;
    if num_vtx == 0 {
        return Ok((0, vtx2color));
    }
    let vtx2npalette = CuVecMut::<u32>::with_capacity(num_vtx)?;
    {
        let min_degree = CuVecMut::from_slice(&[u32::MAX])?;
        launch(stream, MODULE, "vtx2color_pbd_initialize", num_vtx, |b| {
            b.arg_u32(num_vtx as u32);
            b.arg_dptr(vtx2idx_offset.dptr);
            b.arg_dptr(idx2vtx.dptr);
            b.arg_dptr(vtx2npalette.dptr); // degree
            b.arg_dptr(vtx2color.dptr);
            b.arg_dptr(min_degree.dptr);
        })?;
        launch(
            stream,
            MODULE,
            "vtx2color_pbd_degree_to_npalette",
            num_vtx,
            |b| {
                b.arg_u32(num_vtx as u32);
                b.arg_dptr(vtx2npalette.dptr);
                b.arg_dptr(min_degree.dptr);
            },
        )?;
    }
    let vtx2tentative = CuVecMut::<u32>::with_capacity(num_vtx)?;
    // whether more colors are necessary, and the last round that ended with uncolored vertices plus one
    let status = CuVecMut::<u32>::alloc_zeros(2, stream)?;
    let is_failed = CuVecMut::<u32>::from_dptr(status.dptr, 1);
    let last_round = CuVecMut::<u32>::from_dptr(status.dptr + size_of::<u32>() as u64, 1);
    let mut num_round = 0u32;
    loop {
        for i_round in num_round..num_round + NUM_ROUND_PER_CHECK {
            launch(
                stream,
                MODULE,
                "vtx2color_pbd_choose_tentative_color",
                num_vtx,
                |b| {
                    b.arg_u32(num_vtx as u32);
                    b.arg_dptr(vtx2idx_offset.dptr);
                    b.arg_dptr(idx2vtx.dptr);
                    b.arg_u32(seed);
                    b.arg_u32(i_round);
                    b.arg_dptr(vtx2color.dptr);
                    b.arg_dptr(vtx2npalette.dptr);
                    b.arg_dptr(vtx2tentative.dptr);
                    b.arg_dptr(is_failed.dptr);
                },
            )?;
            launch(
                stream,
                MODULE,
                "vtx2color_pbd_resolve_conflict",
                num_vtx,
                |b| {
                    b.arg_u32(num_vtx as u32);
                    b.arg_dptr(vtx2idx_offset.dptr);
                    b.arg_dptr(idx2vtx.dptr);
                    b.arg_u32(i_round);
                    b.arg_dptr(vtx2tentative.dptr);
                    b.arg_dptr(vtx2color.dptr);
                    b.arg_dptr(last_round.dptr);
                },
            )?;
        }
        num_round += NUM_ROUND_PER_CHECK;
        let status = status.copy_to_host()?;
        if status[0] != 0 {
            return Err(format!("more than {MAX_NUM_COLOR} colors are necessary"));
        }
        if status[1] != num_round {
            break;
        }
    }
    // renumber the colors to skip the ones without vertices
    let used = CuVecMut::<u64>::alloc_zeros(1, stream)?;
    launch(stream, MODULE, "vtx2color_pbd_used_colors", num_vtx, |b| {
        b.arg_u32(num_vtx as u32);
        b.arg_dptr(vtx2color.dptr);
        b.arg_dptr(used.dptr);
    })?;
    launch(stream, MODULE, "vtx2color_pbd_renumber", num_vtx, |b| {
        b.arg_u32(num_vtx as u32);
        b.arg_dptr(vtx2color.dptr);
        b.arg_dptr(used.dptr);
    })?;
    Ok((used.last()?.count_ones() as usize, vtx2color))
}

/// CUDA version of `del_msh_cpu::vtx2color_pbd::from_uniform_mesh_with_vtx2elem`
/// * `elem2vtx` - flat array with the same number of vertices for each element
///
/// Returns `(num_color, vtx2color)`
pub fn from_uniform_mesh_with_vtx2elem(
    stream: cu::CUstream,
    elem2vtx: &CuVec<u32>,
    num_elem: usize,
    vtx2idx_offset: &CuVec<u32>,
    idx2elem: &CuVec<u32>,
    seed: u32,
) -> Result<(usize, CuVecMut<u32>), String> {
    let (vtx2jdx_offset, jdx2vtx) = crate::vtx2vtx::from_uniform_mesh_with_vtx2elem(
        stream,
        elem2vtx,
        num_elem,
        vtx2idx_offset,
        idx2elem,
        false,
    )?;
    from_vtx2vtx(stream, &vtx2jdx_offset, &jdx2vtx, seed)
}

/// CUDA version of `del_msh_cpu::vtx2color_pbd::from_uniform_mesh`
/// * `elem2vtx` - flat array with the same number of vertices for each element
///
/// Returns `(num_color, vtx2color)`
pub fn from_uniform_mesh(
    stream: cu::CUstream,
    elem2vtx: &CuVec<u32>,
    num_elem: usize,
    num_vtx: usize,
    seed: u32,
) -> Result<(usize, CuVecMut<u32>), String> {
    let (vtx2idx_offset, idx2elem) =
        crate::vtx2elem::from_uniform_mesh(stream, elem2vtx, num_elem, num_vtx)?;
    from_uniform_mesh_with_vtx2elem(stream, elem2vtx, num_elem, &vtx2idx_offset, &idx2elem, seed)
}

/// CUDA version of `del_msh_cpu::vtx2color_pbd::color2vtx`
///
/// Returns `(color2idx_offset, idx2vtx)`
pub fn color2vtx(
    stream: cu::CUstream,
    vtx2color: &CuVec<u32>,
    num_color: usize,
) -> Result<(CuVecMut<u32>, CuVecMut<u32>), String> {
    let num_vtx = vtx2color.n;
    let color2idx_offset = CuVecMut::<u32>::alloc_zeros(num_color + 1, stream)?;
    let idx2vtx = CuVecMut::<u32>::with_capacity(num_vtx)?;
    if num_vtx == 0 {
        return Ok((color2idx_offset, idx2vtx));
    }
    let idx2color = CuVecMut::<u32>::with_capacity(num_vtx)?;
    del_cudarc::memcpy_d2d_32(idx2color.dptr, vtx2color.dptr, num_vtx, stream)?;
    del_cudarc::array1d::set_consecutive_sequence(stream, &idx2vtx);
    // The vertices of each color are in the ascending order because the sort is stable
    del_cudarc::sort_by_key_u32::radix_sort_by_key_u32(stream, &idx2color, &idx2vtx)?;
    del_cudarc::offset_array::inverse_map(stream, &idx2color, &color2idx_offset);
    Ok((color2idx_offset, idx2vtx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::*;

    /// check that the result is the same as the CPU version
    fn compare<const NNODE: usize>(elem2vtx: &[[u32; NNODE]], num_vtx: usize, seed: u32) {
        let (num_color0, vtx2color0) =
            del_msh_cpu::vtx2color_pbd::from_uniform_mesh(elem2vtx, num_vtx, seed).unwrap();
        let color2vtx0 = del_msh_cpu::vtx2color_pbd::color2vtx(&vtx2color0, num_color0);
        with_stream(|stream| {
            let num_elem = elem2vtx.len();
            let elem2vtx = gpu(elem2vtx.as_flattened());
            let (num_color, vtx2color) =
                from_uniform_mesh(stream, &elem2vtx, num_elem, num_vtx, seed).unwrap();
            assert_eq!(num_color, num_color0);
            assert_eq!(cpu(&vtx2color), vtx2color0);
            let (color2idx_offset, idx2vtx) = color2vtx(stream, &vtx2color, num_color).unwrap();
            assert_eq!((cpu(&color2idx_offset), cpu(&idx2vtx)), color2vtx0);
        });
    }

    #[test]
    fn test_trimesh() {
        let (tri2vtx, vtx2xyz) =
            del_msh_cpu::trimesh3_primitive::torus_zup::<u32, f32>(1.0, 0.3, 256, 128);
        for seed in [0, 1, 2, u32::MAX] {
            compare(&tri2vtx, vtx2xyz.len(), seed);
        }
        // the degree of the poles is much larger than that of the other vertices
        let sphere = del_msh_cpu::trimesh3_primitive::sphere_yup::<u32, f32>(1.0, 32, 128);
        compare(&sphere.tri2vtx, sphere.vtx2xyz.len(), 0);
    }

    #[test]
    fn test_tetmesh() {
        let (tet2vtx, vtx2xyz) =
            del_msh_cpu::isosurface_stuffing::bcc_lattice::<f32>(16, 1. / 16., &[0.; 3]);
        let tet2vtx: Vec<[u32; 4]> = tet2vtx.iter().map(|t| t.map(|i| i as u32)).collect();
        for seed in 0..3 {
            compare(&tet2vtx, vtx2xyz.len(), seed);
        }
    }

    #[test]
    fn test_isolated_vertices() {
        compare(&[[1, 2, 4]], 6, 0);
        with_stream(|stream| {
            // no edge
            let (num_color, vtx2color) = from_vtx2vtx(stream, &gpu(&[0; 4]), &gpu(&[]), 0).unwrap();
            assert_eq!((num_color, cpu(&vtx2color)), (1, vec![0; 3]));
            // no vertex
            let (num_color, vtx2color) = from_vtx2vtx(stream, &gpu(&[0]), &gpu(&[]), 0).unwrap();
            assert_eq!((num_color, vtx2color.n), (0, 0));
            let (color2idx_offset, idx2vtx) = color2vtx(stream, &vtx2color, num_color).unwrap();
            assert_eq!((cpu(&color2idx_offset), idx2vtx.n), (vec![0], 0));
        });
    }

    #[test]
    fn test_complete_graph() {
        const N: usize = MAX_NUM_COLOR + 1;
        let k64: [u32; N - 1] = std::array::from_fn(|i| i as u32);
        compare(&[k64], N - 1, 0);
        // too many colors are necessary
        let k65: [u32; N] = std::array::from_fn(|i| i as u32);
        assert!(del_msh_cpu::vtx2color_pbd::from_uniform_mesh(&[k65], N, 0).is_err());
        with_stream(|stream| {
            assert!(from_uniform_mesh(stream, &gpu(&k65), 1, N, 0).is_err());
        });
    }

    #[test]
    fn test_self_loop() {
        // the adjacency can contain the vertex itself
        let s = Scene::new();
        let num_vtx = s.vtx2xyz.len();
        let (vtx2idx, idx2vtx) = del_msh_cpu::vtx2vtx::from_uniform_mesh(&s.tri2vtx, num_vtx, true);
        let expected = del_msh_cpu::vtx2color_pbd::from_vtx2vtx(&vtx2idx, &idx2vtx, 0).unwrap();
        with_stream(|stream| {
            let (num_color, vtx2color) =
                from_vtx2vtx(stream, &gpu(&vtx2idx), &gpu(&idx2vtx), 0).unwrap();
            assert_eq!((num_color, cpu(&vtx2color)), expected);
        });
    }
}
