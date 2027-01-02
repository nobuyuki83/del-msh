use crate::{kernels::VTX2VTX as MODULE, MtlVec, MtlVecMut, Queue};
use del_objc2_metal::{array1d, run, to_u32};

/// number of vertices, after checking the sizes of the arrays of the values on the vertices
fn check_size(
    vtx2idx_offset: &MtlVec<u32>,
    num_vdim: usize,
    vtx2vals: &[&MtlVec<f32>],
) -> Result<usize, String> {
    let num_vtx = vtx2idx_offset
        .n
        .checked_sub(1)
        .ok_or("the offset array is empty")?;
    // the kernels compute the index of the values in uint32
    to_u32(num_vtx * num_vdim)?;
    for vtx2val in vtx2vals {
        if vtx2val.n != num_vtx * num_vdim {
            return Err(format!(
                "the number of values {} should be {num_vtx} * {num_vdim}",
                vtx2val.n
            ));
        }
    }
    Ok(num_vtx)
}

/// Metal version of `del_msh_cpu::vtx2vtx::graph_screened_poisson`
/// * `num_vdim` - number of the values for each vertex
#[allow(clippy::too_many_arguments)]
pub fn graph_screened_poisson(
    queue: &Queue,
    vtx2idx_offset: &MtlVec<u32>,
    idx2vtx: &MtlVec<u32>,
    lambda: f32,
    num_vdim: usize,
    vtx2lhs: &MtlVecMut<f32>,
    vtx2rhs: &MtlVec<f32>,
    num_iter: usize,
    vtx2lhstmp: &MtlVecMut<f32>,
) -> Result<(), String> {
    let num_vtx = check_size(vtx2idx_offset, num_vdim, &[vtx2lhs, vtx2rhs, vtx2lhstmp])?;
    run(queue, |l| {
        for _iter in 0..num_iter {
            for (next, prev) in [(vtx2lhstmp, vtx2lhs), (vtx2lhs, vtx2lhstmp)] {
                l.launch(&MODULE, "graph_screened_poisson", num_vtx, |b| {
                    b.arg_vec(vtx2idx_offset);
                    b.arg_vec(idx2vtx);
                    b.arg_f32(lambda);
                    b.arg_u32(num_vdim as u32);
                    b.arg_vec(next);
                    b.arg_vec(prev);
                    b.arg_vec(vtx2rhs);
                })?;
            }
        }
        Ok(())
    })
}

/// Metal version of `del_msh_cpu::vtx2vtx::laplacian_smoothing`
#[allow(clippy::too_many_arguments)]
pub fn laplacian_smoothing(
    queue: &Queue,
    vtx2idx_offset: &MtlVec<u32>,
    idx2vtx: &MtlVec<u32>,
    lambda: f32,
    num_vdim: usize,
    vtx2val: &MtlVecMut<f32>,
    vtx2ave: &MtlVecMut<f32>,
    num_iter: usize,
) -> Result<(), String> {
    let num_vtx = check_size(vtx2idx_offset, num_vdim, &[vtx2val, vtx2ave])?;
    run(queue, |l| {
        for _iter in 0..num_iter {
            l.launch(&MODULE, "laplacian_smoothing", num_vtx, |b| {
                b.arg_vec(vtx2idx_offset);
                b.arg_vec(idx2vtx);
                b.arg_f32(lambda);
                b.arg_u32(num_vdim as u32);
                b.arg_vec(vtx2val);
                b.arg_vec(vtx2ave);
            })?;
            array1d::copy(l, vtx2ave, vtx2val)?;
        }
        Ok(())
    })
}

/// Metal version of `del_msh_cpu::vtx2vtx::multiply_graph_laplacian`
pub fn multiply_graph_laplacian(
    queue: &Queue,
    vtx2idx_offset: &MtlVec<u32>,
    idx2vtx: &MtlVec<u32>,
    num_vdim: usize,
    vtx2rhs: &MtlVec<f32>,
    vtx2lhs: &MtlVecMut<f32>,
) -> Result<(), String> {
    let num_vtx = check_size(vtx2idx_offset, num_vdim, &[vtx2rhs, vtx2lhs])?;
    run(queue, |l| {
        l.launch(&MODULE, "multiply_graph_laplacian", num_vtx, |b| {
            b.arg_vec(vtx2idx_offset);
            b.arg_vec(idx2vtx);
            b.arg_u32(num_vdim as u32);
            b.arg_vec(vtx2rhs);
            b.arg_vec(vtx2lhs);
        })?;
        Ok(())
    })
}

#[test]
fn test_compare_with_cpu() {
    use crate::test_util::*;
    use del_msh_cpu::vtx2vtx as cpu_vtx2vtx;
    let queue = crate::create_command_queue().unwrap();
    let mesh = del_msh_cpu::trimesh3_primitive::sphere_yup::<u32, f32>(0.8, 32, 32);
    let num_vtx = mesh.vtx2xyz.len();
    let (vtx2idx_offset, idx2vtx) =
        cpu_vtx2vtx::from_uniform_mesh::<u32, 3>(&mesh.tri2vtx, num_vtx, false);
    let (d_vtx2idx_offset, d_idx2vtx) = (gpu(&queue, &vtx2idx_offset), gpu(&queue, &idx2vtx));
    let lambda = 0.7;
    // scalar, 2D and 3D vectors, and 3x4 affine matrix.
    // 100 iterations need several command buffers
    for (num_vdim, num_iter) in [(1, 5), (2, 5), (3, 100), (12, 5), (3, 0)] {
        let val0 = random(num_vtx * num_vdim, 0);
        let val1 = random(num_vtx * num_vdim, 1);
        {
            let mut expected = val1.clone();
            let mut tmp = vec![0f32; val0.len()];
            cpu_vtx2vtx::graph_screened_poisson(
                &vtx2idx_offset,
                &idx2vtx,
                lambda,
                num_vdim,
                &mut expected,
                &val0,
                num_iter,
                &mut tmp,
            );
            let (lhs, rhs) = (gpu(&queue, &val1), gpu(&queue, &val0));
            let tmp = gpu(&queue, &vec![0f32; val0.len()]);
            graph_screened_poisson(
                &queue,
                &d_vtx2idx_offset,
                &d_idx2vtx,
                lambda,
                num_vdim,
                &lhs,
                &rhs,
                num_iter,
                &tmp,
            )
            .unwrap();
            assert_close(&cpu(&lhs), &expected, 1.0e-5);
            assert_eq!(cpu(&rhs), val0);
        }
        {
            // the averaged values keep the influence of the initial `vtx2ave`
            let (mut expected, mut ave) = (val0.clone(), val1.clone());
            cpu_vtx2vtx::laplacian_smoothing(
                &vtx2idx_offset,
                &idx2vtx,
                lambda,
                num_vdim,
                &mut expected,
                &mut ave,
                num_iter,
            );
            let (d_val, d_ave) = (gpu(&queue, &val0), gpu(&queue, &val1));
            laplacian_smoothing(
                &queue,
                &d_vtx2idx_offset,
                &d_idx2vtx,
                lambda,
                num_vdim,
                &d_val,
                &d_ave,
                num_iter,
            )
            .unwrap();
            assert_close(&cpu(&d_val), &expected, 1.0e-5);
            assert_close(&cpu(&d_ave), &ave, 1.0e-5);
        }
        {
            let mut expected = vec![0f32; val0.len()];
            cpu_vtx2vtx::multiply_graph_laplacian(
                &vtx2idx_offset,
                &idx2vtx,
                num_vdim,
                &val0,
                &mut expected,
            );
            let lhs = gpu(&queue, &val1);
            multiply_graph_laplacian(
                &queue,
                &d_vtx2idx_offset,
                &d_idx2vtx,
                num_vdim,
                &gpu(&queue, &val0),
                &lhs,
            )
            .unwrap();
            assert_close(&cpu(&lhs), &expected, 1.0e-5);
        }
    }
}

#[test]
fn test_invalid_size() {
    use crate::test_util::*;
    let queue = crate::create_command_queue().unwrap();
    let (vtx2idx_offset, idx2vtx) = (gpu(&queue, &[0u32, 1, 2]), gpu(&queue, &[1u32, 0]));
    let (rhs, lhs) = (gpu(&queue, &[0f32; 6]), gpu(&queue, &[0f32; 5]));
    assert!(multiply_graph_laplacian(&queue, &vtx2idx_offset, &idx2vtx, 3, &rhs, &lhs).is_err());
}
