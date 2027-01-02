//! Conjugate Gradient (CG) method. This is the counterpart of `del_msh_cpu::linear_solver::cg`

use crate::{kernels::LINEAR_SOLVER_CG as MODULE, MtlVec, MtlVecMut, Queue};
use del_objc2_metal::{run, to_u32, Error, Groups, Scratch, Stream};

/// This should be the same as the one in "cg.metal"
const GROUP_SIZE: usize = 256;

/// The CPU checks the convergence after this number of iterations, because waiting for the GPU takes time.
/// The kernels do nothing after the convergence, so the number does not change the result
const NUM_ITER_PER_CHECK: usize = 16;

/// Temporary memory. Keep it while solving many linear systems, because the allocation takes time
#[derive(Default)]
pub struct Workspace {
    state: Scratch<u32>,
    iter2ratio: Scratch<f32>,
    group2sum: Scratch<[f32; 2]>,
    row2inv: Scratch<f32>,
    p_vec: Scratch<f32>,
    ap_vec: Scratch<f32>,
    pr_vec: Scratch<f32>,
}

/// names of the kernels that depend on the size of the blocks
struct Kernels {
    initialize: &'static str,
    mult_mat: &'static str,
    update_solution: &'static str,
    precondition: &'static str,
    update_direction: &'static str,
}

const KERNELS_2: Kernels = Kernels {
    initialize: "initialize_2",
    mult_mat: "mult_mat_2",
    update_solution: "update_solution_2",
    precondition: "precondition_2",
    update_direction: "update_direction_2",
};

const KERNELS_3: Kernels = Kernels {
    initialize: "initialize_3",
    mult_mat: "mult_mat_3",
    update_solution: "update_solution_3",
    precondition: "precondition_3",
    update_direction: "update_direction_3",
};

/// Solve `[A]{u} = {r}` for a symmetric positive definite block sparse matrix using the CG method
/// with the block Jacobi preconditioner (i.e., the inverse of the diagonal blocks)
///
/// * `NDIMVAL` - number of the degrees of freedom of a vertex. This should be 2 or 3
/// * `BLKSIZE` - `NDIMVAL * NDIMVAL`
/// * `r_vec` - right-hand side. This is overwritten by the residual
/// * `u_vec` - solution. The iteration starts from zero
/// * `conv_ratio_tol` - the iteration stops if the norm of the residual relative to the initial one is below this.
///   The actual residual `{r} - [A]{u}` can be larger, because the rounding error of `f32` accumulates
/// * `row2idx_offset`, `idx2col`, `idx2val` - off-diagonal blocks (column-major)
/// * `row2val` - diagonal blocks (column-major)
///
/// # Return
/// Relative norm of the residual after each iteration. The last one is not below `conv_ratio_tol` if the
/// iteration did not converge. This is empty if the right-hand side is zero.
///
/// An error is returned if the matrix turns out not to be positive definite.
#[allow(clippy::too_many_arguments)]
pub fn conjugate_gradient_block_jacobi<const NDIMVAL: usize, const BLKSIZE: usize>(
    queue: &Queue,
    r_vec: &MtlVecMut<[f32; NDIMVAL]>,
    u_vec: &MtlVecMut<[f32; NDIMVAL]>,
    conv_ratio_tol: f32,
    max_iteration: usize,
    row2idx_offset: &MtlVec<u32>,
    idx2col: &MtlVec<u32>,
    idx2val: &MtlVec<[f32; BLKSIZE]>,
    row2val: &MtlVec<[f32; BLKSIZE]>,
    workspace: &mut Workspace,
) -> Result<Vec<f32>, String> {
    let kernels = match (NDIMVAL, BLKSIZE) {
        (2, 4) => &KERNELS_2,
        (3, 9) => &KERNELS_3,
        _ => {
            return Err(format!(
                "{NDIMVAL} dimensions with the block size {BLKSIZE} is not supported"
            ))
        }
    };
    let num_blk = row2val.n;
    for (name, n, expected) in [
        ("r_vec", r_vec.n, num_blk),
        ("u_vec", u_vec.n, num_blk),
        ("row2idx_offset", row2idx_offset.n, num_blk + 1),
        ("idx2val", idx2val.n, idx2col.n),
    ] {
        if n != expected {
            return Err(format!("the size of `{name}` is {n}, not {expected}"));
        }
    }
    if num_blk == 0 {
        return Ok(vec![]);
    }
    // the kernels compute the index of the columns of the blocks in uint32
    to_u32(num_blk * NDIMVAL)?;
    to_u32(idx2col.n * NDIMVAL)?;
    let num_group = num_blk.div_ceil(GROUP_SIZE);
    run(queue, |l| {
        let state = workspace.state.view(l, 6)?;
        let iter2ratio = workspace.iter2ratio.view(l, max_iteration.max(1))?;
        let group2sum = workspace.group2sum.view(l, num_group)?;
        let row2inv = workspace.row2inv.view(l, num_blk * BLKSIZE)?;
        let p_vec = workspace.p_vec.view(l, num_blk * NDIMVAL)?;
        let ap_vec = workspace.ap_vec.view(l, num_blk * NDIMVAL)?;
        let pr_vec = workspace.pr_vec.view(l, num_blk * NDIMVAL)?;
        let groups = || Groups {
            grid: (num_group, 1),
            size: (GROUP_SIZE, 1),
            // a SIMD group has at least four threads
            memory: &[GROUP_SIZE / 4 * size_of::<[f32; 2]>()],
        };
        // compute the next direction from the residual
        let update_direction = |l: &mut Stream, is_first: bool| -> Result<(), Error> {
            l.launch_groups(&MODULE, kernels.precondition, groups(), |b| {
                b.arg_vec(&state);
                b.arg_u32(num_blk as u32);
                b.arg_vec(&row2inv);
                b.arg_vec(r_vec);
                b.arg_vec(&pr_vec);
                b.arg_vec(&group2sum);
            })?;
            l.launch(&MODULE, "set_beta", 1, |b| {
                b.arg_vec(&state);
                b.arg_u32(num_group as u32);
                b.arg_vec(&group2sum);
                b.arg_u32(is_first as u32);
                b.arg_f32(conv_ratio_tol);
                b.arg_vec(&iter2ratio);
            })?;
            l.launch(&MODULE, kernels.update_direction, num_blk, |b| {
                b.arg_vec(&state);
                b.arg_vec(&pr_vec);
                b.arg_vec(&p_vec);
            })
        };
        state.fill(l, 0)?;
        l.launch(&MODULE, kernels.initialize, num_blk, |b| {
            b.arg_vec(row2val);
            b.arg_vec(&row2inv);
            b.arg_vec(u_vec);
        })?;
        update_direction(l, true)?;
        let mut num_launched = 0;
        loop {
            let num_iter = NUM_ITER_PER_CHECK.min(max_iteration - num_launched);
            for _iter in 0..num_iter {
                l.launch_groups(&MODULE, kernels.mult_mat, groups(), |b| {
                    b.arg_vec(&state);
                    b.arg_u32(num_blk as u32);
                    b.arg_vec(row2idx_offset);
                    b.arg_vec(idx2col);
                    b.arg_vec(idx2val);
                    b.arg_vec(row2val);
                    b.arg_vec(&p_vec);
                    b.arg_vec(&ap_vec);
                    b.arg_vec(&group2sum);
                })?;
                l.launch(&MODULE, "set_alpha", 1, |b| {
                    b.arg_vec(&state);
                    b.arg_u32(num_group as u32);
                    b.arg_vec(&group2sum);
                })?;
                l.launch(&MODULE, kernels.update_solution, num_blk, |b| {
                    b.arg_vec(&state);
                    b.arg_vec(&p_vec);
                    b.arg_vec(&ap_vec);
                    b.arg_vec(u_vec);
                    b.arg_vec(r_vec);
                })?;
                update_direction(l, false)?;
            }
            num_launched += num_iter;
            l.synchronize()?;
            // the kernels are finished
            let (status, conv_hist) = unsafe {
                let state = state.as_slice()?;
                (state[0], &iter2ratio.as_slice()?[..state[1] as usize])
            };
            // the residual is not finite if a diagonal block is singular
            if status == 2 || conv_hist.iter().any(|ratio| !ratio.is_finite()) {
                return Err("the matrix is not positive definite".to_string());
            }
            if status == 1 || num_launched == max_iteration {
                return Ok(conv_hist.to_vec());
            }
        }
    })
}

#[test]
fn test_compare_with_cpu() {
    compare_with_cpu::<2, 4>();
    compare_with_cpu::<3, 9>();
}

#[cfg(test)]
fn compare_with_cpu<const NDIM: usize, const BLKSIZE: usize>() {
    use crate::test_util::*;
    use del_msh_cpu::linear_solver::{additive_schwarz, cg, sparse_square::MatrixOwned};
    use del_msh_cpu::vtx2xn;
    let queue = crate::create_command_queue().unwrap();
    // the memory is reused for the matrices of different sizes
    let mut workspace = Workspace::default();
    for (ndiv, seed) in [(8, 0), (40, 1), (16, 2)] {
        let mesh = del_msh_cpu::trimesh3_primitive::sphere_yup::<usize, f32>(0.8, ndiv, ndiv);
        let num_vtx = mesh.vtx2xyz.len();
        let edge2vtx = del_msh_cpu::edge2vtx::from_triangle_mesh(&mesh.tri2vtx, num_vtx);
        let (vtx2idx_offset, idx2vtx) =
            del_msh_cpu::vtx2vtx::from_uniform_mesh::<usize, 3>(&mesh.tri2vtx, num_vtx, false);
        // The energy is the sum of `|B0 * u0 - B1 * u1|^2` for the edges, where `B0` and `B1` have
        // `NDIM - 1` rows. The off-diagonal blocks are not symmetric
        let mut mat = MatrixOwned::<[f64; BLKSIZE], usize>::from_vtx2vtx(&vtx2idx_offset, &idx2vtx);
        for val in mat.row2val.iter_mut() {
            *val = std::array::from_fn(|k| if k % (NDIM + 1) == 0 { 0.01 } else { 0. });
        }
        let num_coeff = 2 * NDIM * (NDIM - 1);
        let edge2coeff = random(edge2vtx.len() * num_coeff, seed);
        let mut col2idx = vec![];
        for (node2vtx, b) in edge2vtx.iter().zip(edge2coeff.chunks(num_coeff)) {
            let emat = [0, 1].map(|i| {
                [0, 1].map(|j| {
                    let sign = if i == j { 1. } else { -1. };
                    std::array::from_fn(|k| {
                        let (i_dim, j_dim) = (k % NDIM, k / NDIM);
                        let row = |i: usize, i_dim: usize| {
                            &b[(i * NDIM + i_dim) * (NDIM - 1)..][..NDIM - 1]
                        };
                        std::iter::zip(row(i, i_dim), row(j, j_dim))
                            .map(|(&a, &b)| a as f64 * b as f64)
                            .sum::<f64>()
                            * sign
                    })
                })
            });
            mat.merge(&emat, node2vtx, &mut col2idx);
        }
        // the block Jacobi preconditioner is the additive Schwarz preconditioner where a cluster has one vertex
        let vtxs: Vec<u32> = (0..num_vtx as u32 + 1).collect();
        let mut precond = additive_schwarz::Preconditioner::<f64, NDIM>::new(
            &mat.row2idx,
            &mat.idx2col,
            &vtxs[..num_vtx],
            &vtxs,
            &vtxs[..num_vtx],
            1,
        );
        precond.set_value(&mat.row2val, &mat.idx2val).unwrap();
        let mult_vec = |x: &[[f64; NDIM]]| {
            let mut y = vec![[0.; NDIM]; num_vtx];
            mat.mult_vec(&mut y, 0., 1., x);
            y
        };
        let rhs = random(num_vtx * NDIM, seed + 10)
            .as_chunks::<NDIM>()
            .0
            .to_vec();
        let rhs64: Vec<_> = rhs.iter().map(|v| v.map(|v| v as f64)).collect();
        let solve_cpu = |tol: f64| {
            let precond = |r: &[[f64; NDIM]]| {
                let mut z = vec![[0.; NDIM]; num_vtx];
                precond.apply(&mut z, r);
                z
            };
            cg::conjugate_gradient_matrix_free(rhs64.clone(), mult_vec, precond, tol, 1000)
        };
        let d_mat = Mat::from_cpu(&queue, &mat);
        let tol = 1.0e-4;
        let (x, hist) = d_mat
            .solve(&queue, &rhs, tol, 1000, &mut workspace)
            .unwrap();
        assert!(*hist.last().unwrap() < tol);
        assert!(hist[..hist.len() - 1].iter().all(|&ratio| ratio >= tol));
        // the residual computed from the solution
        let x64: Vec<_> = x.iter().map(|v| v.map(|v| v as f64)).collect();
        let mut res = mult_vec(&x64);
        vtx2xn::add_scaled_vector(&mut res, -1., &rhs64);
        let ratio = (vtx2xn::dot(&res, &res) / vtx2xn::dot(&rhs64, &rhs64)).sqrt();
        println!("{num_vtx} vtx, {} iterations, residual {ratio}", hist.len());
        assert!(ratio < 2.0 * tol as f64);
        // the iteration is the same as the CPU version until the rounding error accumulates
        let (_, hist_cpu) = solve_cpu(tol as f64);
        assert!(hist_cpu.len() > NUM_ITER_PER_CHECK);
        assert!(hist.len().abs_diff(hist_cpu.len()) <= 1 + hist_cpu.len() / 20);
        for (a, b) in hist.iter().zip(&hist_cpu).take(10) {
            assert!((*a as f64 / b - 1.).abs() < 1.0e-3, "{a} {b}");
        }
        // the accurate solution
        let (x_cpu, _) = solve_cpu(1.0e-10);
        let x_cpu: Vec<_> = x_cpu.iter().map(|v| v.map(|v| v as f32)).collect();
        assert_close(x.as_flattened(), x_cpu.as_flattened(), 2.0e-3);
        // stop before the convergence
        for max_iteration in [0, 1, 17] {
            let (_, hist1) = d_mat
                .solve(&queue, &rhs, tol, max_iteration, &mut workspace)
                .unwrap();
            assert_eq!(hist1, hist[..max_iteration]);
        }
    }
}

/// matrix `[[2I, I], [I, 3I]]` multiplied by `scale`
#[cfg(test)]
fn small_mat(queue: &Queue, scale: f32) -> crate::test_util::Mat<3, 9> {
    use crate::test_util::{gpu, Mat};
    let diag = |v: f32| [v, 0., 0., 0., v, 0., 0., 0., v].map(|v| v * scale);
    Mat {
        row2idx_offset: gpu(queue, &[0, 1, 2]),
        idx2col: gpu(queue, &[1, 0]),
        idx2val: gpu(queue, &[diag(1.); 2]),
        row2val: gpu(queue, &[diag(2.), diag(3.)]),
    }
}

/// the scale of the right-hand side and the matrix is arbitrary
#[test]
fn test_scale() {
    let queue = crate::create_command_queue().unwrap();
    let mut workspace = Workspace::default();
    for (scale_rhs, scale_mat) in [(1., 1.), (1.0e-10, 1.), (1., 1.0e-15), (1., 1.0e15)] {
        let mat = small_mat(&queue, scale_mat);
        let rhs = [[4. * scale_rhs; 3], [7. * scale_rhs; 3]];
        let (x, _) = mat.solve(&queue, &rhs, 1.0e-5, 10, &mut workspace).unwrap();
        for (x, expected) in x.iter().zip([1., 2.]) {
            for v in x {
                let v = v / scale_rhs * scale_mat;
                assert!((v - expected).abs() < 1.0e-4, "{scale_rhs} {scale_mat} {v}");
            }
        }
    }
    // the solution is zero without NaN if the right-hand side is exactly zero
    let (x, hist) = small_mat(&queue, 1.)
        .solve(&queue, &[[0.; 3]; 2], 1.0e-5, 10, &mut workspace)
        .unwrap();
    assert_eq!(x, [[0.; 3]; 2]);
    assert!(hist.is_empty());
}

#[test]
fn test_invalid_input() {
    let queue = crate::create_command_queue().unwrap();
    let mut workspace = Workspace::default();
    let rhs = [[4., 3., 2.], [7., -1., 1.]];
    let mut solve = |mat: &crate::test_util::Mat<3, 9>, rhs: &[[f32; 3]]| {
        mat.solve(&queue, rhs, 1.0e-5, 10, &mut workspace)
    };
    assert!(solve(&small_mat(&queue, 1.), &rhs).is_ok());
    // negative definite, and singular
    assert!(solve(&small_mat(&queue, -1.), &rhs).is_err());
    assert!(solve(&small_mat(&queue, 0.), &rhs).is_err());
    // the sizes are different
    assert!(solve(&small_mat(&queue, 1.), &rhs[..1]).is_err());
}
