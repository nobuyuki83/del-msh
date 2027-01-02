use crate::linear_solver::{cg, sparse_square::MergeMap};
use crate::{Element, MtlVec, MtlVecMut, Queue};
use del_msh_cpu::{linear_solver::sparse_square::MatrixOwned, vtx2xn};

pub fn gpu<T: Element>(queue: &Queue, v: &[T]) -> MtlVecMut<T> {
    MtlVecMut::from_slice(queue, v).unwrap()
}

/// The functions in this crate return after the kernels finished
pub fn cpu<T: Element>(v: &MtlVec<T>) -> Vec<T> {
    unsafe { v.as_slice() }.unwrap().to_vec()
}

/// check that the maximum difference is less than `tol` times the maximum magnitude of `expected`
pub fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(scale > 0. && scale.is_finite(), "scale: {scale}");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol * scale,
            "{i}: {a} {b} (scale: {scale})"
        );
    }
}

pub fn random(num: usize, seed: u64) -> Vec<f32> {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(seed);
    (0..num).map(|_| rng.random_range(-1f32..1f32)).collect()
}

/// map to add the element matrices of `elem2vtx` to a matrix that has the same structure as `mat`
pub fn merge_map_from_cpu<MAT, const NNODE: usize>(
    queue: &Queue,
    elem2vtx: &[[usize; NNODE]],
    mat: &MatrixOwned<MAT, usize>,
) -> MergeMap {
    let map = del_msh_cpu::linear_solver::sparse_square::MergeMap::from_uniform_mesh(
        elem2vtx,
        &mat.row2idx,
        &mat.idx2col,
    );
    let gpu = |v: &[usize]| {
        let v: Vec<_> = v.iter().map(|&v| v as u32).collect();
        MtlVec::from_slice(queue, &v).unwrap()
    };
    MergeMap {
        idx2jdx_offset: gpu(&map.idx2jdx_offset),
        jdx2eblk: gpu(&map.jdx2eblk),
        row2kdx_offset: gpu(&map.row2kdx_offset),
        kdx2eblk: gpu(&map.kdx2eblk),
    }
}

/// block sparse matrix on the GPU
pub struct Mat<const NDIMVAL: usize, const BLKSIZE: usize> {
    pub row2idx_offset: MtlVecMut<u32>,
    pub idx2col: MtlVecMut<u32>,
    pub idx2val: MtlVecMut<[f32; BLKSIZE]>,
    pub row2val: MtlVecMut<[f32; BLKSIZE]>,
}

impl<const NDIMVAL: usize, const BLKSIZE: usize> Mat<NDIMVAL, BLKSIZE> {
    pub fn from_cpu(queue: &Queue, mat: &MatrixOwned<[f64; BLKSIZE], usize>) -> Self {
        let to_u32 = |v: &[usize]| v.iter().map(|&v| v as u32).collect::<Vec<_>>();
        let to_f32 =
            |v: &[[f64; BLKSIZE]]| -> Vec<_> { v.iter().map(|v| v.map(|v| v as f32)).collect() };
        Self {
            row2idx_offset: gpu(queue, &to_u32(&mat.row2idx)),
            idx2col: gpu(queue, &to_u32(&mat.idx2col)),
            idx2val: gpu(queue, &to_f32(&mat.idx2val)),
            row2val: gpu(queue, &to_f32(&mat.row2val)),
        }
    }

    /// solution, and the relative norm of the residual after each iteration
    #[allow(clippy::type_complexity)]
    pub fn solve(
        &self,
        queue: &Queue,
        rhs: &[[f32; NDIMVAL]],
        tol: f32,
        max_iteration: usize,
        workspace: &mut cg::Workspace,
    ) -> Result<(Vec<[f32; NDIMVAL]>, Vec<f32>), String> {
        let r_vec = gpu(queue, rhs);
        // the initial value is ignored
        let u_vec = gpu(queue, &vec![[f32::NAN; NDIMVAL]; rhs.len()]);
        let conv_hist = cg::conjugate_gradient_block_jacobi(
            queue,
            &r_vec,
            &u_vec,
            tol,
            max_iteration,
            &self.row2idx_offset,
            &self.idx2col,
            &self.idx2val,
            &self.row2val,
            workspace,
        )?;
        Ok((cpu(&u_vec), conv_hist))
    }
}

pub fn to_f32<const N: usize>(v: &[[f64; N]]) -> Vec<[f32; N]> {
    v.iter().map(|v| v.map(|v| v as f32)).collect()
}

pub fn to_u32<const N: usize>(v: &[[usize; N]]) -> Vec<[u32; N]> {
    v.iter().map(|v| v.map(|v| v as u32)).collect()
}

pub fn norm<const N: usize>(v: &[[f64; N]]) -> f64 {
    vtx2xn::dot(v, v).sqrt()
}

pub fn diff<const N: usize>(a: &[[f64; N]], b: &[[f64; N]]) -> Vec<[f64; N]> {
    let mut res = a.to_vec();
    vtx2xn::add_scaled_vector(&mut res, -1., b);
    res
}

/// check the maximum difference of the matrices relative to the maximum magnitude
pub fn assert_close_mat<const NDIMVAL: usize, const BLKSIZE: usize>(
    actual: &Mat<NDIMVAL, BLKSIZE>,
    expected: &MatrixOwned<[f64; BLKSIZE], usize>,
    tol: f32,
) {
    for (actual, expected) in [
        (&actual.idx2val, &expected.idx2val),
        (&actual.row2val, &expected.row2val),
    ] {
        let expected = to_f32(expected);
        assert_close(cpu(actual).as_flattened(), expected.as_flattened(), tol);
    }
}

/// largest values in a simulation
#[derive(Default, Debug)]
pub struct Stats {
    pub num_solve: usize,
    pub num_iter: usize,
    /// norm of the residual relative to the right-hand side, computed in `f64`
    pub residual: f64,
    /// norm of the difference from the accurate solution, relative to the solution
    pub error: f64,
}

/// Solve `[A]{x} = {rhs}` on the GPU, and compare the solution with the CPU version
/// * `mat_cpu` - the matrix made by the CPU. This is used only for the comparison
pub fn solve_and_compare<const NDIMVAL: usize, const BLKSIZE: usize>(
    queue: &Queue,
    mat: &Mat<NDIMVAL, BLKSIZE>,
    mat_cpu: &MatrixOwned<[f64; BLKSIZE], usize>,
    rhs: &[[f64; NDIMVAL]],
    workspace: &mut cg::Workspace,
    stats: &mut Stats,
) -> Vec<[f64; NDIMVAL]> {
    // normalized because the range of `f32` is limited
    let scale = norm(rhs);
    let rhs32: Vec<_> = rhs.iter().map(|v| v.map(|v| (v / scale) as f32)).collect();
    let tol = 1.0e-4;
    let (x, conv_hist) = mat.solve(queue, &rhs32, tol, 2000, workspace).unwrap();
    assert!(*conv_hist.last().unwrap() < tol);
    let x: Vec<_> = x.iter().map(|v| v.map(|v| v as f64 * scale)).collect();
    //
    let mut ax = vec![[0.; NDIMVAL]; x.len()];
    mat_cpu.mult_vec(&mut ax, 0., 1., &x);
    let x_cpu = solve_cpu(mat_cpu, rhs);
    stats.num_solve += 1;
    stats.num_iter = stats.num_iter.max(conv_hist.len());
    stats.residual = stats.residual.max(norm(&diff(&ax, rhs)) / scale);
    stats.error = stats.error.max(norm(&diff(&x, &x_cpu)) / norm(&x_cpu));
    x
}

/// accurate solution of `[A]{x} = {rhs}`
fn solve_cpu<const NDIMVAL: usize, const BLKSIZE: usize>(
    mat: &MatrixOwned<[f64; BLKSIZE], usize>,
    rhs: &[[f64; NDIMVAL]],
) -> Vec<[f64; NDIMVAL]> {
    use del_msh_cpu::linear_solver::{cg, sparse_ilu};
    let ilu = sparse_ilu::factorize_ilu0::<_, NDIMVAL, BLKSIZE>(mat);
    let mut x = vec![];
    let tol = 1.0e-10;
    let hist = cg::preconditioned_conjugate_gradient(
        &mut rhs.to_vec(),
        &mut x,
        &mut vec![],
        &mut vec![],
        tol,
        1000,
        mat,
        &ilu,
    );
    assert!(*hist.last().unwrap() < tol * hist[0]);
    x
}

/// Minimize a function by the Newton's method with the line search
/// * `wdwddw` - value, gradient, and hessian. `None` if the function is not defined there
/// * `solve` - solution of `[ddw]{x} = {rhs}` from `(vtx2xyz, rhs, ddw)`
pub fn newton<const NDIMVAL: usize, MAT>(
    vtx2xyz_start: &[[f64; NDIMVAL]],
    tol_residual: f64,
    wdwddw: impl Fn(&[[f64; NDIMVAL]]) -> Option<(f64, Vec<[f64; NDIMVAL]>, MAT)>,
    mut solve: impl FnMut(&[[f64; NDIMVAL]], &[[f64; NDIMVAL]], &MAT) -> Vec<[f64; NDIMVAL]>,
) -> Vec<[f64; NDIMVAL]> {
    let mut vtx2xyz = vtx2xyz_start.to_vec();
    let (mut w, mut vtx2dw, mut ddw) = wdwddw(&vtx2xyz).unwrap();
    let mut num_newton = 0;
    while norm(&vtx2dw) > tol_residual {
        num_newton += 1;
        assert!(num_newton < 50, "the Newton's method did not converge");
        let rhs: Vec<_> = vtx2dw.iter().map(|v| v.map(|v| -v)).collect();
        let vtx2dir = solve(&vtx2xyz, &rhs, &ddw);
        let slope = vtx2xn::dot(&vtx2dir, &vtx2dw);
        assert!(slope < 0.);
        let mut scale = 1.;
        loop {
            let mut vtx2xyz_new = vtx2xyz.clone();
            vtx2xn::add_scaled_vector(&mut vtx2xyz_new, scale, &vtx2dir);
            // the last term is for the rounding error near the convergence
            let w_max = w + 1.0e-4 * scale * slope + 1.0e-12 * w.abs();
            if let Some(new) = wdwddw(&vtx2xyz_new).filter(|new| new.0 <= w_max) {
                vtx2xyz = vtx2xyz_new;
                (w, vtx2dw, ddw) = new;
                break;
            }
            scale *= 0.5;
            assert!(scale > 1.0e-10, "the line search failed");
        }
    }
    vtx2xyz
}
