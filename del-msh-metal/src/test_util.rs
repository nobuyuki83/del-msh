use crate::linear_solver::{cg, sparse_square::MergeMap};
use crate::{Element, MtlVec, MtlVecMut, Queue};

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
    mat: &del_msh_cpu::linear_solver::sparse_square::MatrixOwned<MAT, usize>,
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
    pub fn from_cpu(
        queue: &Queue,
        mat: &del_msh_cpu::linear_solver::sparse_square::MatrixOwned<[f64; BLKSIZE], usize>,
    ) -> Self {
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
