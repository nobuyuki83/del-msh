//! direct solver for block tri-diagonal linear systems
//!
//! The matrix arises from the energy on a polyline whose elements consist of two consecutive
//! vertices (e.g., stretching of the edges).

use crate::sparse_solver::block_banded;

/// * `N` - dimension of a block
/// * `NN` - size of a block (i.e., `N * N`)
pub type BlockTriDiagonalMatrix<T, const N: usize, const NN: usize> =
    block_banded::BlockBandedMatrix<T, N, NN, 3>;

/// * `N` - dimension of a block
/// * `NN` - size of a block (i.e., `N * N`)
pub type LinearSystem<T, const N: usize, const NN: usize> = block_banded::LinearSystem<T, N, NN, 3>;

#[cfg(test)]
mod tests {
    use super::{BlockTriDiagonalMatrix, LinearSystem};
    use rand::{RngExt, SeedableRng};

    /// recover the known solution of non-symmetric diagonally-dominant systems
    #[test]
    fn random_matrix() {
        use del_geo_core::{matn_col_major::mult_vec, vecn::add_in_place};
        const N: usize = 3;
        const NN: usize = N * N;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
        for num_blk in 1..10 {
            let mut mat = BlockTriDiagonalMatrix::<f64, N, NN>::new(num_blk);
            let x_trg: Vec<[f64; N]> = (0..num_blk)
                .map(|_| std::array::from_fn(|_| rng.random_range(-1.0..1.0)))
                .collect();
            let mut vec = vec![[0.0; N]; num_blk];
            for (i_blk, b) in vec.iter_mut().enumerate() {
                for (j_blk, x) in x_trg.iter().enumerate() {
                    assert_eq!(
                        mat.block(i_blk, j_blk).is_some(),
                        i_blk.abs_diff(j_blk) <= 1
                    );
                    let Some(blk) = mat.block_mut(i_blk, j_blk) else {
                        continue;
                    };
                    *blk = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
                    if i_blk == j_blk {
                        (0..N).for_each(|i_dim| blk[i_dim * (N + 1)] += 20.0);
                    }
                    add_in_place(b, &mult_vec(blk, x));
                }
            }
            mat.decompose().unwrap();
            mat.solve(&mut vec);
            for (a, b) in vec.iter().flatten().zip(x_trg.iter().flatten()) {
                assert!((a - b).abs() < 1.0e-12);
            }
        }
    }

    /// chain of unit springs `\sum 0.5*|x1-x0|^2 - \sum f*x` fixed at the first vertex
    #[test]
    fn hanging_chain() {
        let num_vtx = 10;
        let force = [0.0, -1.0];
        let mut ls = LinearSystem::<f64, 2, 4>::new(num_vtx);
        ls.blk2isfix[0] = [1; 2];
        ls.begin_merge();
        let (p, m) = ([1., 0., 0., 1.], [-1., 0., 0., -1.]);
        for i_vtx in 0..num_vtx - 1 {
            ls.mat.merge(&[[p, m], [m, p]], &[i_vtx, i_vtx + 1]);
        }
        ls.r_vec.fill(force);
        ls.solve().unwrap();
        // the tension of an edge is the sum of the forces below it
        let mut y = 0.0;
        for (i_vtx, x) in ls.x_vec.iter().enumerate() {
            if i_vtx > 0 {
                y -= (num_vtx - i_vtx) as f64;
            }
            assert!(x[0].abs() < 1.0e-10 && (x[1] - y).abs() < 1.0e-10);
        }
    }
}
