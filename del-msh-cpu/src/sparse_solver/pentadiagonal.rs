//! direct solver for block penta-diagonal linear systems
//!
//! The matrix arises from the energy on a polyline whose elements consist of three consecutive
//! vertices (e.g., bending & twisting of the Discrete Elastic Rods).

use crate::sparse_solver::block_banded;

/// * `N` - dimension of a block
/// * `NN` - size of a block (i.e., `N * N`)
pub type BlockPentaDiagonalMatrix<T, const N: usize, const NN: usize> =
    block_banded::BlockBandedMatrix<T, N, NN, 5>;

/// * `N` - dimension of a block
/// * `NN` - size of a block (i.e., `N * N`)
pub type LinearSystem<T, const N: usize, const NN: usize> = block_banded::LinearSystem<T, N, NN, 5>;

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::{BlockPentaDiagonalMatrix, LinearSystem};
    use rand::{RngExt, SeedableRng};

    /// `{r_vec} - [mat]{x_vec}`
    fn residual<const N: usize, const NN: usize>(
        mat: &BlockPentaDiagonalMatrix<f64, N, NN>,
        r_vec: &[[f64; N]],
        x_vec: &[[f64; N]],
    ) -> Vec<[f64; N]> {
        use del_geo_core::vecn::VecN;
        let mut res = r_vec.to_vec();
        for i_blk in 0..mat.num_blk() {
            for j_blk in 0..mat.num_blk() {
                if let Some(a) = mat.block(i_blk, j_blk) {
                    let ax = del_geo_core::matn_col_major::mult_vec(a, &x_vec[j_blk]);
                    res[i_blk].sub_in_place(&ax);
                }
            }
        }
        res
    }

    fn assert_zero<const N: usize>(v: &[[f64; N]]) {
        assert!(v.iter().flatten().all(|v| v.abs() < 1.0e-9), "{v:?}");
    }

    /// non-symmetric diagonally-dominant matrices, including ones smaller than the band width
    #[test]
    fn random_matrix() {
        const N: usize = 4;
        const NN: usize = N * N;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
        for num_blk in 1..10 {
            let mut ls = LinearSystem::<f64, N, NN>::new(num_blk);
            ls.blk2isfix[0] = [1, 0, 1, 0];
            ls.blk2isfix[num_blk - 1][3] = 1;
            for _iter in 0..2 {
                ls.begin_merge();
                for i_blk in 0..num_blk {
                    for j_blk in 0..num_blk {
                        if let Some(blk) = ls.mat.block_mut(i_blk, j_blk) {
                            *blk = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
                        }
                    }
                    for i_dim in 0..N {
                        ls.mat.add_value_to_diagonal(i_blk, i_dim, 30.0);
                    }
                    ls.r_vec[i_blk] = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
                }
                let mat0 = ls.mat.clone();
                ls.solve().unwrap();
                let mut res = residual(&mat0, &ls.r_vec, &ls.x_vec);
                for i_blk in 0..num_blk {
                    for i_dim in 0..N {
                        if ls.blk2isfix[i_blk][i_dim] != 0 {
                            assert_eq!(ls.x_vec[i_blk][i_dim], 0.0);
                            res[i_blk][i_dim] = 0.0; // reaction force
                        }
                    }
                }
                assert_zero(&res);
            }
        }
    }

    /// minimize `\sum 0.5*|x0-2*x1+x2|^2 - \sum f*x` of a polyline clamped at the first two vertices
    #[test]
    fn cantilever_polyline() {
        const COEFF: [f64; 3] = [1.0, -2.0, 1.0];
        let num_vtx = 20;
        let force = [0.0, -1.0e-3, 2.0e-3];
        let mut vtx2xyz: Vec<[f64; 3]> = (0..num_vtx).map(|i| [i as f64, 0.0, 0.0]).collect();
        // negative gradient of the energy
        let descent = |vtx2xyz: &[[f64; 3]]| {
            let mut r = vec![force; num_vtx];
            for i_vtx in 0..num_vtx - 2 {
                for i_dim in 0..3 {
                    let d: f64 = (0..3).map(|k| COEFF[k] * vtx2xyz[i_vtx + k][i_dim]).sum();
                    for k in 0..3 {
                        r[i_vtx + k][i_dim] -= COEFF[k] * d;
                    }
                }
            }
            r
        };
        let mut ls = LinearSystem::<f64, 3, 9>::new(num_vtx);
        ls.blk2isfix[0] = [1; 3];
        ls.blk2isfix[1] = [1; 3];
        ls.begin_merge();
        let emat: [[[f64; 9]; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                del_geo_core::mat3_col_major::from_diagonal(&[COEFF[i] * COEFF[j]; 3])
            })
        });
        for i_vtx in 0..num_vtx - 2 {
            ls.mat.merge(&emat, &[i_vtx, i_vtx + 1, i_vtx + 2]);
        }
        ls.r_vec = descent(&vtx2xyz);
        ls.solve().unwrap();
        for (xyz, d) in vtx2xyz.iter_mut().zip(&ls.x_vec) {
            del_geo_core::vecn::add_in_place(xyz, d);
        }
        // the energy is quadratic, so one Newton step reaches the minimum
        assert_zero(&descent(&vtx2xyz)[2..]);
        assert!(vtx2xyz[num_vtx - 1][1] < -0.1);
    }

    #[test]
    fn merge_top_left() {
        let mut mat = BlockPentaDiagonalMatrix::<f64, 3, 9>::new(5);
        // 1x2 blocks
        mat.merge_top_left(&[[[[1.0, 2.0]], [[3.0, 4.0]]]], &[1], &[2, 3]);
        assert_eq!(
            mat.block(1, 2).unwrap(),
            &[1., 0., 0., 2., 0., 0., 0., 0., 0.]
        );
        assert_eq!(
            mat.block(1, 3).unwrap(),
            &[3., 0., 0., 4., 0., 0., 0., 0., 0.]
        );
        assert!(mat.block(1, 4).is_none());
        assert!(mat.block(4, 5).is_none());
    }

    #[test]
    fn singular() {
        let mut ls = LinearSystem::<f64, 3, 9>::new(4);
        assert!(ls.solve().is_err());
    }
}
