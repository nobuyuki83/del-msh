//! direct solver for block banded linear systems without pivoting
//!
//! This is the shared implementation of `tridiagonal` (`BAND == 3`) and `pentadiagonal` (`BAND == 5`).
//! The LU factorization has no fill-in outside the band, hence the cost is linear to the number of the blocks.

/// block banded matrix
/// * `N` - dimension of a block
/// * `NN` - size of a block (i.e., `N * N`). The block is stored in the column-major order
/// * `BAND` - number of the blocks in a row (odd number)
#[derive(Clone, Debug, Default)]
pub struct BlockBandedMatrix<T, const N: usize, const NN: usize, const BAND: usize> {
    /// `row2val[i_blk][j_blk + BAND / 2 - i_blk]` is the block at (`i_blk`, `j_blk`).
    /// The blocks outside the matrix (at the first and the last rows) are never referenced.
    pub row2val: Vec<[[T; NN]; BAND]>,
}

impl<T, const N: usize, const NN: usize, const BAND: usize> BlockBandedMatrix<T, N, NN, BAND>
where
    T: num_traits::Float,
{
    /// half band width, which is also the index of the diagonal block inside the row
    const HALF: usize = BAND / 2;

    pub fn new(num_blk: usize) -> Self {
        assert_eq!(NN, N * N);
        assert_eq!(BAND % 2, 1);
        Self {
            row2val: vec![[[T::zero(); NN]; BAND]; num_blk],
        }
    }

    pub fn num_blk(&self) -> usize {
        self.row2val.len()
    }

    /// set zero to all the values
    pub fn set_zero(&mut self) {
        self.row2val.fill([[T::zero(); NN]; BAND]);
    }

    /// index of the block inside the row. `None` if the block is outside the band or the matrix
    fn band(&self, i_blk: usize, j_blk: usize) -> Option<usize> {
        let num_blk = self.num_blk();
        if i_blk >= num_blk || j_blk >= num_blk || i_blk.abs_diff(j_blk) > Self::HALF {
            return None;
        }
        Some(j_blk + Self::HALF - i_blk)
    }

    /// block at (`i_blk`, `j_blk`). `None` if it is outside the band or the matrix
    pub fn block(&self, i_blk: usize, j_blk: usize) -> Option<&[T; NN]> {
        self.band(i_blk, j_blk).map(|k| &self.row2val[i_blk][k])
    }

    /// mutable block at (`i_blk`, `j_blk`). `None` if it is outside the band or the matrix
    pub fn block_mut(&mut self, i_blk: usize, j_blk: usize) -> Option<&mut [T; NN]> {
        self.band(i_blk, j_blk).map(|k| &mut self.row2val[i_blk][k])
    }

    /// add a block to (`i_blk`, `j_blk`)
    pub fn merge_block(&mut self, i_blk: usize, j_blk: usize, val: &[T; NN]) {
        let blk = self
            .block_mut(i_blk, j_blk)
            .expect("the block is outside the band");
        del_geo_core::matn_col_major::add_in_place(blk, val);
    }

    /// merge an element matrix
    /// * `emat` - `emat[i_node][j_node]` is a column-major block
    /// * `node2vtx` - e.g., `[i, i + 1, i + 2]` for a three-node element (`BAND == 5`)
    pub fn merge<const NNODE: usize>(
        &mut self,
        emat: &[[[T; NN]; NNODE]; NNODE],
        node2vtx: &[usize; NNODE],
    ) {
        for (&i_vtx, erow) in node2vtx.iter().zip(emat) {
            for (&j_vtx, val) in node2vtx.iter().zip(erow) {
                self.merge_block(i_vtx, j_vtx, val);
            }
        }
    }

    /// merge an element matrix whose blocks are smaller than `N`x`N`
    /// into the top-left corners of the blocks
    /// * `emat` - `emat[i_node][j_node][i_dim][j_dim]`
    pub fn merge_top_left<
        const NROW: usize,
        const NCOL: usize,
        const NDIMROW: usize,
        const NDIMCOL: usize,
    >(
        &mut self,
        emat: &[[[[T; NDIMCOL]; NDIMROW]; NCOL]; NROW],
        node2row: &[usize; NROW],
        node2col: &[usize; NCOL],
    ) {
        assert!(NDIMROW <= N && NDIMCOL <= N);
        for (&i_blk, erow) in node2row.iter().zip(emat) {
            for (&j_blk, val) in node2col.iter().zip(erow) {
                let blk = self
                    .block_mut(i_blk, j_blk)
                    .expect("the block is outside the band");
                for i_dim in 0..NDIMROW {
                    for j_dim in 0..NDIMCOL {
                        let v = &mut blk[i_dim + N * j_dim];
                        *v = *v + val[i_dim][j_dim];
                    }
                }
            }
        }
    }

    /// add a value to the diagonal component
    pub fn add_value_to_diagonal(&mut self, i_blk: usize, i_dim: usize, val: T) {
        assert!(i_dim < N);
        let v = &mut self.row2val[i_blk][Self::HALF][i_dim + N * i_dim];
        *v = *v + val;
    }

    /// set zero to the row and the column of a fixed DoF, and set `val_dia` to its diagonal
    pub fn set_fixed_dof(&mut self, i_blk: usize, i_dim: usize, val_dia: T) {
        assert!(i_blk < self.num_blk() && i_dim < N);
        for j_blk in i_blk.saturating_sub(Self::HALF)..(i_blk + Self::HALF + 1).min(self.num_blk())
        {
            let ij = &mut self.row2val[i_blk][j_blk + Self::HALF - i_blk];
            for j_dim in 0..N {
                ij[i_dim + N * j_dim] = T::zero();
            }
            let ji = &mut self.row2val[j_blk][i_blk + Self::HALF - j_blk];
            for j_dim in 0..N {
                ji[j_dim + N * i_dim] = T::zero();
            }
        }
        self.row2val[i_blk][Self::HALF][i_dim + N * i_dim] = val_dia;
    }

    /// set fixed boundary condition where `blk2isfix` is not zero
    pub fn set_fixed(&mut self, val_dia: T, blk2isfix: &[[i32; N]]) {
        assert_eq!(blk2isfix.len(), self.num_blk());
        for (i_blk, isfix) in blk2isfix.iter().enumerate() {
            for (i_dim, &flag) in isfix.iter().enumerate() {
                if flag != 0 {
                    self.set_fixed_dof(i_blk, i_dim, val_dia);
                }
            }
        }
    }

    /// in-place LU factorization. After this call, `self` stores `L`, `D^-1` and `D^-1 * U`.
    /// There is no pivoting, which is fine for symmetric positive definite matrices.
    pub fn decompose(&mut self) -> Result<(), String> {
        use del_geo_core::matn_col_major::{mult_mat_col_major, sub_in_place, try_inverse};
        let num_blk = self.num_blk();
        for i_blk in 0..num_blk {
            // [L] * [D^-1*U]
            for k_blk in i_blk.saturating_sub(Self::HALF)..i_blk {
                let ik = self.row2val[i_blk][k_blk + Self::HALF - i_blk];
                for j_blk in k_blk + 1..(k_blk + Self::HALF + 1).min(num_blk) {
                    let kj = &self.row2val[k_blk][j_blk + Self::HALF - k_blk];
                    let ikkj = mult_mat_col_major::<T, N, NN>(&ik, kj);
                    sub_in_place(&mut self.row2val[i_blk][j_blk + Self::HALF - i_blk], &ikkj);
                }
            }
            // inverse diagonal
            let row = &mut self.row2val[i_blk];
            row[Self::HALF] = try_inverse::<T, N, NN>(&row[Self::HALF])
                .ok_or_else(|| format!("singular diagonal block at {i_blk}"))?;
            // [U] = [1/D][U]
            for k in Self::HALF + 1..BAND {
                row[k] = mult_mat_col_major::<T, N, NN>(&row[Self::HALF], &row[k]);
            }
        }
        Ok(())
    }

    /// solve the linear system in-place. `decompose` needs to be called beforehand
    /// * `vec` - input: right-hand-side vector, output: solution
    pub fn solve(&self, vec: &mut [[T; N]]) {
        use del_geo_core::matn_col_major::mult_vec;
        use del_geo_core::vecn::VecN;
        let num_blk = self.num_blk();
        assert_eq!(vec.len(), num_blk);
        // forward
        for i_blk in 0..num_blk {
            let row = &self.row2val[i_blk];
            let mut t = vec[i_blk];
            for j_blk in i_blk.saturating_sub(Self::HALF)..i_blk {
                t.sub_in_place(&mult_vec(&row[j_blk + Self::HALF - i_blk], &vec[j_blk]));
            }
            vec[i_blk] = mult_vec(&row[Self::HALF], &t);
        }
        // backward
        for i_blk in (0..num_blk).rev() {
            let row = &self.row2val[i_blk];
            let mut t = vec[i_blk];
            for j_blk in i_blk + 1..(i_blk + Self::HALF + 1).min(num_blk) {
                t.sub_in_place(&mult_vec(&row[j_blk + Self::HALF - i_blk], &vec[j_blk]));
            }
            vec[i_blk] = t;
        }
    }
}

/// linear system with a block banded matrix
///
/// 1. set `blk2isfix`
/// 2. call `begin_merge`
/// 3. merge the element matrices to `mat` and the element vectors to `r_vec`
/// 4. call `solve`. The solution is in `x_vec`
#[derive(Clone, Debug, Default)]
pub struct LinearSystem<T, const N: usize, const NN: usize, const BAND: usize> {
    pub mat: BlockBandedMatrix<T, N, NN, BAND>,
    /// right-hand-side vector
    pub r_vec: Vec<[T; N]>,
    /// solution
    pub x_vec: Vec<[T; N]>,
    /// the DoF is fixed (i.e., solution is zero) if the flag is not zero
    pub blk2isfix: Vec<[i32; N]>,
}

impl<T, const N: usize, const NN: usize, const BAND: usize> LinearSystem<T, N, NN, BAND>
where
    T: num_traits::Float,
{
    pub fn new(num_blk: usize) -> Self {
        Self {
            mat: BlockBandedMatrix::new(num_blk),
            r_vec: vec![[T::zero(); N]; num_blk],
            x_vec: vec![[T::zero(); N]; num_blk],
            blk2isfix: vec![[0; N]; num_blk],
        }
    }

    /// set zero to the matrix and the right-hand-side vector
    pub fn begin_merge(&mut self) {
        self.mat.set_zero();
        self.r_vec.fill([T::zero(); N]);
    }

    /// solve `[mat]{x_vec} = {r_vec}` under the fixed boundary condition.
    /// `mat` is overwritten by its LU factorization, so call `begin_merge` before the next solve
    pub fn solve(&mut self) -> Result<(), String> {
        use crate::sparse_solver::sparse_square::set_fix_dof_to_rhs_vector;
        self.mat.set_fixed(T::one(), &self.blk2isfix);
        set_fix_dof_to_rhs_vector(&mut self.r_vec, &self.blk2isfix);
        self.mat.decompose()?;
        self.x_vec.clone_from(&self.r_vec);
        self.mat.solve(&mut self.x_vec);
        Ok(())
    }
}
