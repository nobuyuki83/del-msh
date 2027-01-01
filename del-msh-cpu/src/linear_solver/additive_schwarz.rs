//! non-overlapping additive Schwarz preconditioner
//!
//! The vertices are partitioned into small clusters, and the inverse of the matrix restricted to
//! each cluster is applied independently, i.e., `M^{-1} = \sum_s R_s^T (R_s A R_s^T)^{-1} R_s`.
//! This is the block Jacobi preconditioner whose blocks are the clusters.
//!
//! The matrix of a cluster is a principal submatrix of `A`. Thus, if `A` is symmetric positive
//! definite, the preconditioner is also symmetric positive definite for any clusters,
//! even when the vertices in a cluster are not connected.
//!
//! The preconditioner of the clusters hardly reduces the error that is smooth over many clusters.
//! Add [`CoarseCorrection`] to reduce such error (i.e., two-level additive Schwarz preconditioner).

/// entry of `cblock2tblock` where the sparse matrix does not have the block
pub const TBLOCK_EMPTY: u32 = u32::MAX;

/// Map the blocks of the dense matrices of the clusters to the blocks of the sparse matrix.
///
/// The matrix of a cluster is the principal submatrix for the vertices in the cluster
/// (e.g., for the additive Schwarz preconditioner). Only the sparsity pattern is necessary,
/// so the map can be reused as long as the connectivity does not change.
/// * `row2idx_offset`, `idx2col` - sparsity pattern of the off-diagonal blocks.
///   This must not include the diagonal blocks nor duplicated blocks.
/// * `vtx2cluster`, `cluster2jdx_offset`, `jdx2vtx` - clusters of the vertices
///   (see `vtx2cluster::from_vtx2morton`)
/// * `max_num_vtx_per_cluster` - number of rows of the blocks in the matrix of a cluster
///
/// Returns `cblock2tblock`, whose length is `num_cluster * max_num_vtx_per_cluster^2`.
/// With `n = max_num_vtx_per_cluster`, the block at the row `i_node` and the column `j_node`
/// of the cluster `i_cluster` is `(i_cluster * n + i_node) * n + j_node`, where the vertex
/// of `i_node` is `jdx2vtx[cluster2jdx_offset[i_cluster] + i_node]`.
///
/// Each entry is one of the following, where `num_idx = idx2col.len()`
/// - `0..num_idx`: off-diagonal block `idx2val[tblock]`
/// - `num_idx..num_idx+num_vtx`: diagonal block `row2val[tblock - num_idx]`
/// - `TBLOCK_EMPTY`: the block is zero, or is in the padding of a cluster with fewer vertices.
///   The diagonal blocks of the padding need to be identity to make the cluster matrix regular.
pub fn cblock2tblock<Index>(
    row2idx_offset: &[Index],
    idx2col: &[Index],
    vtx2cluster: &[u32],
    cluster2jdx_offset: &[u32],
    jdx2vtx: &[u32],
    max_num_vtx_per_cluster: usize,
) -> Vec<u32>
where
    Index: num_traits::AsPrimitive<usize> + Sync,
{
    use rayon::prelude::*;
    let num_vtx = vtx2cluster.len();
    let num_idx = idx2col.len();
    let num_cluster = cluster2jdx_offset.len() - 1;
    let n = max_num_vtx_per_cluster;
    assert!(n > 0);
    assert_eq!(row2idx_offset.len(), num_vtx + 1);
    assert_eq!(jdx2vtx.len(), num_vtx);
    assert!(num_idx + num_vtx <= TBLOCK_EMPTY as usize);
    // index of a vertex inside its cluster
    let mut vtx2node = vec![0usize; num_vtx];
    for jdx0_jdx1 in cluster2jdx_offset.windows(2) {
        let vtxs = &jdx2vtx[jdx0_jdx1[0] as usize..jdx0_jdx1[1] as usize];
        assert!(vtxs.len() <= n);
        for (i_node, &i_vtx) in vtxs.iter().enumerate() {
            vtx2node[i_vtx as usize] = i_node;
        }
    }
    let mut cblock2tblock = vec![TBLOCK_EMPTY; num_cluster * n * n];
    cblock2tblock
        .par_chunks_mut(n * n)
        .enumerate()
        .for_each(|(i_cluster, cblock2tblock)| {
            let jdx0 = cluster2jdx_offset[i_cluster] as usize;
            let jdx1 = cluster2jdx_offset[i_cluster + 1] as usize;
            for (i_node, &i_vtx) in jdx2vtx[jdx0..jdx1].iter().enumerate() {
                let i_vtx = i_vtx as usize;
                let node2tblock = &mut cblock2tblock[i_node * n..(i_node + 1) * n];
                node2tblock[i_node] = (num_idx + i_vtx) as u32;
                #[allow(clippy::needless_range_loop)]
                for idx in row2idx_offset[i_vtx].as_()..row2idx_offset[i_vtx + 1].as_() {
                    let j_vtx: usize = idx2col[idx].as_();
                    if vtx2cluster[j_vtx] as usize != i_cluster {
                        continue;
                    }
                    let tblock = &mut node2tblock[vtx2node[j_vtx]];
                    assert_eq!(*tblock, TBLOCK_EMPTY, "diagonal or duplicated block");
                    *tblock = idx as u32;
                }
            }
        });
    cblock2tblock
}

/// * `T` - scalar
/// * `NDIMVAL` - number of the degrees of freedom of a vertex
pub struct Preconditioner<T, const NDIMVAL: usize> {
    max_num_vtx_per_cluster: usize,
    cluster2jdx_offset: Vec<u32>,
    jdx2vtx: Vec<u32>,
    cblock2tblock: Vec<u32>,
    /// Dense inverse matrices of the clusters. Every cluster has
    /// `(max_num_vtx_per_cluster * NDIMVAL)^2` values. The padding is an identity matrix.
    cluster2inv: Vec<T>,
}

impl<T, const NDIMVAL: usize> Preconditioner<T, NDIMVAL>
where
    T: num_traits::Float + Send + Sync,
{
    /// Prepare the map from the sparse matrix to the clusters.
    /// This can be reused while the sparsity pattern does not change.
    /// Call [`Self::set_value`] before [`Self::apply`].
    ///
    /// See [`cblock2tblock`] for the arguments.
    pub fn new<Index>(
        row2idx_offset: &[Index],
        idx2col: &[Index],
        vtx2cluster: &[u32],
        cluster2jdx_offset: &[u32],
        jdx2vtx: &[u32],
        max_num_vtx_per_cluster: usize,
    ) -> Self
    where
        Index: num_traits::AsPrimitive<usize> + Sync,
    {
        let cblock2tblock = cblock2tblock(
            row2idx_offset,
            idx2col,
            vtx2cluster,
            cluster2jdx_offset,
            jdx2vtx,
            max_num_vtx_per_cluster,
        );
        Self {
            max_num_vtx_per_cluster,
            cluster2jdx_offset: cluster2jdx_offset.to_vec(),
            jdx2vtx: jdx2vtx.to_vec(),
            cluster2inv: vec![T::zero(); cblock2tblock.len() * NDIMVAL * NDIMVAL],
            cblock2tblock,
        }
    }

    /// Gather the values of the sparse matrix for each cluster, and compute the inverse matrices.
    /// * `row2val` - diagonal blocks (column-major)
    /// * `idx2val` - off-diagonal blocks (column-major)
    ///
    /// Returns an error if the matrix of a cluster is not positive definite.
    /// The matrix needs to be symmetric, but this is not checked.
    pub fn set_value<const BLKSIZE: usize>(
        &mut self,
        row2val: &[[T; BLKSIZE]],
        idx2val: &[[T; BLKSIZE]],
    ) -> anyhow::Result<()> {
        use rayon::prelude::*;
        assert_eq!(NDIMVAL * NDIMVAL, BLKSIZE);
        assert_eq!(row2val.len(), self.jdx2vtx.len());
        let n = self.max_num_vtx_per_cluster;
        let num_dof = n * NDIMVAL;
        let num_idx = idx2val.len();
        self.cluster2inv
            .par_chunks_mut(num_dof * num_dof)
            .zip(self.cblock2tblock.par_chunks(n * n))
            .enumerate()
            .try_for_each(|(i_cluster, (a, cblock2tblock))| {
                a.fill(T::zero());
                for (cblock, &tblock) in cblock2tblock.iter().enumerate() {
                    let (i_node, j_node) = (cblock / n, cblock % n);
                    if tblock == TBLOCK_EMPTY {
                        if i_node == j_node {
                            // padding
                            for i_dof in i_node * NDIMVAL..(i_node + 1) * NDIMVAL {
                                a[i_dof * num_dof + i_dof] = T::one();
                            }
                        }
                        continue;
                    }
                    let tblock = tblock as usize;
                    let val = if tblock < num_idx {
                        &idx2val[tblock]
                    } else {
                        &row2val[tblock - num_idx]
                    };
                    for i_dim in 0..NDIMVAL {
                        for j_dim in 0..NDIMVAL {
                            a[(i_node * NDIMVAL + i_dim) * num_dof + j_node * NDIMVAL + j_dim] =
                                val[i_dim + NDIMVAL * j_dim];
                        }
                    }
                }
                anyhow::ensure!(
                    invert_spd_in_place(a, num_dof),
                    "the matrix of the cluster {i_cluster} is not positive definite"
                );
                Ok(())
            })
    }

    /// Multiply the preconditioner: `{vtx2out} = M^{-1} {vtx2res}`
    pub fn apply(&self, vtx2out: &mut [[T; NDIMVAL]], vtx2res: &[[T; NDIMVAL]]) {
        use rayon::prelude::*;
        assert_eq!(vtx2res.len(), self.jdx2vtx.len());
        assert_eq!(vtx2out.len(), self.jdx2vtx.len());
        let num_dof = self.max_num_vtx_per_cluster * NDIMVAL;
        // the values are computed in the order of `jdx2vtx` to write them in parallel
        let jdx2out: Vec<[T; NDIMVAL]> = self
            .cluster2jdx_offset
            .par_windows(2)
            .zip(self.cluster2inv.par_chunks(num_dof * num_dof))
            .flat_map_iter(|(jdx0_jdx1, inv)| {
                let vtxs = &self.jdx2vtx[jdx0_jdx1[0] as usize..jdx0_jdx1[1] as usize];
                (0..vtxs.len()).map(move |i_node| {
                    std::array::from_fn(|i_dim| {
                        let row = &inv[(i_node * NDIMVAL + i_dim) * num_dof..][..num_dof];
                        vtxs.iter()
                            .flat_map(|&j_vtx| vtx2res[j_vtx as usize])
                            .zip(row)
                            .fold(T::zero(), |sum, (r, &a)| sum + a * r)
                    })
                })
            })
            .collect();
        for (&i_vtx, out) in self.jdx2vtx.iter().zip(jdx2out) {
            vtx2out[i_vtx as usize] = out;
        }
    }
}

/// Invert a dense symmetric positive definite matrix in place by the Gauss-Jordan elimination.
/// The pivoting is not necessary because the matrix is positive definite.
///
/// Returns `false` if the matrix is not positive definite.
fn invert_spd_in_place<T>(a: &mut [T], n: usize) -> bool
where
    T: num_traits::Float,
{
    assert_eq!(a.len(), n * n);
    let mut row_k = vec![T::zero(); n];
    for k in 0..n {
        let pivot = a[k * n + k];
        // `is_normal` is false for zero, NaN and infinity
        if !(pivot.is_normal() && pivot > T::zero()) {
            return false;
        }
        let inv_pivot = T::one() / pivot;
        a[k * n + k] = T::one();
        for v in &mut a[k * n..(k + 1) * n] {
            *v = *v * inv_pivot;
        }
        row_k.copy_from_slice(&a[k * n..(k + 1) * n]);
        for (i, row_i) in a.chunks_exact_mut(n).enumerate() {
            if i == k {
                continue;
            }
            let c = row_i[k];
            row_i[k] = T::zero();
            for (v, &w) in row_i.iter_mut().zip(&row_k) {
                *v = *v - c * w;
            }
        }
    }
    // remove the asymmetry of the round-off error, because CG needs a symmetric preconditioner
    let half = T::one() / (T::one() + T::one());
    for i in 0..n {
        for j in 0..i {
            let v = (a[i * n + j] + a[j * n + i]) * half;
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
    true
}

/// Coarse correction of the two-level additive Schwarz preconditioner: `P (P^T A P)^{-1} P^T`
///
/// The columns of `P` are the modes restricted to each cluster. The modes are the deformations
/// with small energy, which depend on the problem, for example,
/// - constant for the Laplacian
/// - rigid body motion ([`vtx2modes_rigid`]) or affine deformation ([`vtx2modes_affine`])
///   for the elastic solid
///
/// The clusters can be different from the ones of [`Preconditioner`].
/// The coarse matrix is factorized as a dense matrix, so the clusters need to be large enough
/// to make the number of the coarse degrees of freedom small (e.g., less than a few thousands).
pub struct CoarseCorrection<T, const NDIMVAL: usize> {
    cluster2jdx_offset: Vec<u32>,
    jdx2vtx: Vec<u32>,
    vtx2cluster: Vec<u32>,
    /// range of the coarse degrees of freedom of each cluster
    cluster2cdof_offset: Vec<usize>,
    /// Orthonormal basis of each vertex, i.e., the rows of `P`.
    /// The number of the values is that of the coarse degrees of freedom of its cluster.
    vtx2basis: Vec<Vec<[T; NDIMVAL]>>,
    /// Cholesky factor of the coarse matrix in the lower triangle (row-major)
    chol: Vec<T>,
}

impl<T, const NDIMVAL: usize> CoarseCorrection<T, NDIMVAL>
where
    T: num_traits::Float + Send + Sync,
{
    /// * `vtx2cluster`, `cluster2jdx_offset`, `jdx2vtx` - clusters of the vertices
    ///   (see `vtx2cluster::from_vtx2morton`)
    /// * `vtx2modes` - `vtx2modes[i_vtx][i_mode]` is the value of the mode at the vertex.
    ///   This needs to be zero for the fixed degrees of freedom (see [`set_fixed_to_modes`]).
    ///
    /// The modes are orthonormalized in each cluster, and the linearly dependent ones are removed
    /// (e.g., the rotation for a cluster with one vertex).
    ///
    /// Call [`Self::set_value`] before [`Self::add_apply`].
    pub fn new<const NUM_MODE: usize>(
        vtx2cluster: &[u32],
        cluster2jdx_offset: &[u32],
        jdx2vtx: &[u32],
        vtx2modes: &[[[T; NDIMVAL]; NUM_MODE]],
    ) -> Self {
        let num_vtx = vtx2cluster.len();
        assert_eq!(jdx2vtx.len(), num_vtx);
        assert_eq!(vtx2modes.len(), num_vtx);
        let mut cluster2cdof_offset = vec![0];
        let mut vtx2basis = vec![Vec::new(); num_vtx];
        for jdx0_jdx1 in cluster2jdx_offset.windows(2) {
            let vtxs = &jdx2vtx[jdx0_jdx1[0] as usize..jdx0_jdx1[1] as usize];
            let modes = (0..NUM_MODE)
                .map(|i_mode| {
                    vtxs.iter()
                        .map(|&i_vtx| vtx2modes[i_vtx as usize][i_mode])
                        .collect()
                })
                .collect();
            let basis = orthonormalize(modes);
            for (i_node, &i_vtx) in vtxs.iter().enumerate() {
                vtx2basis[i_vtx as usize] = basis.iter().map(|b| b[i_node]).collect();
            }
            cluster2cdof_offset.push(cluster2cdof_offset.last().unwrap() + basis.len());
        }
        Self {
            cluster2jdx_offset: cluster2jdx_offset.to_vec(),
            jdx2vtx: jdx2vtx.to_vec(),
            vtx2cluster: vtx2cluster.to_vec(),
            cluster2cdof_offset,
            vtx2basis,
            chol: vec![],
        }
    }

    /// number of the coarse degrees of freedom
    pub fn num_cdof(&self) -> usize {
        *self.cluster2cdof_offset.last().unwrap()
    }

    /// Compute the coarse matrix `P^T A P` and factorize it.
    /// * `row2idx_offset`, `idx2col` - sparsity pattern of the off-diagonal blocks
    /// * `row2val` - diagonal blocks (column-major)
    /// * `idx2val` - off-diagonal blocks (column-major)
    ///
    /// Returns an error if the coarse matrix is not positive definite.
    pub fn set_value<Index, const BLKSIZE: usize>(
        &mut self,
        row2idx_offset: &[Index],
        idx2col: &[Index],
        row2val: &[[T; BLKSIZE]],
        idx2val: &[[T; BLKSIZE]],
    ) -> anyhow::Result<()>
    where
        Index: num_traits::AsPrimitive<usize> + Sync,
    {
        use rayon::prelude::*;
        assert_eq!(NDIMVAL * NDIMVAL, BLKSIZE);
        assert_eq!(row2val.len(), self.vtx2cluster.len());
        assert_eq!(row2idx_offset.len(), self.vtx2cluster.len() + 1);
        let num_cdof = self.num_cdof();
        let mut a = vec![T::zero(); num_cdof * num_cdof];
        // split the coarse matrix into the rows of each cluster
        let mut cluster2rows = vec![];
        let mut rest = a.as_mut_slice();
        for cdof0_cdof1 in self.cluster2cdof_offset.windows(2) {
            let (rows, rest1) = rest.split_at_mut((cdof0_cdof1[1] - cdof0_cdof1[0]) * num_cdof);
            cluster2rows.push(rows);
            rest = rest1;
        }
        cluster2rows
            .into_par_iter()
            .zip(self.cluster2jdx_offset.par_windows(2))
            .for_each(|(rows, jdx0_jdx1)| {
                for &i_vtx in &self.jdx2vtx[jdx0_jdx1[0] as usize..jdx0_jdx1[1] as usize] {
                    let i_vtx = i_vtx as usize;
                    let mut add = |j_vtx: usize, val: &[T; BLKSIZE]| {
                        let cdof0 = self.cluster2cdof_offset[self.vtx2cluster[j_vtx] as usize];
                        for (j, q) in self.vtx2basis[j_vtx].iter().enumerate() {
                            let aq: [T; NDIMVAL] = std::array::from_fn(|i_dim| {
                                (0..NDIMVAL).fold(T::zero(), |sum, j_dim| {
                                    sum + val[i_dim + NDIMVAL * j_dim] * q[j_dim]
                                })
                            });
                            for (i, p) in self.vtx2basis[i_vtx].iter().enumerate() {
                                let v = &mut rows[i * num_cdof + cdof0 + j];
                                *v = *v + dot(p, &aq);
                            }
                        }
                    };
                    add(i_vtx, &row2val[i_vtx]);
                    let (idx0, idx1) =
                        (row2idx_offset[i_vtx].as_(), row2idx_offset[i_vtx + 1].as_());
                    for (col, val) in idx2col[idx0..idx1].iter().zip(&idx2val[idx0..idx1]) {
                        add(col.as_(), val);
                    }
                }
            });
        self.chol.clear(); // do not leave the old factor if the factorization fails
        anyhow::ensure!(
            cholesky_in_place(&mut a, num_cdof),
            "the coarse matrix is not positive definite"
        );
        self.chol = a;
        Ok(())
    }

    /// Add the coarse correction: `{vtx2out} += P (P^T A P)^{-1} P^T {vtx2res}`
    ///
    /// Call this after [`Preconditioner::apply`] with the same residual.
    pub fn add_apply(&self, vtx2out: &mut [[T; NDIMVAL]], vtx2res: &[[T; NDIMVAL]]) {
        let num_cdof = self.num_cdof();
        assert_eq!(vtx2res.len(), self.vtx2cluster.len());
        assert_eq!(vtx2out.len(), self.vtx2cluster.len());
        assert_eq!(self.chol.len(), num_cdof * num_cdof, "call `set_value`");
        let cdofs = |i_vtx: usize| self.cluster2cdof_offset[self.vtx2cluster[i_vtx] as usize]..;
        let mut x = vec![T::zero(); num_cdof];
        for (i_vtx, (basis, res)) in self.vtx2basis.iter().zip(vtx2res).enumerate() {
            for (x, p) in x[cdofs(i_vtx)].iter_mut().zip(basis) {
                *x = *x + dot(p, res);
            }
        }
        for i in 0..num_cdof {
            let row = &self.chol[i * num_cdof..][..=i];
            x[i] = (x[i] - dot(&row[..i], &x[..i])) / row[i];
        }
        for i in (0..num_cdof).rev() {
            let row = &self.chol[i * num_cdof..][..=i];
            let xi = x[i] / row[i];
            x[i] = xi;
            for (x, &l) in x[..i].iter_mut().zip(row) {
                *x = *x - l * xi;
            }
        }
        for (i_vtx, (basis, out)) in self.vtx2basis.iter().zip(vtx2out).enumerate() {
            for (&x, p) in x[cdofs(i_vtx)].iter().zip(basis) {
                for (o, &p) in out.iter_mut().zip(p) {
                    *o = *o + x * p;
                }
            }
        }
    }
}

/// Modes of the rigid body motion for [`CoarseCorrection`] (three translations and three rotations)
/// * `vtx2xyz` - current vertex positions (i.e., deformed shape for the large deformation)
pub fn vtx2modes_rigid<T>(vtx2xyz: &[[T; 3]]) -> Vec<[[T; 3]; 6]>
where
    T: num_traits::Float,
{
    let (o, i) = (T::zero(), T::one());
    vtx2xyz
        .iter()
        .map(|&[x, y, z]| {
            [
                [i, o, o],
                [o, i, o],
                [o, o, i],
                [o, -z, y],
                [z, o, -x],
                [-y, x, o],
            ]
        })
        .collect()
}

/// Modes of the affine deformation for [`CoarseCorrection`].
/// Each component of the value is a linear function of the position.
/// * `vtx2xyz` - vertex positions
pub fn vtx2modes_affine<T>(vtx2xyz: &[[T; 3]]) -> Vec<[[T; 3]; 12]>
where
    T: num_traits::Float,
{
    vtx2xyz
        .iter()
        .map(|&[x, y, z]| {
            let funcs = [T::one(), x, y, z];
            std::array::from_fn(|i_mode| {
                let mut mode = [T::zero(); 3];
                mode[i_mode % 3] = funcs[i_mode / 3];
                mode
            })
        })
        .collect()
}

/// Set zero to the modes at the fixed degrees of freedom
/// * `vtx2isfix` - the degree of freedom is fixed if this is not zero
pub fn set_fixed_to_modes<T, const NDIMVAL: usize, const NUM_MODE: usize>(
    vtx2modes: &mut [[[T; NDIMVAL]; NUM_MODE]],
    vtx2isfix: &[[i32; NDIMVAL]],
) where
    T: num_traits::Float,
{
    assert_eq!(vtx2modes.len(), vtx2isfix.len());
    for (modes, isfix) in vtx2modes.iter_mut().zip(vtx2isfix) {
        for mode in modes {
            for (v, &isfix) in mode.iter_mut().zip(isfix) {
                if isfix != 0 {
                    *v = T::zero();
                }
            }
        }
    }
}

fn dot<T>(a: &[T], b: &[T]) -> T
where
    T: num_traits::Float,
{
    a.iter().zip(b).fold(T::zero(), |sum, (&a, &b)| sum + a * b)
}

/// Gram-Schmidt orthonormalization. The linearly dependent vectors are removed.
fn orthonormalize<T, const NDIMVAL: usize>(
    vectors: Vec<Vec<[T; NDIMVAL]>>,
) -> Vec<Vec<[T; NDIMVAL]>>
where
    T: num_traits::Float,
{
    let tol = T::epsilon() * T::from(100).unwrap();
    let mut basis: Vec<Vec<[T; NDIMVAL]>> = vec![];
    for mut v in vectors {
        let norm_ini = dot(v.as_flattened(), v.as_flattened()).sqrt();
        // repeat twice to reduce the round-off error
        for _ in 0..2 {
            for b in &basis {
                let c = dot(v.as_flattened(), b.as_flattened());
                for (v, &b) in v.as_flattened_mut().iter_mut().zip(b.as_flattened()) {
                    *v = *v - c * b;
                }
            }
        }
        let norm = dot(v.as_flattened(), v.as_flattened()).sqrt();
        if norm <= norm_ini * tol {
            continue; // this includes the zero vector
        }
        for v in v.as_flattened_mut() {
            *v = *v / norm;
        }
        basis.push(v);
    }
    basis
}

/// Cholesky decomposition of a dense matrix (row-major). Only the lower triangle is used.
///
/// Returns `false` if the matrix is not positive definite.
fn cholesky_in_place<T>(a: &mut [T], n: usize) -> bool
where
    T: num_traits::Float + Send + Sync,
{
    use rayon::prelude::*;
    assert_eq!(a.len(), n * n);
    for j in 0..n {
        let (upper, lower) = a.split_at_mut((j + 1) * n);
        let row_j = &mut upper[j * n..][..=j];
        let pivot = row_j[j] - dot(&row_j[..j], &row_j[..j]);
        if !(pivot.is_normal() && pivot > T::zero()) {
            return false;
        }
        let pivot = pivot.sqrt();
        row_j[j] = pivot;
        let row_j = &row_j[..j];
        lower
            .par_chunks_exact_mut(n)
            .with_min_len(64)
            .for_each(|row_i| row_i[j] = (row_i[j] - dot(&row_i[..j], row_j)) / pivot);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_solver::sparse_square::MatrixOwned;
    use crate::vtx2xn;

    struct Problem {
        mat: MatrixOwned<[f64; 9], usize>,
        vtx2rhs: Vec<[f64; 3]>,
        vtx2morton: Vec<u32>,
        vtx2xyz: Vec<[f64; 3]>,
        vtx2isfix: Vec<[i32; 3]>,
    }

    /// linear elastic solid whose left side is fixed, pulled by the gravity
    fn cantilever(num_div: usize) -> Problem {
        let (tet2vtx, vtx2xyz) =
            crate::isosurface_stuffing::bcc_lattice::<f64>(num_div, 1. / num_div as f64, &[0.; 3]);
        let num_vtx = vtx2xyz.len();
        let (row2idx, idx2col) = crate::vtx2vtx::from_uniform_mesh(&tet2vtx, num_vtx, false);
        let mut mat = MatrixOwned::<[f64; 9], usize>::from_vtx2vtx(&row2idx, &idx2col);
        let mut vtx2rhs = vec![[0.; 3]; num_vtx];
        let mut col2idx = vec![];
        let (young, poisson) = (1.0e3, 0.3);
        let lambda = young * poisson / ((1. + poisson) * (1. - 2. * poisson));
        let myu = young / (2. * (1. + poisson));
        for node2vtx in &tet2vtx {
            let p_ini = node2vtx.map(|i_vtx| vtx2xyz[i_vtx]);
            let (_, dw, ddw) = del_geo_core::tet::wdwddw_solidlinear(
                &p_ini,
                &[[0.; 3]; 4],
                lambda,
                myu,
                1.,
                &[0., 0., -10.],
            )
            .unwrap();
            mat.merge(&ddw, node2vtx, &mut col2idx);
            for (&i_vtx, dw) in node2vtx.iter().zip(&dw) {
                for i_dim in 0..3 {
                    vtx2rhs[i_vtx][i_dim] -= dw[i_dim];
                }
            }
        }
        let x_min = vtx2xyz.iter().fold(f64::MAX, |m, p| m.min(p[0]));
        let vtx2isfix: Vec<[i32; 3]> = vtx2xyz
            .iter()
            .map(|p| [(p[0] < x_min + 1.0e-5) as i32; 3])
            .collect();
        assert!(vtx2isfix.iter().any(|f| f[0] == 1));
        mat.set_fixed(1., &vtx2isfix);
        crate::linear_solver::sparse_square::set_fix_dof_to_rhs_vector(&mut vtx2rhs, &vtx2isfix);
        //
        let vtx2xyz_f32: Vec<_> = vtx2xyz.iter().map(|p| p.map(|v| v as f32)).collect();
        let aabb = crate::vtx2xyz::aabb3(&vtx2xyz_f32, 0f32);
        let transform_co2unit =
            del_geo_core::mat4_col_major::from_aabb3_fit_into_unit_preserve_asp(&aabb);
        let mut vtx2morton = vec![0u32; num_vtx];
        crate::mortons::vtx2morton_from_vtx2co(&vtx2xyz_f32, &transform_co2unit, &mut vtx2morton);
        Problem {
            mat,
            vtx2rhs,
            vtx2morton,
            vtx2xyz,
            vtx2isfix,
        }
    }

    fn preconditioner(
        mat: &MatrixOwned<[f64; 9], usize>,
        vtx2morton: &[u32],
        max_num_vtx_per_cluster: usize,
    ) -> Preconditioner<f64, 3> {
        let (vtx2cluster, cluster2jdx_offset, jdx2vtx) =
            crate::vtx2cluster::from_vtx2morton(vtx2morton, max_num_vtx_per_cluster);
        let mut precond = Preconditioner::new(
            &mat.row2idx,
            &mat.idx2col,
            &vtx2cluster,
            &cluster2jdx_offset,
            &jdx2vtx,
            max_num_vtx_per_cluster,
        );
        precond.set_value(&mat.row2val, &mat.idx2val).unwrap();
        precond
    }

    fn solve(
        mat: &MatrixOwned<[f64; 9], usize>,
        vtx2rhs: &[[f64; 3]],
        precond: impl Fn(&[[f64; 3]]) -> Vec<[f64; 3]>,
    ) -> usize {
        let mult_vec = |x: &[[f64; 3]]| {
            let mut y = vec![[0.; 3]; x.len()];
            mat.mult_vec(&mut y, 0., 1., x);
            y
        };
        let tol = 1.0e-8;
        let (x, hist) = crate::linear_solver::cg::conjugate_gradient_matrix_free(
            vtx2rhs.to_vec(),
            mult_vec,
            precond,
            tol,
            2000,
        );
        // the residual is computed again from the solution
        let mut r = vtx2rhs.to_vec();
        mat.mult_vec(&mut r, 1., -1., &x);
        let ratio = (vtx2xn::dot(&r, &r) / vtx2xn::dot(vtx2rhs, vtx2rhs)).sqrt();
        assert!(ratio < tol * 2., "{ratio}");
        hist.len()
    }

    /// compare with the direct solution for the matrix without the blocks between the clusters
    #[test]
    fn test_apply() {
        let Problem {
            mat, vtx2morton, ..
        } = cantilever(3);
        let num_vtx = mat.num_blk;
        let vtx2res: Vec<[f64; 3]> = (0..num_vtx * 3)
            .map(|i| (i as f64 * 1.7).sin())
            .collect::<Vec<_>>()
            .as_chunks::<3>()
            .0
            .to_vec();
        for n in [1, 7, 16, num_vtx, num_vtx + 3] {
            let (vtx2cluster, ..) = crate::vtx2cluster::from_vtx2morton(&vtx2morton, n);
            let mut dense = crate::linear_solver::dense::DenseMatrix {
                n: num_vtx * 3,
                ij2val: vec![0.; num_vtx * num_vtx * 9],
            };
            let mut set_block = |i_vtx: usize, j_vtx: usize, val: &[f64; 9]| {
                for (k, v) in val.iter().enumerate() {
                    dense.ij2val[(i_vtx * 3 + k % 3) * num_vtx * 3 + j_vtx * 3 + k / 3] = *v;
                }
            };
            for i_vtx in 0..num_vtx {
                set_block(i_vtx, i_vtx, &mat.row2val[i_vtx]);
                for idx in mat.row2idx[i_vtx]..mat.row2idx[i_vtx + 1] {
                    let j_vtx = mat.idx2col[idx];
                    if vtx2cluster[i_vtx] == vtx2cluster[j_vtx] {
                        set_block(i_vtx, j_vtx, &mat.idx2val[idx]);
                    }
                }
            }
            let expected = dense.solve(vtx2res.as_flattened());
            let mut vtx2out = vec![[0.; 3]; num_vtx];
            preconditioner(&mat, &vtx2morton, n).apply(&mut vtx2out, &vtx2res);
            let scale = expected.iter().fold(0f64, |m, v| m.max(v.abs()));
            for (a, b) in vtx2out.as_flattened().iter().zip(&expected) {
                assert!((a - b).abs() < 1.0e-9 * scale, "{n} {a} {b}");
            }
        }
    }

    /// the number of iterations decreases as the clusters become larger
    #[test]
    fn test_pcg() {
        let Problem {
            mat,
            vtx2rhs,
            vtx2morton,
            ..
        } = cantilever(8);
        let num_vtx = mat.num_blk;
        let num_iter_cg = solve(&mat, &vtx2rhs, |r| r.to_vec());
        println!("#vtx {num_vtx}, CG: {num_iter_cg} iterations");
        let mut num_iter_prev = num_iter_cg;
        for n in [1, 4, 8, 16, 32] {
            let precond = preconditioner(&mat, &vtx2morton, n);
            let num_iter = solve(&mat, &vtx2rhs, |r| {
                let mut z = vec![[0.; 3]; r.len()];
                precond.apply(&mut z, r);
                z
            });
            println!("additive Schwarz, {n} vertices per cluster: {num_iter} iterations");
            assert!(num_iter < num_iter_prev);
            num_iter_prev = num_iter;
        }
    }

    fn coarse_correction<const NUM_MODE: usize>(
        prb: &Problem,
        mut vtx2modes: Vec<[[f64; 3]; NUM_MODE]>,
        max_num_vtx_per_cluster: usize,
    ) -> CoarseCorrection<f64, 3> {
        set_fixed_to_modes(&mut vtx2modes, &prb.vtx2isfix);
        let (vtx2cluster, cluster2jdx_offset, jdx2vtx) =
            crate::vtx2cluster::from_vtx2morton(&prb.vtx2morton, max_num_vtx_per_cluster);
        let mut coarse =
            CoarseCorrection::new(&vtx2cluster, &cluster2jdx_offset, &jdx2vtx, &vtx2modes);
        let mat = &prb.mat;
        coarse
            .set_value(&mat.row2idx, &mat.idx2col, &mat.row2val, &mat.idx2val)
            .unwrap();
        coarse
    }

    /// The coarse correction is exact if the solution is a combination of the modes in each cluster
    #[test]
    fn test_coarse_correction_is_exact_for_modes() {
        fn check<const NUM_MODE: usize>(prb: &Problem, vtx2modes: Vec<[[f64; 3]; NUM_MODE]>) {
            // the modes are linearly dependent in the clusters with a few vertices
            for n in [1, 2, 3, 16, 50] {
                let (vtx2cluster, ..) = crate::vtx2cluster::from_vtx2morton(&prb.vtx2morton, n);
                let coarse = coarse_correction(prb, vtx2modes.clone(), n);
                let num_cluster = prb.mat.num_blk.div_ceil(n);
                assert!(coarse.num_cdof() <= num_cluster * NUM_MODE.min(n * 3));
                let mut vtx2val = vec![[0.; 3]; prb.mat.num_blk];
                for (i_vtx, val) in vtx2val.iter_mut().enumerate() {
                    for (i_mode, mode) in vtx2modes[i_vtx].iter().enumerate() {
                        let coeff =
                            ((vtx2cluster[i_vtx] as usize * NUM_MODE + i_mode) as f64).sin();
                        for i_dim in 0..3 {
                            if prb.vtx2isfix[i_vtx][i_dim] == 0 {
                                val[i_dim] += coeff * mode[i_dim];
                            }
                        }
                    }
                }
                let mut vtx2res = vec![[0.; 3]; prb.mat.num_blk];
                prb.mat.mult_vec(&mut vtx2res, 0., 1., &vtx2val);
                let mut vtx2out = vec![[1.; 3]; prb.mat.num_blk];
                coarse.add_apply(&mut vtx2out, &vtx2res);
                for (a, b) in vtx2out.as_flattened().iter().zip(vtx2val.as_flattened()) {
                    assert!((a - 1. - b).abs() < 1.0e-8, "{n} {a} {b}");
                }
            }
        }
        let prb = cantilever(3);
        check(&prb, vtx2modes_rigid(&prb.vtx2xyz));
        check(&prb, vtx2modes_affine(&prb.vtx2xyz));
    }

    #[test]
    fn test_pcg_two_level() {
        let prb = cantilever(8);
        let precond = preconditioner(&prb.mat, &prb.vtx2morton, 32);
        let num_iter = |coarse: Option<CoarseCorrection<f64, 3>>| {
            solve(&prb.mat, &prb.vtx2rhs, |r| {
                let mut z = vec![[0.; 3]; r.len()];
                precond.apply(&mut z, r);
                if let Some(coarse) = &coarse {
                    coarse.add_apply(&mut z, r);
                }
                z
            })
        };
        let one_level = num_iter(None);
        let rigid = num_iter(Some(coarse_correction(
            &prb,
            vtx2modes_rigid(&prb.vtx2xyz),
            32,
        )));
        // the clusters are twice as large to have the same number of the coarse degrees of freedom
        let affine = num_iter(Some(coarse_correction(
            &prb,
            vtx2modes_affine(&prb.vtx2xyz),
            64,
        )));
        println!("one-level: {one_level}, rigid: {rigid}, affine: {affine} iterations");
        assert!(rigid * 2 < one_level);
        assert!(affine * 2 < one_level);
    }

    /// scalar problem with the constant mode
    #[test]
    fn test_coarse_correction_laplacian() {
        let (tri2vtx, vtx2xyz) =
            crate::trimesh3_primitive::torus_zup::<usize, f32>(1.0, 0.3, 32, 16);
        let num_vtx = vtx2xyz.len();
        let (row2idx, idx2col) = crate::vtx2vtx::from_uniform_mesh(&tri2vtx, num_vtx, false);
        let mut mat = crate::linear_solver::sparse_square::graph_laplacian(&row2idx, &idx2col);
        mat.row2val.iter_mut().for_each(|v| v[0] += 0.01); // positive definite
        let vtx2cluster: Vec<u32> = (0..num_vtx as u32).map(|i_vtx| i_vtx / 16).collect();
        let num_cluster = num_vtx.div_ceil(16);
        let cluster2jdx_offset: Vec<u32> = (0..=num_cluster)
            .map(|i_cluster| (i_cluster * 16).min(num_vtx) as u32)
            .collect();
        let jdx2vtx: Vec<u32> = (0..num_vtx as u32).collect();
        let mut coarse = CoarseCorrection::<f64, 1>::new(
            &vtx2cluster,
            &cluster2jdx_offset,
            &jdx2vtx,
            &vec![[[1.]]; num_vtx],
        );
        assert_eq!(coarse.num_cdof(), num_cluster);
        coarse
            .set_value(&mat.row2idx, &mat.idx2col, &mat.row2val, &mat.idx2val)
            .unwrap();
        // A * {1} = 0.01 * {1}
        let mut vtx2out = vec![[0.]; num_vtx];
        coarse.add_apply(&mut vtx2out, &vec![[0.01]; num_vtx]);
        assert!(vtx2out.iter().all(|v| (v[0] - 1.).abs() < 1.0e-9));
        // indefinite matrix
        mat.row2val.iter_mut().for_each(|v| v[0] -= 0.02);
        assert!(coarse
            .set_value(&mat.row2idx, &mat.idx2col, &mat.row2val, &mat.idx2val)
            .is_err());
    }

    #[test]
    fn test_not_positive_definite() {
        // [[1, 2], [2, 1]] is indefinite, while its diagonal blocks are positive
        let error = |n: usize| {
            let (vtx2cluster, cluster2jdx_offset, jdx2vtx) =
                crate::vtx2cluster::from_vtx2morton(&[0, 1], n);
            Preconditioner::<f32, 1>::new(
                &[0usize, 1, 2],
                &[1usize, 0],
                &vtx2cluster,
                &cluster2jdx_offset,
                &jdx2vtx,
                n,
            )
            .set_value(&[[1.], [1.]], &[[2.], [2.]])
            .is_err()
        };
        assert!(!error(1));
        assert!(error(2));
    }

    #[test]
    fn test_cblock2tblock_small() {
        // path graph 0-1-2-3-4 with the clusters {2, 0}, {1, 3}, {4}
        let row2idx_offset = [0usize, 1, 3, 5, 7, 8];
        let idx2col = [1usize, 0, 2, 1, 3, 2, 4, 3];
        let cblock2tblock0 = |vtx2cluster: &[u32], jdx2vtx: &[u32]| {
            cblock2tblock(
                &row2idx_offset,
                &idx2col,
                vtx2cluster,
                &[0, 2, 4, 5],
                jdx2vtx,
                2,
            )
        };
        const E: u32 = TBLOCK_EMPTY;
        assert_eq!(
            cblock2tblock0(&[0, 1, 0, 1, 2], &[2, 0, 1, 3, 4]),
            [10, E, E, 8, 9, E, E, 11, 12, E, E, E]
        );
        // clusters {1, 0}, {2, 3}, {4}
        assert_eq!(
            cblock2tblock0(&[0, 0, 1, 1, 2], &[1, 0, 2, 3, 4]),
            [9, 1, 0, 8, 10, 4, 5, 11, 12, E, E, E]
        );
    }

    #[test]
    fn test_cblock2tblock() {
        let (tet2vtx, vtx2xyz) =
            crate::isosurface_stuffing::bcc_lattice::<f32>(8, 1. / 8., &[0.; 3]);
        let num_vtx = vtx2xyz.len();
        let (row2idx, idx2col) = crate::vtx2vtx::from_uniform_mesh(&tet2vtx, num_vtx, false);
        let num_idx = idx2col.len();
        let mut vtx2morton = vec![0u32; num_vtx];
        let aabb = crate::vtx2xyz::aabb3(&vtx2xyz, 0f32);
        let transform_co2unit =
            del_geo_core::mat4_col_major::from_aabb3_fit_into_unit_preserve_asp(&aabb);
        crate::mortons::vtx2morton_from_vtx2co(&vtx2xyz, &transform_co2unit, &mut vtx2morton);
        for n in [1, 7, 16, 32] {
            let (vtx2cluster, cluster2jdx_offset, jdx2vtx) =
                crate::vtx2cluster::from_vtx2morton(&vtx2morton, n);
            let num_cluster = cluster2jdx_offset.len() - 1;
            let cblock2tblock = cblock2tblock(
                &row2idx,
                &idx2col,
                &vtx2cluster,
                &cluster2jdx_offset,
                &jdx2vtx,
                n,
            );
            assert_eq!(cblock2tblock.len(), num_cluster * n * n);
            // compare with the search of every pair of the vertices in the cluster
            for (cblock, &tblock) in cblock2tblock.iter().enumerate() {
                let (i_cluster, i_node, j_node) = (cblock / (n * n), cblock / n % n, cblock % n);
                let jdx0 = cluster2jdx_offset[i_cluster] as usize;
                let vtxs = &jdx2vtx[jdx0..cluster2jdx_offset[i_cluster + 1] as usize];
                let expected = match (vtxs.get(i_node), vtxs.get(j_node)) {
                    (Some(&i_vtx), Some(&j_vtx)) if i_vtx == j_vtx => {
                        Some(num_idx + i_vtx as usize)
                    }
                    (Some(&i_vtx), Some(&j_vtx)) => (row2idx[i_vtx as usize]
                        ..row2idx[i_vtx as usize + 1])
                        .find(|&idx| idx2col[idx] == j_vtx as usize),
                    _ => None, // padding
                };
                assert_eq!(tblock, expected.map_or(TBLOCK_EMPTY, |t| t as u32));
            }
            // every block inside a cluster is mapped exactly once
            let num_inside = (0..num_vtx)
                .flat_map(|i_vtx| (row2idx[i_vtx]..row2idx[i_vtx + 1]).map(move |idx| (i_vtx, idx)))
                .filter(|&(i_vtx, idx)| vtx2cluster[i_vtx] == vtx2cluster[idx2col[idx]])
                .count();
            let num_mapped = cblock2tblock.iter().filter(|&&t| t != TBLOCK_EMPTY).count();
            assert_eq!(num_mapped, num_inside + num_vtx);
            println!(
            "n {n}: #cluster {num_cluster}, off-diagonal blocks in clusters {num_inside}/{num_idx}"
        );
        }
    }
}
