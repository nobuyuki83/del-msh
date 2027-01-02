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
//! Use [`MultilevelPreconditioner`] to reduce such error, where the clusters are the nodes of the coarse level.

use crate::linear_solver::sparse_square::MatrixOwned;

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

/// Coarse space of the additive Schwarz preconditioner, where a cluster is a node of the coarse level.
///
/// The columns of the prolongation `P` are the modes restricted to each cluster. The modes are
/// the deformations with small energy, which depend on the problem, for example,
/// - constant for the Laplacian
/// - rigid body motion ([`vtx2modes_rigid`]) or affine deformation ([`vtx2modes_affine`])
///   for the elastic solid
///
/// The coarse matrix `P^T A P` is a sparse matrix with the blocks of `NUM_MODE * NUM_MODE`.
/// It has the same form as the fine matrix, so the coarse space of the coarse matrix can be
/// constructed in the same way (see [`MultilevelPreconditioner`]).
pub struct CoarseSpace<T, const NDIMVAL: usize, const NUM_MODE: usize> {
    vtx2cluster: Vec<u32>,
    cluster2jdx_offset: Vec<u32>,
    jdx2vtx: Vec<u32>,
    /// Orthonormal basis of the modes in each cluster, i.e., the rows of `P`.
    /// The basis is zero for `i_mode >= cluster2num_mode[i_cluster]`.
    vtx2basis: Vec<[[T; NDIMVAL]; NUM_MODE]>,
    /// number of the linearly independent modes of each cluster
    cluster2num_mode: Vec<usize>,
    /// sparsity pattern of the off-diagonal blocks of the coarse matrix
    cluster2kdx_offset: Vec<usize>,
    kdx2cluster: Vec<usize>,
}

impl<T, const NDIMVAL: usize, const NUM_MODE: usize> CoarseSpace<T, NDIMVAL, NUM_MODE>
where
    T: num_traits::Float + Send + Sync,
{
    /// * `row2idx_offset`, `idx2col` - sparsity pattern of the off-diagonal blocks of the fine matrix
    /// * `vtx2cluster`, `cluster2jdx_offset`, `jdx2vtx` - clusters of the vertices
    ///   (see `vtx2cluster::from_vtx2morton`)
    /// * `vtx2modes` - `vtx2modes[i_vtx][i_mode]` is the value of the mode at the vertex.
    ///   This needs to be zero for the fixed degrees of freedom (see [`set_fixed_to_modes`]).
    ///
    /// The modes are orthonormalized in each cluster, and the linearly dependent ones are replaced
    /// with zero (e.g., the rotation for a cluster with one vertex).
    pub fn new<Index>(
        row2idx_offset: &[Index],
        idx2col: &[Index],
        vtx2cluster: &[u32],
        cluster2jdx_offset: &[u32],
        jdx2vtx: &[u32],
        vtx2modes: &[[[T; NDIMVAL]; NUM_MODE]],
    ) -> Self
    where
        Index: num_traits::AsPrimitive<usize> + Sync,
    {
        use rayon::prelude::*;
        let num_vtx = vtx2cluster.len();
        assert_eq!(row2idx_offset.len(), num_vtx + 1);
        assert_eq!(jdx2vtx.len(), num_vtx);
        assert_eq!(vtx2modes.len(), num_vtx);
        let (cluster2basis, cluster2adj): (Vec<_>, Vec<_>) = cluster2jdx_offset
            .par_windows(2)
            .enumerate()
            .map(|(i_cluster, jdx0_jdx1)| {
                let vtxs = &jdx2vtx[jdx0_jdx1[0] as usize..jdx0_jdx1[1] as usize];
                let modes = (0..NUM_MODE)
                    .map(|i_mode| {
                        vtxs.iter()
                            .map(|&i_vtx| vtx2modes[i_vtx as usize][i_mode])
                            .collect()
                    })
                    .collect();
                let mut adj: Vec<usize> = vtxs
                    .iter()
                    .flat_map(|&i_vtx| {
                        let i_vtx = i_vtx as usize;
                        &idx2col[row2idx_offset[i_vtx].as_()..row2idx_offset[i_vtx + 1].as_()]
                    })
                    .map(|j_vtx| vtx2cluster[j_vtx.as_()] as usize)
                    .filter(|&j_cluster| j_cluster != i_cluster)
                    .collect();
                adj.sort_unstable();
                adj.dedup();
                (orthonormalize(modes), adj)
            })
            .unzip();
        let mut vtx2basis = vec![[[T::zero(); NDIMVAL]; NUM_MODE]; num_vtx];
        for (jdx0_jdx1, basis) in cluster2jdx_offset.windows(2).zip(&cluster2basis) {
            let vtxs = &jdx2vtx[jdx0_jdx1[0] as usize..jdx0_jdx1[1] as usize];
            for (i_mode, node2val) in basis.iter().enumerate() {
                for (&i_vtx, &val) in vtxs.iter().zip(node2val) {
                    vtx2basis[i_vtx as usize][i_mode] = val;
                }
            }
        }
        let mut cluster2kdx_offset = vec![0];
        for adj in &cluster2adj {
            cluster2kdx_offset.push(cluster2kdx_offset.last().unwrap() + adj.len());
        }
        Self {
            vtx2cluster: vtx2cluster.to_vec(),
            cluster2jdx_offset: cluster2jdx_offset.to_vec(),
            jdx2vtx: jdx2vtx.to_vec(),
            vtx2basis,
            cluster2num_mode: cluster2basis.iter().map(|basis| basis.len()).collect(),
            cluster2kdx_offset,
            kdx2cluster: cluster2adj.concat(),
        }
    }

    /// number of the nodes of the coarse level
    pub fn num_cluster(&self) -> usize {
        self.cluster2num_mode.len()
    }

    /// Sparse coarse matrix `P^T A P`, whose row and column blocks are the clusters.
    /// * `row2idx_offset`, `idx2col` - sparsity pattern of the off-diagonal blocks, same as [`Self::new`]
    /// * `row2val` - diagonal blocks (column-major)
    /// * `idx2val` - off-diagonal blocks (column-major)
    /// * `CBLKSIZE` - `NUM_MODE * NUM_MODE`
    ///
    /// The diagonal is one for the linearly dependent modes. Thus, the coarse matrix is
    /// symmetric positive definite if `A` is.
    pub fn coarse_matrix<Index, const BLKSIZE: usize, const CBLKSIZE: usize>(
        &self,
        row2idx_offset: &[Index],
        idx2col: &[Index],
        row2val: &[[T; BLKSIZE]],
        idx2val: &[[T; BLKSIZE]],
    ) -> MatrixOwned<[T; CBLKSIZE], usize>
    where
        Index: num_traits::AsPrimitive<usize> + Sync,
    {
        use rayon::prelude::*;
        assert_eq!(NDIMVAL * NDIMVAL, BLKSIZE);
        assert_eq!(NUM_MODE * NUM_MODE, CBLKSIZE);
        assert_eq!(row2val.len(), self.vtx2cluster.len());
        assert_eq!(row2idx_offset.len(), self.vtx2cluster.len() + 1);
        assert_eq!(idx2val.len(), idx2col.len());
        // cval += p_i^T * val * p_j
        let add = |cval: &mut [T; CBLKSIZE], i_vtx: usize, j_vtx: usize, val: &[T; BLKSIZE]| {
            for (j_mode, q) in self.vtx2basis[j_vtx].iter().enumerate() {
                let aq: [T; NDIMVAL] = std::array::from_fn(|i_dim| {
                    (0..NDIMVAL).fold(T::zero(), |sum, j_dim| {
                        sum + val[i_dim + NDIMVAL * j_dim] * q[j_dim]
                    })
                });
                for (i_mode, p) in self.vtx2basis[i_vtx].iter().enumerate() {
                    let v = &mut cval[i_mode + NUM_MODE * j_mode];
                    *v = *v + dot(p, &aq);
                }
            }
        };
        let (cluster2val, cluster2vals): (Vec<_>, Vec<_>) = (0..self.num_cluster())
            .into_par_iter()
            .map(|i_cluster| {
                let adj = &self.kdx2cluster
                    [self.cluster2kdx_offset[i_cluster]..self.cluster2kdx_offset[i_cluster + 1]];
                let mut dia = [T::zero(); CBLKSIZE];
                let mut off = vec![[T::zero(); CBLKSIZE]; adj.len()];
                for &i_vtx in self.vtxs(i_cluster) {
                    let i_vtx = i_vtx as usize;
                    add(&mut dia, i_vtx, i_vtx, &row2val[i_vtx]);
                    let (idx0, idx1) =
                        (row2idx_offset[i_vtx].as_(), row2idx_offset[i_vtx + 1].as_());
                    for (j_vtx, val) in idx2col[idx0..idx1].iter().zip(&idx2val[idx0..idx1]) {
                        let j_vtx: usize = j_vtx.as_();
                        let j_cluster = self.vtx2cluster[j_vtx] as usize;
                        let cval = if j_cluster == i_cluster {
                            &mut dia
                        } else {
                            let k = adj.binary_search(&j_cluster);
                            &mut off[k.expect("the sparsity pattern is different from `new`")]
                        };
                        add(cval, i_vtx, j_vtx, val);
                    }
                }
                for i_mode in self.cluster2num_mode[i_cluster]..NUM_MODE {
                    dia[i_mode + NUM_MODE * i_mode] = T::one();
                }
                (dia, off)
            })
            .unzip();
        MatrixOwned {
            num_blk: self.num_cluster(),
            row2idx: self.cluster2kdx_offset.clone(),
            idx2col: self.kdx2cluster.clone(),
            idx2val: cluster2vals.concat(),
            row2val: cluster2val,
        }
    }

    /// Modes at the nodes of the coarse level: `P^T {vtx2modes}`
    ///
    /// The prolongation of the returned modes is `vtx2modes`, if it is the one given to [`Self::new`].
    pub fn coarse_modes(
        &self,
        vtx2modes: &[[[T; NDIMVAL]; NUM_MODE]],
    ) -> Vec<[[T; NUM_MODE]; NUM_MODE]> {
        let mut cluster2modes = vec![[[T::zero(); NUM_MODE]; NUM_MODE]; self.num_cluster()];
        for i_mode in 0..NUM_MODE {
            let vtx2val: Vec<_> = vtx2modes.iter().map(|modes| modes[i_mode]).collect();
            for (modes, val) in cluster2modes.iter_mut().zip(self.restrict(&vtx2val)) {
                modes[i_mode] = val;
            }
        }
        cluster2modes
    }

    /// Restriction to the coarse level: `P^T {vtx2val}`
    pub fn restrict(&self, vtx2val: &[[T; NDIMVAL]]) -> Vec<[T; NUM_MODE]> {
        use rayon::prelude::*;
        assert_eq!(vtx2val.len(), self.vtx2cluster.len());
        (0..self.num_cluster())
            .into_par_iter()
            .map(|i_cluster| {
                let mut sum = [T::zero(); NUM_MODE];
                for &i_vtx in self.vtxs(i_cluster) {
                    let i_vtx = i_vtx as usize;
                    for (s, p) in sum.iter_mut().zip(&self.vtx2basis[i_vtx]) {
                        *s = *s + dot(p, &vtx2val[i_vtx]);
                    }
                }
                sum
            })
            .collect()
    }

    /// Add the prolongation from the coarse level: `{vtx2out} += P {cluster2val}`
    pub fn add_prolongate(&self, vtx2out: &mut [[T; NDIMVAL]], cluster2val: &[[T; NUM_MODE]]) {
        use rayon::prelude::*;
        assert_eq!(vtx2out.len(), self.vtx2cluster.len());
        assert_eq!(cluster2val.len(), self.num_cluster());
        vtx2out
            .par_iter_mut()
            .zip(&self.vtx2basis)
            .zip(&self.vtx2cluster)
            .for_each(|((out, basis), &i_cluster)| {
                for (&x, p) in cluster2val[i_cluster as usize].iter().zip(basis) {
                    for (o, &p) in out.iter_mut().zip(p) {
                        *o = *o + x * p;
                    }
                }
            });
    }

    fn vtxs(&self, i_cluster: usize) -> &[u32] {
        &self.jdx2vtx[self.cluster2jdx_offset[i_cluster] as usize
            ..self.cluster2jdx_offset[i_cluster + 1] as usize]
    }
}

/// Multilevel additive Schwarz preconditioner
///
/// The clusters of a level are the nodes of the next level, whose matrix is the sparse matrix
/// of [`CoarseSpace::coarse_matrix`]. The results of [`Preconditioner`] of all the levels are added.
/// The coarsest level has only one cluster, i.e., it is solved exactly.
///
/// CG needs more iterations than with two levels, where the whole coarse matrix is inverted,
/// but the dense matrices are only as large as a cluster, so the setup scales to large meshes.
///
/// * `NDIMVAL` - number of the degrees of freedom of a vertex
/// * `NUM_MODE` - number of the modes, i.e., the degrees of freedom of a node in the coarse levels
/// * `CBLKSIZE` - `NUM_MODE * NUM_MODE`
pub struct MultilevelPreconditioner<
    T,
    const NDIMVAL: usize,
    const NUM_MODE: usize,
    const CBLKSIZE: usize,
> {
    /// level 0
    fine: Preconditioner<T, NDIMVAL>,
    /// from level 0 to level 1
    fine_space: CoarseSpace<T, NDIMVAL, NUM_MODE>,
    /// `coarses[i]` is level `i + 1`
    coarses: Vec<Preconditioner<T, NUM_MODE>>,
    /// `coarse_spaces[i]` is from level `i + 1` to level `i + 2`
    coarse_spaces: Vec<CoarseSpace<T, NUM_MODE, NUM_MODE>>,
}

impl<T, const NDIMVAL: usize, const NUM_MODE: usize, const CBLKSIZE: usize>
    MultilevelPreconditioner<T, NDIMVAL, NUM_MODE, CBLKSIZE>
where
    T: num_traits::Float + Send + Sync,
{
    /// * `row2idx_offset`, `idx2col` - sparsity pattern of the off-diagonal blocks
    /// * `vtx2morton` - Morton code of each vertex (see `mortons::vtx2morton_from_vtx2co`)
    /// * `vtx2modes` - see [`CoarseSpace::new`]
    /// * `max_num_vtx_per_cluster` - size of the clusters of the vertices
    /// * `max_num_node_per_cluster` - size of the clusters in the coarse levels (at least two).
    ///   The levels are added until the number of the nodes is not larger than this.
    ///   There are two levels if this is `usize::MAX`, but then the dense matrix of the coarse level is large.
    ///
    /// Call [`Self::set_value`] before [`Self::apply`].
    pub fn new<Index>(
        row2idx_offset: &[Index],
        idx2col: &[Index],
        vtx2morton: &[u32],
        vtx2modes: &[[[T; NDIMVAL]; NUM_MODE]],
        max_num_vtx_per_cluster: usize,
        max_num_node_per_cluster: usize,
    ) -> Self
    where
        Index: num_traits::AsPrimitive<usize> + Sync,
    {
        assert!(max_num_node_per_cluster >= 2);
        let (fine, fine_space) = new_level(
            row2idx_offset,
            idx2col,
            vtx2morton,
            vtx2modes,
            max_num_vtx_per_cluster,
        );
        let mut node2modes = fine_space.coarse_modes(vtx2modes);
        let mut row2idx = fine_space.cluster2kdx_offset.clone();
        let mut idx2col = fine_space.kdx2cluster.clone();
        let (mut coarses, mut coarse_spaces) = (vec![], vec![]);
        loop {
            let num_node = node2modes.len();
            // the clusters are already sorted by the Morton code
            let node2order: Vec<u32> = (0..num_node as u32).collect();
            let (coarse, space) = new_level(
                &row2idx,
                &idx2col,
                &node2order,
                &node2modes,
                max_num_node_per_cluster,
            );
            coarses.push(coarse);
            if space.num_cluster() <= 1 {
                break; // the coarsest level
            }
            node2modes = space.coarse_modes(&node2modes);
            row2idx = space.cluster2kdx_offset.clone();
            idx2col = space.kdx2cluster.clone();
            coarse_spaces.push(space);
        }
        Self {
            fine,
            fine_space,
            coarses,
            coarse_spaces,
        }
    }

    /// number of the levels including the finest one
    pub fn num_level(&self) -> usize {
        self.coarses.len() + 1
    }

    /// Compute the matrices of all the levels, and the inverse matrices of their clusters.
    /// The sparsity pattern needs to be the same as [`Self::new`].
    /// * `row2idx_offset`, `idx2col` - sparsity pattern of the off-diagonal blocks
    /// * `row2val` - diagonal blocks (column-major)
    /// * `idx2val` - off-diagonal blocks (column-major)
    ///
    /// Returns an error if the matrix of a cluster is not positive definite.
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
        use anyhow::Context;
        self.fine.set_value(row2val, idx2val).context("level 0")?;
        let mut mat: MatrixOwned<[T; CBLKSIZE], usize> =
            self.fine_space
                .coarse_matrix(row2idx_offset, idx2col, row2val, idx2val);
        for (i, coarse) in self.coarses.iter_mut().enumerate() {
            coarse
                .set_value(&mat.row2val, &mat.idx2val)
                .with_context(|| format!("level {}", i + 1))?;
            if let Some(space) = self.coarse_spaces.get(i) {
                mat = space.coarse_matrix(&mat.row2idx, &mat.idx2col, &mat.row2val, &mat.idx2val);
            }
        }
        Ok(())
    }

    /// Multiply the preconditioner: `{vtx2out} = M^{-1} {vtx2res}`
    pub fn apply(&self, vtx2out: &mut [[T; NDIMVAL]], vtx2res: &[[T; NDIMVAL]]) {
        // from the fine levels to the coarse levels
        let mut level2res = vec![self.fine_space.restrict(vtx2res)];
        for space in &self.coarse_spaces {
            level2res.push(space.restrict(level2res.last().unwrap()));
        }
        // from the coarse levels to the fine levels
        let mut node2coarse: Vec<[T; NUM_MODE]> = vec![];
        for (i, (coarse, res)) in self.coarses.iter().zip(&level2res).enumerate().rev() {
            let mut node2out = vec![[T::zero(); NUM_MODE]; res.len()];
            coarse.apply(&mut node2out, res);
            if let Some(space) = self.coarse_spaces.get(i) {
                space.add_prolongate(&mut node2out, &node2coarse);
            }
            node2coarse = node2out;
        }
        self.fine.apply(vtx2out, vtx2res);
        self.fine_space.add_prolongate(vtx2out, &node2coarse);
    }
}

/// Preconditioner of a level and the coarse space to the next level, which share the clusters
fn new_level<T, Index, const NDIMVAL: usize, const NUM_MODE: usize>(
    row2idx_offset: &[Index],
    idx2col: &[Index],
    node2morton: &[u32],
    node2modes: &[[[T; NDIMVAL]; NUM_MODE]],
    max_num_node_per_cluster: usize,
) -> (
    Preconditioner<T, NDIMVAL>,
    CoarseSpace<T, NDIMVAL, NUM_MODE>,
)
where
    T: num_traits::Float + Send + Sync,
    Index: num_traits::AsPrimitive<usize> + Sync,
{
    // avoid the padding if there is only one cluster
    let n = max_num_node_per_cluster.min(node2morton.len().max(1));
    let (node2cluster, cluster2jdx_offset, jdx2node) =
        crate::vtx2cluster::from_vtx2morton(node2morton, n);
    let precond = Preconditioner::new(
        row2idx_offset,
        idx2col,
        &node2cluster,
        &cluster2jdx_offset,
        &jdx2node,
        n,
    );
    let space = CoarseSpace::new(
        row2idx_offset,
        idx2col,
        &node2cluster,
        &cluster2jdx_offset,
        &jdx2node,
        node2modes,
    );
    (precond, space)
}

/// Modes of the rigid body motion for [`CoarseSpace`] (three translations and three rotations)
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

/// Modes of the affine deformation for [`CoarseSpace`].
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

#[cfg(test)]
mod tests {
    use super::*;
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

    fn coarse_space<const NUM_MODE: usize>(
        prb: &Problem,
        vtx2modes: &[[[f64; 3]; NUM_MODE]],
        max_num_vtx_per_cluster: usize,
    ) -> CoarseSpace<f64, 3, NUM_MODE> {
        let (vtx2cluster, cluster2jdx_offset, jdx2vtx) =
            crate::vtx2cluster::from_vtx2morton(&prb.vtx2morton, max_num_vtx_per_cluster);
        CoarseSpace::new(
            &prb.mat.row2idx,
            &prb.mat.idx2col,
            &vtx2cluster,
            &cluster2jdx_offset,
            &jdx2vtx,
            vtx2modes,
        )
    }

    /// compare the product of the sparse coarse matrix with the one of `P`, `A` and `P^T`
    #[test]
    fn test_coarse_matrix() {
        fn check<const NUM_MODE: usize, const CBLKSIZE: usize>(
            prb: &Problem,
            mut vtx2modes: Vec<[[f64; 3]; NUM_MODE]>,
        ) {
            set_fixed_to_modes(&mut vtx2modes, &prb.vtx2isfix);
            let mat = &prb.mat;
            // the modes are linearly dependent in the clusters with a few vertices
            for n in [1, 2, 3, 16, 50, mat.num_blk] {
                let space = coarse_space(prb, &vtx2modes, n);
                let cmat: MatrixOwned<[f64; CBLKSIZE], usize> =
                    space.coarse_matrix(&mat.row2idx, &mat.idx2col, &mat.row2val, &mat.idx2val);
                let num_cluster = mat.num_blk.div_ceil(n);
                assert_eq!(cmat.num_blk, num_cluster);
                let x: Vec<[f64; NUM_MODE]> = (0..num_cluster)
                    .map(|i| std::array::from_fn(|j| ((i * NUM_MODE + j) as f64 * 1.7).sin()))
                    .collect();
                let mut y = vec![[0.; NUM_MODE]; num_cluster];
                cmat.mult_vec(&mut y, 0., 1., &x);
                let mut px = vec![[0.; 3]; mat.num_blk];
                space.add_prolongate(&mut px, &x);
                let mut apx = vec![[0.; 3]; mat.num_blk];
                mat.mult_vec(&mut apx, 0., 1., &px);
                let mut expected = space.restrict(&apx);
                for i_cluster in 0..num_cluster {
                    for i_mode in space.cluster2num_mode[i_cluster]..NUM_MODE {
                        expected[i_cluster][i_mode] = x[i_cluster][i_mode];
                    }
                }
                let scale = expected
                    .as_flattened()
                    .iter()
                    .fold(0f64, |m, v| m.max(v.abs()));
                for (a, b) in y.as_flattened().iter().zip(expected.as_flattened()) {
                    assert!((a - b).abs() < 1.0e-10 * scale, "{n} {a} {b}");
                }
                // the modes are reproduced from the ones of the coarse level
                let cluster2modes = space.coarse_modes(&vtx2modes);
                for i_mode in 0..NUM_MODE {
                    let val: Vec<_> = cluster2modes.iter().map(|modes| modes[i_mode]).collect();
                    let mut out = vec![[0.; 3]; mat.num_blk];
                    space.add_prolongate(&mut out, &val);
                    for (out, modes) in out.iter().zip(&vtx2modes) {
                        for (a, b) in out.iter().zip(&modes[i_mode]) {
                            assert!((a - b).abs() < 1.0e-10, "{n} {a} {b}");
                        }
                    }
                }
            }
        }
        let prb = cantilever(3);
        check::<6, 36>(&prb, vtx2modes_rigid(&prb.vtx2xyz));
        check::<12, 144>(&prb, vtx2modes_affine(&prb.vtx2xyz));
        // the coarse matrix is sparse
        let prb = cantilever(8);
        let space = coarse_space(&prb, &vtx2modes_rigid(&prb.vtx2xyz), 16);
        let num_cluster = space.num_cluster();
        println!("#cluster {num_cluster}, #block {}", space.kdx2cluster.len());
        assert!(space.kdx2cluster.len() < num_cluster * num_cluster / 2);
    }

    fn multilevel<const NUM_MODE: usize, const CBLKSIZE: usize>(
        prb: &Problem,
        mut vtx2modes: Vec<[[f64; 3]; NUM_MODE]>,
        max_num_vtx_per_cluster: usize,
        max_num_node_per_cluster: usize,
    ) -> MultilevelPreconditioner<f64, 3, NUM_MODE, CBLKSIZE> {
        set_fixed_to_modes(&mut vtx2modes, &prb.vtx2isfix);
        let mat = &prb.mat;
        let mut precond = MultilevelPreconditioner::new(
            &mat.row2idx,
            &mat.idx2col,
            &prb.vtx2morton,
            &vtx2modes,
            max_num_vtx_per_cluster,
            max_num_node_per_cluster,
        );
        precond
            .set_value(&mat.row2idx, &mat.idx2col, &mat.row2val, &mat.idx2val)
            .unwrap();
        precond
    }

    /// CG needs a symmetric positive definite preconditioner
    #[test]
    fn test_multilevel_is_symmetric() {
        let prb = cantilever(4);
        let num_vtx = prb.mat.num_blk;
        let precond = multilevel::<6, 36>(&prb, vtx2modes_rigid(&prb.vtx2xyz), 4, 3);
        assert!(precond.num_level() >= 4);
        let vector = |freq: f64| -> Vec<[f64; 3]> {
            (0..num_vtx)
                .map(|i| std::array::from_fn(|j| ((i * 3 + j) as f64 * freq).sin()))
                .collect()
        };
        let (x, y) = (vector(1.7), vector(0.3));
        let (mut mx, mut my) = (vec![[1.; 3]; num_vtx], vec![[2.; 3]; num_vtx]);
        precond.apply(&mut mx, &x);
        precond.apply(&mut my, &y);
        let (xmx, ymy) = (vtx2xn::dot(&x, &mx), vtx2xn::dot(&y, &my));
        assert!(xmx > 0. && ymy > 0.);
        let diff = vtx2xn::dot(&x, &my) - vtx2xn::dot(&y, &mx);
        assert!(diff.abs() < 1.0e-10 * (xmx * ymy).sqrt(), "{diff}");
    }

    #[test]
    fn test_pcg_multilevel() {
        let prb = cantilever(8);
        fn num_iter(prb: &Problem, apply: impl Fn(&mut [[f64; 3]], &[[f64; 3]])) -> usize {
            solve(&prb.mat, &prb.vtx2rhs, |r| {
                let mut z = vec![[0.; 3]; r.len()];
                apply(&mut z, r);
                z
            })
        }
        let one_level = {
            let precond = preconditioner(&prb.mat, &prb.vtx2morton, 32);
            num_iter(&prb, |z, r| precond.apply(z, r))
        };
        println!("one-level: {one_level} iterations");
        for (n, m) in [(32, usize::MAX), (32, 8), (16, 8), (16, 4)] {
            let precond = multilevel::<6, 36>(&prb, vtx2modes_rigid(&prb.vtx2xyz), n, m);
            let num_level = precond.num_level();
            assert_eq!(num_level == 2, m == usize::MAX);
            let rigid = num_iter(&prb, |z, r| precond.apply(z, r));
            let precond = multilevel::<12, 144>(&prb, vtx2modes_affine(&prb.vtx2xyz), n, m);
            let affine = num_iter(&prb, |z, r| precond.apply(z, r));
            println!("cluster ({n}, {m}), {num_level} levels, rigid: {rigid}, affine: {affine} iterations");
            // more levels need more iterations, because the coarse problem is solved approximately
            let ratio = if num_level == 2 { 0.5 } else { 0.75 };
            assert!((rigid as f64) < one_level as f64 * ratio);
            assert!((affine as f64) < one_level as f64 * ratio);
        }
    }

    /// scalar problem with the constant mode
    #[test]
    fn test_multilevel_laplacian() {
        let (tri2vtx, vtx2xyz) =
            crate::trimesh3_primitive::torus_zup::<usize, f32>(1.0, 0.3, 32, 16);
        let num_vtx = vtx2xyz.len();
        let (row2idx, idx2col) = crate::vtx2vtx::from_uniform_mesh(&tri2vtx, num_vtx, false);
        let mut mat = crate::linear_solver::sparse_square::graph_laplacian(&row2idx, &idx2col);
        mat.row2val.iter_mut().for_each(|v| v[0] += 0.01); // positive definite
        let vtx2order: Vec<u32> = (0..num_vtx as u32).collect();
        let mut precond = MultilevelPreconditioner::<f64, 1, 1, 1>::new(
            &mat.row2idx,
            &mat.idx2col,
            &vtx2order,
            &vec![[[1.]]; num_vtx],
            16,
            4,
        );
        precond
            .set_value(&mat.row2idx, &mat.idx2col, &mat.row2val, &mat.idx2val)
            .unwrap();
        let vtx2rhs: Vec<[f64; 1]> = (0..num_vtx).map(|i| [(i as f64 * 0.1).sin()]).collect();
        let num_iter = |precond: Option<&MultilevelPreconditioner<f64, 1, 1, 1>>| {
            let (_, hist) = crate::linear_solver::cg::conjugate_gradient_matrix_free(
                vtx2rhs.clone(),
                |x| {
                    let mut y = vec![[0.]; num_vtx];
                    mat.mult_vec(&mut y, 0., 1., x);
                    y
                },
                |r| {
                    let mut z = r.to_vec();
                    if let Some(precond) = precond {
                        precond.apply(&mut z, r);
                    }
                    z
                },
                1.0e-8,
                1000,
            );
            assert!(*hist.last().unwrap() < 1.0e-8);
            hist.len()
        };
        let num_iter_cg = num_iter(None);
        let num_iter_multilevel = num_iter(Some(&precond));
        println!("CG: {num_iter_cg}, multilevel: {num_iter_multilevel} iterations");
        assert!(num_iter_multilevel < num_iter_cg);
        // indefinite matrix
        mat.row2val.iter_mut().for_each(|v| v[0] -= 0.02);
        assert!(precond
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
