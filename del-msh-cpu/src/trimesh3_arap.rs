//! As-rigid-as-possible (ARAP) deformation of a triangle mesh.
//!
//! Let `X` be the initial shape and `x` the deformed shape. Each vertex has the rotation `R_i`, and
//! the energy is the sum over the directed edges
//! `sum_{(i,j)} |R_i (X_j - X_i) - (x_j - x_i)|^2`.
//! There are two types of the solvers, both of which are called iteratively after moving the
//! constrained vertices to their targets.
//! - [`ArapEdge::deform`]: Gauss-Newton method that updates the positions and the rotations together.
//!   The constrained vertices are kept near their targets by the penalty
//! - [`ArapSolver::deform`]: solve the linear system only for the positions, and then compute the
//!   rotations by the shape matching of the 1-ring neighborhood ([`match_rotations`]).
//!   The constrained vertices do not move at all

use crate::linear_solver::cg::conjugate_gradient_matrix_free;
use crate::linear_solver::sparse_ilu;
use crate::linear_solver::sparse_square::{
    gram_matrix, graph_laplacian, to_block_matrix, MatrixOwned,
};
use crate::vtx2xn;
use del_geo_core::vec3::Vec3;

/// Edge-based as-rigid-as-possible energy
/// (`CDef_ArapEdgeLinearDisponly` and `CDef_ArapEdge` of delfem2)
///
/// The residual of the directed edge `(i, j)` is `R_i (X_j - X_i) - (x_j - x_i)`.
pub struct ArapEdge<'a> {
    vtx2xyz_ini: &'a [[f64; 3]],
    vtx2isfix: Vec<bool>,
    /// 1-ring neighborhood. `idx` is also the index of the directed edge
    vtx2idx: Vec<usize>,
    idx2vtx: Vec<usize>,
}

impl<'a> ArapEdge<'a> {
    /// * `tri2vtx` - triangles, or any other elements whose nodes are connected with each other
    /// * `vtx2isfix` - whether the position of the vertex is given
    pub fn new<const NNODE: usize>(
        tri2vtx: &[[usize; NNODE]],
        vtx2xyz_ini: &'a [[f64; 3]],
        vtx2isfix: Vec<bool>,
    ) -> Self {
        assert_eq!(vtx2xyz_ini.len(), vtx2isfix.len());
        let (vtx2idx, idx2vtx) =
            crate::vtx2vtx::from_uniform_mesh(tri2vtx, vtx2xyz_ini.len(), false);
        Self {
            vtx2xyz_ini,
            vtx2isfix,
            vtx2idx,
            idx2vtx,
        }
    }

    pub fn num_vtx(&self) -> usize {
        self.vtx2idx.len() - 1
    }

    /// `(idx, i_vtx, j_vtx)` of the directed edges
    fn edges(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        (0..self.num_vtx()).flat_map(move |i_vtx| {
            (self.vtx2idx[i_vtx]..self.vtx2idx[i_vtx + 1])
                .map(move |idx| (idx, i_vtx, self.idx2vtx[idx]))
        })
    }

    /// rotated initial edge vectors `R_i (X_j - X_i)`
    fn rotated_edges(&self, vtx2quat: &[[f64; 4]]) -> Vec<[f64; 3]> {
        let vtx2xyz_ini = self.vtx2xyz_ini;
        self.edges()
            .map(|(_, i, j)| {
                let d = vtx2xyz_ini[j].sub(&vtx2xyz_ini[i]);
                del_geo_core::quaternion::rotate_vec3(&vtx2quat[i], &d)
            })
            .collect()
    }

    fn residual(&self, vtx2xyz: &[[f64; 3]], idx2rot: &[[f64; 3]]) -> Vec<[f64; 3]> {
        self.edges()
            .map(|(idx, i, j)| idx2rot[idx].sub(&vtx2xyz[j].sub(&vtx2xyz[i])))
            .collect()
    }

    /// * `vtx2quat` - rotation of each vertex as a quaternion `[i,j,k,w]`
    pub fn energy(&self, vtx2xyz: &[[f64; 3]], vtx2quat: &[[f64; 4]]) -> f64 {
        let res = self.residual(vtx2xyz, &self.rotated_edges(vtx2quat));
        vtx2xn::dot(&res, &res)
    }

    /// Multiply the jacobian `J` of the residual
    ///
    /// * `x` - displacements of the vertices. They are followed by the infinitesimal rotations
    ///   `w_i` of the vertices, which change the residual by `w_i x (R_i (X_j - X_i))`, if the
    ///   rotation is also the unknown
    fn mult_jacobian(&self, x: &[[f64; 3]], idx2rot: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let (disp, omega) = x.split_at(self.num_vtx());
        self.edges()
            .map(|(idx, i, j)| {
                let r = disp[i].sub(&disp[j]);
                match omega.get(i) {
                    Some(w) => r.add(&w.cross(&idx2rot[idx])),
                    None => r,
                }
            })
            .collect()
    }

    /// multiply the transpose of the jacobian. See [`Self::mult_jacobian`]
    fn mult_jacobian_transpose(
        &self,
        idx2res: &[[f64; 3]],
        idx2rot: &[[f64; 3]],
        is_rotation: bool,
    ) -> Vec<[f64; 3]> {
        let num_vtx = self.num_vtx();
        let mut y = vec![[0.; 3]; if is_rotation { 2 * num_vtx } else { num_vtx }];
        for (idx, i, j) in self.edges() {
            y[i].add_in_place(&idx2res[idx]);
            y[j].sub_in_place(&idx2res[idx]);
            if is_rotation {
                y[num_vtx + i].add_in_place(&idx2rot[idx].cross(&idx2res[idx]));
            }
        }
        y
    }

    /// negative of the half gradient of the energy for the positions, which is zero for the
    /// constrained vertices
    fn descent_direction(&self, vtx2xyz: &[[f64; 3]], idx2rot: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let idx2res = self.residual(vtx2xyz, idx2rot);
        let mut dir = self.mult_jacobian_transpose(&idx2res, idx2rot, false);
        for (i_vtx, v) in dir.iter_mut().enumerate() {
            *v = v.scale(if self.vtx2isfix[i_vtx] { 0. } else { -1. });
        }
        dir
    }

    /// inverse of the 3x3 diagonal blocks of `J^T * J` and the penalty
    fn jacobi_preconditioner(&self, idx2rot: &[[f64; 3]], weight_fix: f64) -> Vec<[f64; 9]> {
        use del_geo_core::mat3_col_major as mat3;
        let num_vtx = self.num_vtx();
        let mut diag = vec![[0.; 9]; 2 * num_vtx];
        for (idx, i, j) in self.edges() {
            for i_vtx in [i, j] {
                diag[i_vtx] = mat3::add(&diag[i_vtx], &mat3::from_identity());
            }
            let d = &idx2rot[idx];
            let rot = &mut diag[num_vtx + i];
            *rot = mat3::add(rot, &mat3::from_diagonal(&[d.squared_norm(); 3]));
            mat3::add_in_place_scaled_outer_product(rot, -1., d, d);
        }
        for (diag, is_fix) in diag.iter_mut().zip(&self.vtx2isfix) {
            if *is_fix {
                *diag = mat3::add(diag, &mat3::from_diagonal(&[weight_fix; 3]));
            }
        }
        diag.iter().map(|m| mat3::try_inverse(m).unwrap()).collect()
    }

    /// One Gauss-Newton iteration
    ///
    /// * `vtx2xyz` - current shape where the constrained vertices are already at their targets
    /// * `weight_fix` - penalty coefficient for the displacement of the constrained vertices
    /// * `is_rotation` - update the rotations too. Otherwise, only the positions are updated
    ///
    /// # Return
    /// history of the residual norm of the linear solver relative to the initial one
    pub fn deform(
        &self,
        vtx2xyz: &mut [[f64; 3]],
        vtx2quat: &mut [[f64; 4]],
        weight_fix: f64,
        is_rotation: bool,
        is_preconditioner: bool,
        (tol, max_iter): (f64, usize),
    ) -> Vec<f64> {
        use del_geo_core::quaternion;
        let num_vtx = self.num_vtx();
        let idx2rot = self.rotated_edges(vtx2quat);
        let idx2res = self.residual(vtx2xyz, &idx2rot);
        let mut rhs = self.mult_jacobian_transpose(&idx2res, &idx2rot, is_rotation);
        rhs.iter_mut().for_each(|v| *v = v.scale(-1.));
        let mult_vec = |x: &[[f64; 3]]| {
            let jx = self.mult_jacobian(x, &idx2rot);
            let mut y = self.mult_jacobian_transpose(&jx, &idx2rot, is_rotation);
            for i_vtx in (0..num_vtx).filter(|&i_vtx| self.vtx2isfix[i_vtx]) {
                y[i_vtx].add_in_place(&x[i_vtx].scale(weight_fix));
            }
            y
        };
        let diag_inv = is_preconditioner.then(|| self.jacobi_preconditioner(&idx2rot, weight_fix));
        let precond = |r: &[[f64; 3]]| match &diag_inv {
            Some(diag_inv) => std::iter::zip(diag_inv, r)
                .map(|(m, r)| del_geo_core::mat3_col_major::mult_vec(m, r))
                .collect(),
            None => r.to_vec(),
        };
        let (upd, hist) = conjugate_gradient_matrix_free(rhs, mult_vec, precond, tol, max_iter);
        let (disp, omega) = upd.split_at(num_vtx);
        vtx2xn::add_scaled_vector(vtx2xyz, 1., disp);
        for (quat, w) in vtx2quat.iter_mut().zip(omega) {
            *quat = quaternion::mult_quaternion(&quaternion::from_axisangle(w), quat);
        }
        hist
    }
}

/// Rotate each vertex such that the initial 1-ring neighborhood matches the deformed one best.
/// This minimizes the energy for the rotations (`UpdateRotationsByMatchingCluster_SVD`)
pub fn match_rotations(arap: &ArapEdge, vtx2xyz: &[[f64; 3]], vtx2quat: &mut [[f64; 4]]) {
    use del_geo_core::mat3_col_major as mat3;
    use rayon::prelude::*;
    let vtx2xyz_ini = arap.vtx2xyz_ini;
    vtx2quat
        .par_iter_mut()
        .enumerate()
        .for_each(|(i_vtx, quat)| {
            let mut cov = [0.; 9];
            for &j_vtx in &arap.idx2vtx[arap.vtx2idx[i_vtx]..arap.vtx2idx[i_vtx + 1]] {
                let d_ini = vtx2xyz_ini[j_vtx].sub(&vtx2xyz_ini[i_vtx]);
                let d_def = vtx2xyz[j_vtx].sub(&vtx2xyz[i_vtx]);
                mat3::add_in_place_scaled_outer_product(&mut cov, 1., &d_def, &d_ini);
            }
            *quat = mat3::to_quaternion(&mat3::closest_rotation(&cov));
        });
}

/// Solvers for the positions, where the rotations are computed by [`match_rotations`].
/// The names in the parentheses are the classes of delfem2
pub enum ArapSolver {
    /// Global step of the local-global method (`Deformer_Arap2`).
    ///
    /// The rotations are fixed, so the matrix is constant. In addition, all of its 3x3 blocks are
    /// the identity multiplied by a scalar, because the vertices are constrained for all the
    /// coordinates. Hence, the scalar matrix is factorized completely only once, and it is used for
    /// the x-, y- and z-coordinates. The second is the complete LU factorization of the first
    LocalGlobal(
        MatrixOwned<[f64; 1], usize>,
        sparse_ilu::Preconditioner<[f64; 1]>,
    ),
    /// Gauss-Newton method where the infinitesimal rotations are eliminated from the linear system
    /// (`Deformer_Arap`). The matrix is updated in every iteration, whose non-zero pattern is
    /// the 2-ring neighborhood
    GaussNewton {
        mat: MatrixOwned<[f64; 9], usize>,
        is_preconditioner: bool,
    },
}

impl ArapSolver {
    pub fn new_local_global(arap: &ArapEdge) -> Self {
        // the energy has both of the directed edges, so the matrix is twice the graph Laplacian
        let mut mat = graph_laplacian(&arap.vtx2idx, &arap.idx2vtx);
        mat.idx2val.iter_mut().for_each(|v| v[0] *= 2.);
        mat.row2val
            .iter_mut()
            .for_each(|v| v[0] = 2. * v[0] + 1.0e-5);
        mat.set_fixed(1., &Self::vtx2isfix::<1>(arap));
        let mut lu = sparse_ilu::Preconditioner::new();
        lu.initialize_iluk(&mat, usize::MAX); // no fill-in is dropped
        sparse_ilu::copy_value(&mut lu, &mat);
        sparse_ilu::decompose::<f64, 1, 1>(&mut lu).unwrap();
        ArapSolver::LocalGlobal(mat, lu)
    }

    pub fn new_gauss_newton(arap: &ArapEdge, is_preconditioner: bool) -> Self {
        let lap = graph_laplacian(&arap.vtx2idx, &arap.idx2vtx);
        ArapSolver::GaussNewton {
            mat: to_block_matrix(&gram_matrix(&lap)),
            is_preconditioner,
        }
    }

    fn vtx2isfix<const N: usize>(arap: &ArapEdge) -> Vec<[i32; N]> {
        arap.vtx2isfix.iter().map(|&v| [v as i32; N]).collect()
    }

    /// Hessian of the Gauss-Newton method without the constraint.
    ///
    /// Let `J = [Jx, Jw]` be the jacobian of [`ArapEdge::mult_jacobian`]. This is the Schur
    /// complement `Jx^T Jx - Jx^T Jw (Jw^T Jw)^-1 Jw^T Jx`, where `Jw^T Jw` is block diagonal.
    fn set_schur_complement(
        arap: &ArapEdge,
        idx2rot: &[[f64; 3]],
        mat: &mut MatrixOwned<[f64; 9], usize>,
    ) {
        use del_geo_core::mat3_col_major as mat3;
        mat.set_zero();
        for i_vtx in 0..arap.num_vtx() {
            let edges = arap.vtx2idx[i_vtx]..arap.vtx2idx[i_vtx + 1];
            let mut inertia = [0.; 9]; // Jw^T * Jw
            for d in &idx2rot[edges.clone()] {
                inertia = mat3::add(&inertia, &mat3::from_diagonal(&[d.squared_norm(); 3]));
                mat3::add_in_place_scaled_outer_product(&mut inertia, -1., d, d);
            }
            let inertia_inv = mat3::try_inverse(&inertia).unwrap();
            // `Jw^T * Jx` for the neighbors, followed by the one for `i_vtx`
            let mut nodes: Vec<(usize, [f64; 9])> = edges
                .map(|idx| {
                    let skew = mat3::from_vec3_to_skew_mat(&idx2rot[idx]);
                    (arap.idx2vtx[idx], mat3::scale(&skew, -1.))
                })
                .collect();
            let num_neighbor = nodes.len();
            let sum = nodes.iter().fold([0.; 9], |sum, (_, m)| mat3::add(&sum, m));
            nodes.push((i_vtx, mat3::scale(&sum, -1.)));
            for (i_node, (i, b_i)) in nodes.iter().enumerate() {
                let bt_inv = mat3::mult_mat_col_major(&mat3::transpose(b_i), &inertia_inv);
                for (j_node, (j, b_j)) in nodes.iter().enumerate() {
                    // `Jx^T * Jx` is the Laplacian of the star graph
                    let lap = match (i_node == num_neighbor, j_node == num_neighbor) {
                        (true, true) => num_neighbor as f64,
                        (false, false) if i_node == j_node => 1.,
                        (false, false) => 0.,
                        _ => -1.,
                    };
                    let val = mat3::sub(
                        &mat3::from_diagonal(&[lap; 3]),
                        &mat3::mult_mat_col_major(&bt_inv, b_j),
                    );
                    let dist = if i == j {
                        &mut mat.row2val[*i]
                    } else {
                        // the columns are sorted
                        let idx0 = mat.row2idx[*i];
                        let cols = &mat.idx2col[idx0..mat.row2idx[i + 1]];
                        &mut mat.idx2val[idx0 + cols.binary_search(j).unwrap()]
                    };
                    *dist = mat3::add(dist, &val);
                }
            }
        }
    }

    /// Update the positions, and then the rotations
    ///
    /// * `vtx2xyz` - current shape where the constrained vertices are already at their targets
    ///
    /// # Return
    /// history of the residual norm of the linear solver relative to the initial one.
    /// This has only one entry for the local-global method, which uses the direct solver
    pub fn deform(
        &mut self,
        arap: &ArapEdge,
        vtx2xyz: &mut [[f64; 3]],
        vtx2quat: &mut [[f64; 4]],
        (tol, max_iter): (f64, usize),
    ) -> Vec<f64> {
        let idx2rot = arap.rotated_edges(vtx2quat);
        let rhs = arap.descent_direction(vtx2xyz, &idx2rot);
        let (upd, hist) = match self {
            ArapSolver::LocalGlobal(mat, lu) => {
                let mut upd = rhs.clone();
                solve_scalar_lu(lu, &mut upd);
                let mut res = rhs.clone();
                mat.as_ref()
                    .mult_multidimvec_for_scalar_sparse(&mut res, 1., -1., &upd);
                let sqnorm_ini = vtx2xn::dot(&rhs, &rhs);
                let ratio = if sqnorm_ini == 0. {
                    0. // already converged
                } else {
                    (vtx2xn::dot(&res, &res) / sqnorm_ini).sqrt()
                };
                (upd, vec![ratio])
            }
            ArapSolver::GaussNewton {
                mat,
                is_preconditioner,
            } => {
                Self::set_schur_complement(arap, &idx2rot, mat);
                for val in mat.row2val.iter_mut() {
                    (0..3).for_each(|i_dim| val[i_dim * 4] += 1.0e-8);
                }
                mat.set_fixed(1., &Self::vtx2isfix::<3>(arap));
                let ilu = is_preconditioner.then(|| factorize_ilu0(mat));
                let mult_vec = |x: &[[f64; 3]]| {
                    let mut y = vec![[0.; 3]; x.len()];
                    mat.mult_vec(&mut y, 0., 1., x);
                    y
                };
                let precond = |r: &[[f64; 3]]| {
                    let mut z = r.to_vec();
                    if let Some(ilu) = &ilu {
                        sparse_ilu::solve_preconditioning_vec(&mut z, ilu);
                    }
                    z
                };
                conjugate_gradient_matrix_free(rhs, mult_vec, precond, tol, max_iter)
            }
        };
        vtx2xn::add_scaled_vector(vtx2xyz, 1., &upd);
        match_rotations(arap, vtx2xyz, vtx2quat);
        hist
    }
}

fn factorize_ilu0(mat: &MatrixOwned<[f64; 9], usize>) -> sparse_ilu::Preconditioner<[f64; 9]> {
    let mut ilu = sparse_ilu::Preconditioner::new();
    ilu.initialize_ilu0(mat);
    sparse_ilu::copy_value(&mut ilu, mat);
    sparse_ilu::decompose::<f64, 3, 9>(&mut ilu).unwrap();
    ilu
}

/// Forward and backward substitution of a scalar factorization for 3D vectors.
/// This is `sparse_ilu::solve_preconditioning_vec` where the coordinates are solved at once
fn solve_scalar_lu(lu: &sparse_ilu::Preconditioner<[f64; 1]>, vtx2vec: &mut [[f64; 3]]) {
    // subtract the product of the off-diagonal entries `idxs` and the vector
    let subtract = |idxs: std::ops::Range<usize>, v: [f64; 3], vtx2vec: &[[f64; 3]]| {
        std::iter::zip(&lu.idx2col[idxs.clone()], &lu.idx2val[idxs]).fold(v, |v, (&j, a)| {
            let w = &vtx2vec[j];
            [v[0] - a[0] * w[0], v[1] - a[0] * w[1], v[2] - a[0] * w[2]]
        })
    };
    for i in 0..lu.num_blk {
        let v = subtract(lu.row2idx[i]..lu.row2idx_dia[i], vtx2vec[i], vtx2vec);
        vtx2vec[i] = v.scale(lu.row2val[i][0]); // the inverse of the diagonal is stored
    }
    for i in (0..lu.num_blk).rev() {
        vtx2vec[i] = subtract(lu.row2idx_dia[i]..lu.row2idx[i + 1], vtx2vec[i], vtx2vec);
    }
}

#[cfg(test)]
mod tests {
    //! Port of the demos of delfem2, where the bottom of a cylinder is fixed and the top is moved
    //! <https://github.com/nobuyuki83/delfem2/tree/master/examples_oldgl_glfw>
    //! - `610_DefArapEdge`: [`ArapEdge::deform`] with one iteration per frame (see [`ArapMethod`])
    //! - `611_DefArap`: [`ArapSolver::deform`]

    use super::*;
    use crate::trimesh3_laplacian_deformation::tests::{
        handle_transform, max_distance, Constraint, Problem,
    };

    /// penalty coefficient of the constrained vertices
    const WEIGHT_BC: f64 = 100.;

    /// problem of `610_DefArapEdge`. The cylinder is already compressed in the first frame
    fn problem_arap_edge() -> Problem {
        Problem::new(16, |t| 0.5 + 0.1 * (0.05 * t).cos())
    }

    /// problem of `611_DefArap`, which is finer than `610_DefArapEdge`
    fn problem_arap() -> Problem {
        Problem::new(32, |t| 0.5 + 0.1 * (0.05 * t).cos())
    }

    fn new_arap_edge(problem: &Problem) -> ArapEdge<'_> {
        ArapEdge::new(&problem.tri2vtx, &problem.vtx2xyz_ini, problem.vtx2isfix())
    }

    /// The phases of the demo `610_DefArapEdge`
    #[derive(Clone, Copy, Debug)]
    enum ArapMethod {
        /// The rotations are fixed to the identity
        LinearDisponly,
        /// The rotations are updated, but they are reset to the identity in every frame.
        /// The result does not depend on the previous frame
        LinearDisprot { is_preconditioner: bool },
        /// The rotations are taken over from the previous frame
        NonlinearDisprot,
    }

    impl ArapMethod {
        /// one iteration of [`ArapEdge::deform`] for a frame
        fn deform(
            &self,
            arap: &ArapEdge,
            vtx2xyz: &mut [[f64; 3]],
            vtx2quat: &mut [[f64; 4]],
            tol: (f64, usize),
        ) -> Vec<f64> {
            let (is_rotation, is_preconditioner) = match self {
                ArapMethod::LinearDisponly => (false, false),
                ArapMethod::LinearDisprot { is_preconditioner } => (true, *is_preconditioner),
                ArapMethod::NonlinearDisprot => (true, true),
            };
            if !matches!(self, ArapMethod::NonlinearDisprot) {
                vtx2quat.fill(del_geo_core::quaternion::identity());
            }
            arap.deform(
                vtx2xyz,
                vtx2quat,
                WEIGHT_BC,
                is_rotation,
                is_preconditioner,
                tol,
            )
        }
    }

    /// `(tolerance, maximum number of iterations)` for the demo `611_DefArap`.
    /// The maximum was 300 in the original demo, which is slightly too small without the preconditioner
    const ARAP_TOLERANCE: (f64, usize) = (1.0e-7, 400);

    /// add the uniform random noise in `[-0.01, 0.01)` to all the coordinates
    fn add_noise(vtx2xyz: &mut [[f64; 3]], rng: &mut impl rand::Rng) {
        use rand::RngExt;
        for v in vtx2xyz.as_flattened_mut() {
            *v += rng.random_range(-0.01..0.01);
        }
    }

    /// The demo `610_DefArapEdge`: the method is switched while the top keeps moving.
    ///
    /// As in the original demo, noise is added to the shape before each frame of the last two phases
    /// to check the robustness.
    /// The initial shape is saved as an OBJ file, and the motion as a PC2 file.
    #[test]
    fn test_arap_edge() -> anyhow::Result<()> {
        use rand::SeedableRng;
        let problem = problem_arap_edge();
        let arap = new_arap_edge(&problem);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
        let mut vtx2xyz = problem.vtx2xyz_ini.clone();
        let mut vtx2quat = vec![del_geo_core::quaternion::identity(); vtx2xyz.len()];
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        crate::io_wavefront_obj::save_tri2vtx_vtx2xyz(
            path_dir_out.join("trimesh3_arap__arap_edge.obj"),
            &problem.tri2vtx,
            &problem.vtx2xyz_ini,
        )?;
        let mut cache = crate::io_pc2::Writer::new(
            path_dir_out.join("trimesh3_arap__arap_edge.pc2"),
            vtx2xyz.len(),
            0.,
            1.,
        )?;
        let without_prec = ArapMethod::LinearDisprot {
            is_preconditioner: false,
        };
        let with_prec = ArapMethod::LinearDisprot {
            is_preconditioner: true,
        };
        // (method, frames, is_noise, maximum number of iterations)
        let phases = [
            (ArapMethod::LinearDisponly, 0..50, false, 300),
            (without_prec, 50..100, false, 400),
            (with_prec, 100..200, true, 400),
            (ArapMethod::NonlinearDisprot, 200..400, true, 400),
        ];
        let tol = 1.0e-4;
        for (method, frames, is_noise, max_iter) in phases {
            vtx2quat.fill(del_geo_core::quaternion::identity());
            let (mut max_num_iter, mut max_energy) = (0, 0f64);
            for i_frame in frames {
                if is_noise {
                    add_noise(&mut vtx2xyz, &mut rng);
                }
                problem.set_constrained_position(&mut vtx2xyz, i_frame);
                let hist = method.deform(&arap, &mut vtx2xyz, &mut vtx2quat, (tol, max_iter));
                let residual = *hist.last().unwrap();
                assert!(residual < tol, "{method:?} {i_frame}: {residual}");
                max_num_iter = max_num_iter.max(hist.len());
                max_energy = max_energy.max(arap.energy(&vtx2xyz, &vtx2quat));
                cache.write_frame(vtx2xyz.as_flattened())?;
            }
            println!(
                "{method:?}, maximum number of iterations: {max_num_iter}, maximum energy: {max_energy}"
            );
        }
        cache.finish()
    }

    /// The linear methods should not depend on the preconditioner and the previous shape
    #[test]
    fn test_arap_edge_linear() {
        use rand::SeedableRng;
        let problem = problem_arap_edge();
        let arap = new_arap_edge(&problem);
        let num_vtx = arap.num_vtx();
        let tol = (1.0e-10, 5000);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
        let mut vtx2quat = vec![del_geo_core::quaternion::identity(); num_vtx];
        for i_frame in [0, 40, 80] {
            let mut vtx2xyz_target = problem.vtx2xyz_ini.clone();
            problem.set_constrained_position(&mut vtx2xyz_target, i_frame);
            {
                // without the rotation, `J^T * J` is twice the graph Laplacian
                let mut vtx2xyz = vtx2xyz_target.clone();
                let hist =
                    ArapMethod::LinearDisponly.deform(&arap, &mut vtx2xyz, &mut vtx2quat, tol);
                assert!(*hist.last().unwrap() < tol.0);
                let lap = graph_laplacian(&arap.vtx2idx, &arap.idx2vtx);
                let disp: Vec<_> = std::iter::zip(&vtx2xyz, &problem.vtx2xyz_ini)
                    .map(|(p, p_ini)| p.sub(p_ini))
                    .collect();
                let upd: Vec<_> = std::iter::zip(&vtx2xyz, &vtx2xyz_target)
                    .map(|(p, q)| p.sub(q))
                    .collect();
                let mut res = vec![[0.; 3]; num_vtx];
                lap.as_ref()
                    .mult_multidimvec_for_scalar_sparse(&mut res, 0., 2., &disp);
                for i_vtx in (0..num_vtx).filter(|&i_vtx| arap.vtx2isfix[i_vtx]) {
                    res[i_vtx].add_in_place(&upd[i_vtx].scale(WEIGHT_BC));
                }
                let err = vtx2xn::dot(&res, &res).sqrt();
                assert!(err < 1.0e-7, "{i_frame}: {err}");
            }
            let [vtx2xyz0, vtx2xyz1] = [false, true].map(|is_preconditioner| {
                let mut vtx2xyz = vtx2xyz_target.clone();
                if is_preconditioner {
                    add_noise(&mut vtx2xyz, &mut rng);
                    problem.set_constrained_position(&mut vtx2xyz, i_frame);
                }
                let method = ArapMethod::LinearDisprot { is_preconditioner };
                let hist = method.deform(&arap, &mut vtx2xyz, &mut vtx2quat, tol);
                assert!(*hist.last().unwrap() < tol.0, "{method:?}");
                vtx2xyz
            });
            let err = max_distance(&vtx2xyz0, &vtx2xyz1);
            assert!(err < 1.0e-6, "{i_frame}: {err}");
        }
    }

    /// If only the top is constrained, the whole cylinder should follow its rigid motion exactly.
    /// This requires the rotations to be updated correctly.
    #[test]
    fn test_arap_edge_rigid_motion() {
        let mut problem = problem_arap_edge();
        for constraint in problem.vtx2constraint.iter_mut() {
            if *constraint == Constraint::Fixed {
                *constraint = Constraint::Free;
            }
        }
        let arap = new_arap_edge(&problem);
        let i_frame = 40;
        let transform = handle_transform(i_frame, problem.handle_height);
        let vtx2xyz_rigid: Vec<_> = problem
            .vtx2xyz_ini
            .iter()
            .map(|p| {
                del_geo_core::mat4_col_major::transform_homogeneous(&transform, p)
                    .unwrap()
                    .0
            })
            .collect();
        let mut vtx2xyz = problem.vtx2xyz_ini.clone();
        let mut vtx2quat = vec![del_geo_core::quaternion::identity(); vtx2xyz.len()];
        for _i_iter in 0..8 {
            problem.set_constrained_position(&mut vtx2xyz, i_frame);
            ArapMethod::NonlinearDisprot.deform(
                &arap,
                &mut vtx2xyz,
                &mut vtx2quat,
                (1.0e-10, 5000),
            );
        }
        assert!(arap.energy(&vtx2xyz, &vtx2quat) < 1.0e-12);
        assert!(max_distance(&vtx2xyz, &vtx2xyz_rigid) < 1.0e-6);
    }

    /// The demo `611_DefArap`
    /// - the local-global method, with 3 iterations per frame
    /// - the Gauss-Newton method, with 1 iteration per frame. The preconditioner is used in the latter half
    ///
    /// The initial shape is saved as an OBJ file, and the motions as PC2 files.
    #[test]
    fn test_arap() -> anyhow::Result<()> {
        let problem = problem_arap();
        let arap = new_arap_edge(&problem);
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        crate::io_wavefront_obj::save_tri2vtx_vtx2xyz(
            path_dir_out.join("trimesh3_arap__arap.obj"),
            &problem.tri2vtx,
            &problem.vtx2xyz_ini,
        )?;
        let simulate = |name: &str,
                        phases: Vec<(ArapSolver, std::ops::Range<usize>)>,
                        num_iter: usize|
         -> anyhow::Result<()> {
            let mut vtx2xyz = problem.vtx2xyz_ini.clone();
            let mut vtx2quat = vec![del_geo_core::quaternion::identity(); vtx2xyz.len()];
            let mut cache = crate::io_pc2::Writer::new(
                path_dir_out.join(format!("trimesh3_arap__arap__{name}.pc2")),
                vtx2xyz.len(),
                0.,
                1.,
            )?;
            for (mut solver, frames) in phases {
                let (mut max_num_iter, mut max_energy, mut max_residual) = (0, 0f64, 0f64);
                for i_frame in frames.clone() {
                    problem.set_constrained_position(&mut vtx2xyz, i_frame);
                    for _iter in 0..num_iter {
                        let hist =
                            solver.deform(&arap, &mut vtx2xyz, &mut vtx2quat, ARAP_TOLERANCE);
                        max_residual = max_residual.max(*hist.last().unwrap());
                        max_num_iter = max_num_iter.max(hist.len());
                    }
                    max_energy = max_energy.max(arap.energy(&vtx2xyz, &vtx2quat));
                    cache.write_frame(vtx2xyz.as_flattened())?;
                }
                println!(
                    "{name} {frames:?}, maximum number of iterations: {max_num_iter}, \
                     maximum residual: {max_residual}, maximum energy: {max_energy}"
                );
                assert!(max_residual < ARAP_TOLERANCE.0, "{name} {frames:?}");
            }
            cache.finish()
        };
        simulate(
            "local_global",
            vec![(ArapSolver::new_local_global(&arap), 0..200)],
            3,
        )?;
        simulate(
            "gauss_newton",
            vec![
                (ArapSolver::new_gauss_newton(&arap, false), 0..200),
                (ArapSolver::new_gauss_newton(&arap, true), 200..400),
            ],
            1,
        )
    }

    /// The initial shape should not change without any motion
    #[test]
    fn test_arap_initial_shape() {
        let problem = problem_arap_edge();
        let arap = new_arap_edge(&problem);
        for mut solver in [
            ArapSolver::new_local_global(&arap),
            ArapSolver::new_gauss_newton(&arap, true),
        ] {
            let mut vtx2xyz = problem.vtx2xyz_ini.clone();
            let mut vtx2quat = vec![del_geo_core::quaternion::identity(); vtx2xyz.len()];
            let hist = solver.deform(&arap, &mut vtx2xyz, &mut vtx2quat, ARAP_TOLERANCE);
            assert!(hist.iter().all(|&r| r < ARAP_TOLERANCE.0));
            assert!(max_distance(&vtx2xyz, &problem.vtx2xyz_ini) < 1.0e-12);
        }
    }

    /// The Schur complement should be the same as the elimination of the rotations from `J^T * J`
    #[test]
    fn test_arap_schur_complement() {
        use rand::SeedableRng;
        let problem = problem_arap_edge();
        let arap = new_arap_edge(&problem);
        let num_vtx = arap.num_vtx();
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
        let mut vtx2xyz = problem.vtx2xyz_ini.clone();
        add_noise(&mut vtx2xyz, &mut rng);
        let mut vtx2quat = vec![del_geo_core::quaternion::identity(); num_vtx];
        match_rotations(&arap, &vtx2xyz, &mut vtx2quat);
        let idx2rot = arap.rotated_edges(&vtx2quat);
        let lap = graph_laplacian(&arap.vtx2idx, &arap.idx2vtx);
        let mut mat = to_block_matrix(&gram_matrix(&lap));
        ArapSolver::set_schur_complement(&arap, &idx2rot, &mut mat);
        //
        let mut x = vec![[0.; 3]; 2 * num_vtx];
        add_noise(&mut x[..num_vtx], &mut rng);
        let mut y0 = vec![[0.; 3]; num_vtx];
        mat.mult_vec(&mut y0, 0., 1., &x[..num_vtx]);
        // the rotations that minimize the quadratic energy for the displacement
        let mult = |x: &[[f64; 3]]| {
            arap.mult_jacobian_transpose(&arap.mult_jacobian(x, &idx2rot), &idx2rot, true)
        };
        let y = mult(&x);
        let diag_inv = arap.jacobi_preconditioner(&idx2rot, WEIGHT_BC);
        for i in num_vtx..2 * num_vtx {
            x[i] = del_geo_core::mat3_col_major::mult_vec(&diag_inv[i], &y[i]).scale(-1.);
        }
        let y1 = mult(&x);
        assert!(vtx2xn::dot(&y0, &y0).sqrt() > 0.1);
        assert!(max_distance(&y0, &y1[..num_vtx]) < 1.0e-10);
        assert!(max_distance(&y1[num_vtx..], &vec![[0.; 3]; num_vtx]) < 1.0e-10);
    }

    /// The local-global method should never increase the energy, and both of the methods should converge
    /// to the same shape
    #[test]
    fn test_arap_methods_agree() {
        let problem = problem_arap_edge();
        let arap = new_arap_edge(&problem);
        let mut vtx2xyz = problem.vtx2xyz_ini.clone();
        let mut vtx2quat = vec![del_geo_core::quaternion::identity(); vtx2xyz.len()];
        let norm_gradient = |vtx2xyz: &[[f64; 3]], vtx2quat: &[[f64; 4]]| {
            let dir = arap.descent_direction(vtx2xyz, &arap.rotated_edges(vtx2quat));
            vtx2xn::dot(&dir, &dir).sqrt()
        };
        let tol = (1.0e-10, 5000);
        let mut local_global = ArapSolver::new_local_global(&arap);
        for i_frame in 0..=20 {
            problem.set_constrained_position(&mut vtx2xyz, i_frame);
            local_global.deform(&arap, &mut vtx2xyz, &mut vtx2quat, tol);
        }
        let (mut vtx2xyz_gn, mut vtx2quat_gn) = (vtx2xyz.clone(), vtx2quat.clone());
        let mut energy = arap.energy(&vtx2xyz, &vtx2quat);
        for _iter in 0..500 {
            local_global.deform(&arap, &mut vtx2xyz, &mut vtx2quat, tol);
            let energy_new = arap.energy(&vtx2xyz, &vtx2quat);
            assert!(energy_new < energy + 1.0e-12, "{energy} {energy_new}");
            energy = energy_new;
        }
        let mut gauss_newton = ArapSolver::new_gauss_newton(&arap, true);
        for _iter in 0..60 {
            gauss_newton.deform(&arap, &mut vtx2xyz_gn, &mut vtx2quat_gn, tol);
        }
        println!(
            "gradient: {} {}, energy: {energy} {}, distance: {}",
            norm_gradient(&vtx2xyz, &vtx2quat),
            norm_gradient(&vtx2xyz_gn, &vtx2quat_gn),
            arap.energy(&vtx2xyz_gn, &vtx2quat_gn),
            max_distance(&vtx2xyz, &vtx2xyz_gn)
        );
        assert!(norm_gradient(&vtx2xyz, &vtx2quat) < 1.0e-6);
        assert!(norm_gradient(&vtx2xyz_gn, &vtx2quat_gn) < 1.0e-6);
        assert!(max_distance(&vtx2xyz, &vtx2xyz_gn) < 1.0e-4);
    }
}
