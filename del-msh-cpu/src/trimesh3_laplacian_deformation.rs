//! Laplacian deformation of a triangle mesh.
//!
//! Let `L` be the graph Laplacian and `X` the initial shape. The deformed shape is computed from the
//! current shape `y`, where the constrained vertices are already at their targets.
//! - Penalty methods: `y` is updated by `u` that minimizes
//!   `|L(y + u - X)|^2 + w * sum_{i in constrained} |u_i|^2`.
//!   All of them have the same solution
//! - Direct constraint ([`Method::Asymmetric`]): solve `Lx = LX` where the rows of the constrained
//!   vertices are replaced by `x_i = y_i`
//!
//! The energy is linear, so the local rotation is not considered.
//! See [`crate::trimesh3_arap`] for the deformation with the rotation.

use crate::linear_solver::bicgstab::bicgstab;
use crate::linear_solver::cg::conjugate_gradient_matrix_free;
use crate::linear_solver::sparse_ilu;
use crate::linear_solver::sparse_square::{
    gram_matrix, graph_laplacian, to_block_matrix, MatrixOwned,
};
use crate::vtx2xn;
use del_geo_core::vec3::Vec3;

/// Solvers of the Laplacian deformation. `L` is the graph Laplacian.
/// The names in the parentheses are the classes of delfem2
#[derive(Clone, Copy, Debug)]
pub enum Method {
    /// `L^T * L` as a scalar sparse matrix (`CDef_LaplacianLinearDegenerate`)
    Degenerate { is_preconditioner: bool },
    /// multiply `L` and `L^T` successively without computing `L^T * L` (`CDef_LaplacianLinearGram`)
    Gram { is_preconditioner: bool },
    /// `L^T * L` as a sparse matrix of 3x3 blocks (`CDef_LaplacianLinear`)
    Block { is_preconditioner: bool },
    /// direct constraint with the asymmetric matrix (`CDef_LaplacianLinearAsym`)
    Asymmetric,
}

/// system matrix of the elastic energy
enum System {
    Degenerate(MatrixOwned<[f64; 1], usize>),
    /// graph Laplacian
    Gram(MatrixOwned<[f64; 1], usize>),
    Block(MatrixOwned<[f64; 9], usize>),
}

impl System {
    /// `L^T * L * x`
    fn mult_vec(&self, x: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let mut y = vec![[0.; 3]; x.len()];
        match self {
            System::Degenerate(mat) => mat
                .as_ref()
                .mult_multidimvec_for_scalar_sparse(&mut y, 0., 1., x),
            System::Gram(lap) => {
                let mut lx = vec![[0.; 3]; x.len()];
                let lap = lap.as_ref();
                lap.mult_multidimvec_for_scalar_sparse(&mut lx, 0., 1., x);
                // the graph Laplacian is symmetric, so `L^T = L`
                lap.mult_multidimvec_for_scalar_sparse(&mut y, 0., 1., &lx);
            }
            System::Block(mat) => mat.mult_vec(&mut y, 0., 1., x),
        }
        y
    }
}

enum Preconditioner {
    Identity,
    /// inverse of the diagonal, common for the x-, y- and z-coordinates
    Jacobi(Vec<f64>),
    Ilu(sparse_ilu::Preconditioner<[f64; 9]>),
}

impl Preconditioner {
    fn solve(&self, r: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let mut z = r.to_vec();
        match self {
            Preconditioner::Identity => {}
            Preconditioner::Jacobi(vtx2inv) => {
                for (z, inv) in z.iter_mut().zip(vtx2inv) {
                    *z = z.scale(*inv);
                }
            }
            Preconditioner::Ilu(ilu) => sparse_ilu::solve_preconditioning_vec(&mut z, ilu),
        }
        z
    }
}

enum Solver {
    Penalty(System, Preconditioner),
    /// graph Laplacian with the rows of the constrained vertices replaced, and `LX`
    Asymmetric(MatrixOwned<[f64; 1], usize>, Vec<[f64; 3]>),
}

/// Laplacian deformation of a triangle mesh
pub struct LaplacianDeformer<'a> {
    vtx2xyz_ini: &'a [[f64; 3]],
    vtx2isfix: Vec<bool>,
    weight_fix: f64,
    solver: Solver,
}

impl<'a> LaplacianDeformer<'a> {
    /// * `vtx2isfix` - whether the position of the vertex is given
    /// * `weight_fix` - penalty coefficient for the displacement of the constrained vertices.
    ///   This is not used for [`Method::Asymmetric`]
    pub fn new(
        tri2vtx: &[[usize; 3]],
        vtx2xyz_ini: &'a [[f64; 3]],
        vtx2isfix: Vec<bool>,
        weight_fix: f64,
        method: Method,
    ) -> Self {
        assert_eq!(vtx2xyz_ini.len(), vtx2isfix.len());
        let (vtx2idx, idx2vtx) =
            crate::vtx2vtx::from_uniform_mesh(tri2vtx, vtx2xyz_ini.len(), false);
        let mut lap = graph_laplacian(&vtx2idx, &idx2vtx);
        let gram = gram_matrix(&lap);
        let jacobi = |is_preconditioner: bool| {
            if !is_preconditioner {
                return Preconditioner::Identity;
            }
            let inverse = |(i_vtx, val): (usize, &[f64; 1])| {
                let penalty = if vtx2isfix[i_vtx] { weight_fix } else { 0. };
                1. / (val[0] + penalty)
            };
            Preconditioner::Jacobi(gram.row2val.iter().enumerate().map(inverse).collect())
        };
        let solver = match method {
            Method::Degenerate { is_preconditioner } => {
                let precond = jacobi(is_preconditioner);
                Solver::Penalty(System::Degenerate(gram), precond)
            }
            Method::Gram { is_preconditioner } => {
                Solver::Penalty(System::Gram(lap), jacobi(is_preconditioner))
            }
            Method::Block { is_preconditioner } => {
                let precond = if is_preconditioner {
                    let mut mat = to_block_matrix(&gram);
                    for (i_vtx, val) in mat.row2val.iter_mut().enumerate() {
                        if vtx2isfix[i_vtx] {
                            (0..3).for_each(|i_dim| val[i_dim * 4] += weight_fix);
                        }
                    }
                    let mut ilu = sparse_ilu::Preconditioner::new();
                    ilu.initialize_iluk(&mat, 20);
                    sparse_ilu::copy_value(&mut ilu, &mat);
                    sparse_ilu::decompose::<f64, 3, 9>(&mut ilu).unwrap();
                    Preconditioner::Ilu(ilu)
                } else {
                    Preconditioner::Identity
                };
                Solver::Penalty(System::Block(to_block_matrix(&gram)), precond)
            }
            Method::Asymmetric => {
                let mut rhs = vec![[0.; 3]; vtx2xyz_ini.len()];
                lap.as_ref()
                    .mult_multidimvec_for_scalar_sparse(&mut rhs, 0., 1., vtx2xyz_ini);
                for i_vtx in (0..lap.num_blk).filter(|&i_vtx| vtx2isfix[i_vtx]) {
                    lap.idx2val[lap.row2idx[i_vtx]..lap.row2idx[i_vtx + 1]].fill([0.]);
                    lap.row2val[i_vtx] = [1.];
                }
                Solver::Asymmetric(lap, rhs)
            }
        };
        Self {
            vtx2xyz_ini,
            vtx2isfix,
            weight_fix,
            solver,
        }
    }

    /// Compute the positions of the vertices that are not constrained
    ///
    /// * `vtx2xyz` - current shape where the constrained vertices are already at their targets
    ///
    /// # Return
    /// history of the residual norm relative to the initial one
    pub fn deform(&self, vtx2xyz: &mut [[f64; 3]], (tol, max_iter): (f64, usize)) -> Vec<f64> {
        match &self.solver {
            Solver::Penalty(system, precond) => {
                let disp: Vec<_> = std::iter::zip(self.vtx2xyz_ini, vtx2xyz.iter())
                    .map(|(p_ini, p)| p_ini.sub(p))
                    .collect();
                let rhs = system.mult_vec(&disp);
                let mult_vec = |x: &[[f64; 3]]| {
                    let mut y = system.mult_vec(x);
                    for (y, x, is_fix) in itertools::izip!(&mut y, x, &self.vtx2isfix) {
                        if *is_fix {
                            y.add_in_place(&x.scale(self.weight_fix));
                        }
                    }
                    y
                };
                let (upd, hist) = conjugate_gradient_matrix_free(
                    rhs,
                    mult_vec,
                    |r| precond.solve(r),
                    tol,
                    max_iter,
                );
                vtx2xn::add_scaled_vector(vtx2xyz, 1., &upd);
                hist
            }
            Solver::Asymmetric(mat, rhs) => {
                let mut rhs = rhs.clone();
                for (rhs, p, is_fix) in itertools::izip!(&mut rhs, vtx2xyz.iter(), &self.vtx2isfix)
                {
                    if *is_fix {
                        *rhs = *p;
                    }
                }
                let mult_vec = |x: &[[f64; 3]]| {
                    let mut y = vec![[0.; 3]; x.len()];
                    mat.as_ref()
                        .mult_multidimvec_for_scalar_sparse(&mut y, 0., 1., x);
                    y
                };
                let (sol, hist) = bicgstab(rhs, mult_vec, tol, max_iter);
                vtx2xyz.copy_from_slice(&sol);
                hist
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! Port of the demo `609_DefLaplacian` of delfem2
    //! <https://github.com/nobuyuki83/delfem2/tree/master/examples_oldgl_glfw/609_DefLaplacian>
    //!
    //! In contrast to the original demo, where the reference shape is replaced by the deformed shape
    //! every time the method is switched, the reference is always the initial shape.
    //!
    //! The motion of the cylinder is also used for the tests of [`crate::trimesh3_arap`].

    use super::*;

    const NUM_FRAME_PER_METHOD: usize = 100;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) enum Constraint {
        Free,
        /// fixed at the initial position
        Fixed,
        /// moved by [`handle_transform`]
        Handle,
    }

    /// in the order of the original demo
    const METHODS: [Method; 7] = [
        Method::Degenerate {
            is_preconditioner: false,
        },
        Method::Degenerate {
            is_preconditioner: true,
        },
        Method::Gram {
            is_preconditioner: false,
        },
        Method::Gram {
            is_preconditioner: true,
        },
        Method::Block {
            is_preconditioner: false,
        },
        Method::Block {
            is_preconditioner: true,
        },
        Method::Asymmetric,
    ];

    /// Convergence tolerance and the maximum number of iterations.
    ///
    /// These are the same as the original demo except for the maximum number of iterations of
    /// `Asymmetric`, which was 100 and too small to converge
    fn default_tolerance(method: Method) -> (f64, usize) {
        match method {
            Method::Degenerate { .. } | Method::Block { .. } => (1.0e-5, 300),
            Method::Gram { .. } => (1.0e-7, 300),
            Method::Asymmetric => (1.0e-5, 300),
        }
    }

    pub(crate) struct Problem {
        pub(crate) tri2vtx: Vec<[usize; 3]>,
        pub(crate) vtx2xyz_ini: Vec<[f64; 3]>,
        pub(crate) vtx2constraint: Vec<Constraint>,
        /// height of the center of the top for the frame
        pub(crate) handle_height: fn(f64) -> f64,
    }

    impl Problem {
        /// * `ndiv` - number of the divisions in the circumference and in the length
        pub(crate) fn new(ndiv: usize, handle_height: fn(f64) -> f64) -> Self {
            let (tri2vtx, vtx2xyz_ini) =
                crate::trimesh3_primitive::cylinder_closed_end_yup(0.2, 1.6, ndiv, ndiv, true);
            let vtx2constraint = vtx2xyz_ini
                .iter()
                .map(|p: &[f64; 3]| match p[1] {
                    y if y < -0.65 => Constraint::Fixed,
                    y if y > 0.65 => Constraint::Handle,
                    _ => Constraint::Free,
                })
                .collect();
            Self {
                tri2vtx,
                vtx2xyz_ini,
                vtx2constraint,
                handle_height,
            }
        }

        /// move the constrained vertices to their targets
        pub(crate) fn set_constrained_position(&self, vtx2xyz: &mut [[f64; 3]], i_frame: usize) {
            let transform = handle_transform(i_frame, self.handle_height);
            for (p, p_ini, constraint) in
                itertools::izip!(vtx2xyz, &self.vtx2xyz_ini, &self.vtx2constraint)
            {
                match constraint {
                    Constraint::Free => {}
                    Constraint::Fixed => *p = *p_ini,
                    Constraint::Handle => {
                        *p = del_geo_core::mat4_col_major::transform_homogeneous(&transform, p_ini)
                            .unwrap()
                            .0
                    }
                }
            }
        }

        pub(crate) fn vtx2isfix(&self) -> Vec<bool> {
            self.vtx2constraint
                .iter()
                .map(|c| *c != Constraint::Free)
                .collect()
        }
    }

    /// motion of the top of the cylinder
    pub(crate) fn handle_transform(i_frame: usize, height: fn(f64) -> f64) -> [f64; 16] {
        use del_geo_core::mat4_col_major as mat4;
        let t = i_frame as f64;
        let to_origin = mat4::from_translate(&[0., -0.8, 0.]);
        // Rodrigues parameters `v`, i.e., the rotation angle is `2 * atan(|v|/2)`
        let v = [0., 2. * (0.03 * t).sin(), (0.07 * t).sin()];
        let quat = del_geo_core::quaternion::normalized(&[0.5 * v[0], 0.5 * v[1], 0.5 * v[2], 1.]);
        let rotation = del_geo_core::quaternion::to_mat4_col_major(&quat);
        let translation = mat4::from_translate(&[0.2 * (0.03 * t).sin(), height(t), 0.]);
        mat4::mult_three_mats_col_major(&translation, &rotation, &to_origin)
    }

    /// largest distance between the corresponding vertices
    pub(crate) fn max_distance<'a>(
        vtx2xyz0: impl IntoIterator<Item = &'a [f64; 3]>,
        vtx2xyz1: impl IntoIterator<Item = &'a [f64; 3]>,
    ) -> f64 {
        std::iter::zip(vtx2xyz0, vtx2xyz1)
            .map(|(p, q)| p.sub(q).norm())
            .fold(0., f64::max)
    }

    /// problem of `609_DefLaplacian`
    fn problem_laplacian() -> Problem {
        Problem::new(24, |t| 0.6 + 0.2 * (0.05 * t).cos())
    }

    fn new_deformer(problem: &Problem, method: Method) -> LaplacianDeformer<'_> {
        LaplacianDeformer::new(
            &problem.tri2vtx,
            &problem.vtx2xyz_ini,
            problem.vtx2isfix(),
            100.,
            method,
        )
    }

    /// The demo `609_DefLaplacian`: the method is switched every 100 frames while the top keeps moving.
    ///
    /// The initial shape is saved as an OBJ file, and the motion as a PC2 file.
    #[test]
    fn test_cylinder() -> anyhow::Result<()> {
        let problem = problem_laplacian();
        let mut vtx2xyz = problem.vtx2xyz_ini.clone();
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
            path_dir_out.join("trimesh3_laplacian_deformation__cylinder.obj"),
            &problem.tri2vtx,
            &problem.vtx2xyz_ini,
        )?;
        let mut cache = crate::io::pc2::Writer::new(
            path_dir_out.join("trimesh3_laplacian_deformation__cylinder.pc2"),
            vtx2xyz.len(),
            0.,
            1.,
        )?;
        for (i_method, method) in METHODS.into_iter().enumerate() {
            let deformer = new_deformer(&problem, method);
            let (tol, max_iter) = default_tolerance(method);
            let mut max_num_iter = 0;
            for i in 0..NUM_FRAME_PER_METHOD {
                let i_frame = i_method * NUM_FRAME_PER_METHOD + i;
                problem.set_constrained_position(&mut vtx2xyz, i_frame);
                let hist = deformer.deform(&mut vtx2xyz, (tol, max_iter));
                // the residual is already zero in the first frame
                let residual = hist.last().copied().unwrap_or(0.);
                assert!(residual < tol, "{method:?} {i_frame}: {residual}");
                max_num_iter = max_num_iter.max(hist.len());
                cache.write_frame(vtx2xyz.as_flattened())?;
            }
            println!("{method:?}, maximum number of iterations: {max_num_iter}");
        }
        cache.finish()
    }

    /// All the penalty methods have the same solution, and the direct constraint is exactly satisfied
    #[test]
    fn test_methods_agree() {
        let problem = problem_laplacian();
        let deformers = METHODS.map(|method| (method, new_deformer(&problem, method)));
        for i_frame in [0, 30, 60, 90] {
            let mut vtx2xyz_target = problem.vtx2xyz_ini.clone();
            problem.set_constrained_position(&mut vtx2xyz_target, i_frame);
            let mut vtx2xyz_ref: Option<Vec<[f64; 3]>> = None;
            for (method, deformer) in &deformers {
                let mut vtx2xyz = vtx2xyz_target.clone();
                let hist = deformer.deform(&mut vtx2xyz, (1.0e-10, 2000));
                assert!(hist.last().is_none_or(|r| *r < 1.0e-10), "{method:?}");
                if matches!(method, Method::Asymmetric) {
                    let constrained = |vtx2xyz: &[[f64; 3]]| -> Vec<[f64; 3]> {
                        std::iter::zip(vtx2xyz, &problem.vtx2constraint)
                            .filter(|(_, constraint)| **constraint != Constraint::Free)
                            .map(|(p, _)| *p)
                            .collect()
                    };
                    let err = max_distance(&constrained(&vtx2xyz), &constrained(&vtx2xyz_target));
                    assert!(err < 1.0e-7, "{i_frame} {method:?}: {err}");
                } else {
                    let vtx2xyz_ref = vtx2xyz_ref.get_or_insert_with(|| vtx2xyz.clone());
                    let err = max_distance(&vtx2xyz, vtx2xyz_ref.iter());
                    assert!(err < 1.0e-6, "{i_frame} {method:?}: {err}");
                }
                if i_frame == 0 {
                    let err = max_distance(&vtx2xyz, &problem.vtx2xyz_ini);
                    assert!(err < 1.0e-7, "{method:?}: {err}");
                }
            }
        }
    }

    /// The rotation should be the same as `Mat4_AffineRotationRodriguez` of delfem2
    #[test]
    fn test_handle_transform() {
        let i_frame = 40;
        let t = i_frame as f64;
        let (dy, dz) = (2. * (0.03 * t).sin(), (0.07 * t).sin());
        let sqlen = dy * dy + dz * dz;
        let tmp = 1. / (1. + 0.25 * sqlen);
        // row major
        let rot = [
            [1. - tmp * 0.5 * sqlen, -tmp * dz, tmp * dy],
            [
                tmp * dz,
                1. + tmp * 0.5 * (dy * dy - sqlen),
                tmp * 0.5 * dy * dz,
            ],
            [
                -tmp * dy,
                tmp * 0.5 * dz * dy,
                1. + tmp * 0.5 * (dz * dz - sqlen),
            ],
        ];
        let p = [0.1, 0.7, -0.15];
        let q = rot.map(|row| row.dot(&[p[0], p[1] - 0.8, p[2]]));
        let trans = [0.2 * (0.03 * t).sin(), 0.7, 0.];
        let (q1, _) = del_geo_core::mat4_col_major::transform_homogeneous(
            &handle_transform(i_frame, |_| 0.7),
            &p,
        )
        .unwrap();
        assert!(q.add(&trans).sub(&q1).norm() < 1.0e-12);
    }
}
