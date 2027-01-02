//! dynamic simulation of 2D elastic solids under large deformation on a triangle mesh.
//! This is the counterpart of `del_msh_cpu::trimesh2_solid`

use crate::linear_solver::sparse_square::{check_size, launch_merge, MergeMap};
use crate::{kernels::TRIMESH2_SOLID as MODULE, MtlVec, MtlVecMut, Queue};
use del_objc2_metal::{run, to_u32, Scratch};

/// Temporary memory. Keep it while making many matrices, because the allocation takes time
#[derive(Default)]
pub struct Workspace {
    /// blocks of the element matrices
    eblk2val: Scratch<[f32; 4]>,
}

/// Add the hessian of the elastic energy of the St.Venant-Kirchhoff material
///
/// This is the hessian in `del_msh_cpu::trimesh2_solid::add_wdwddw_stvk`. The energy and the gradient are not
/// computed here, because the rounding error of `f32` in the gradient limits the accuracy of the solution.
/// Use `del_msh_cpu::trimesh2_solid::wdw_stvk` in `f64` for them.
///
/// * `tri2vtx` - vertex indices of each triangle
/// * `vtx2xy_ini` - undeformed vertex positions
/// * `vtx2xy_def` - deformed vertex positions
/// * `lambda`, `myu` - Lamé parameters
/// * `is_spd_projection` - make the element hessian positive semi-definite
/// * `map` - map from `tri2vtx` to the blocks of the sparse matrix
/// * `idx2val`, `row2val` - off-diagonal and diagonal blocks (column-major)
#[allow(clippy::too_many_arguments)]
pub fn add_ddw_stvk(
    queue: &Queue,
    tri2vtx: &MtlVec<[u32; 3]>,
    vtx2xy_ini: &MtlVec<[f32; 2]>,
    vtx2xy_def: &MtlVec<[f32; 2]>,
    lambda: f32,
    myu: f32,
    is_spd_projection: bool,
    map: &MergeMap,
    idx2val: &MtlVecMut<[f32; 4]>,
    row2val: &MtlVecMut<[f32; 4]>,
    workspace: &mut Workspace,
) -> Result<(), String> {
    check_size(&[
        ("vtx2xy_ini", vtx2xy_ini.n, row2val.n),
        ("vtx2xy_def", vtx2xy_def.n, row2val.n),
    ])?;
    let num_eblk = tri2vtx.n * 9;
    // the kernel computes the index of the columns of the blocks in uint32
    to_u32(num_eblk * 2)?;
    run(queue, |l| {
        let eblk2val = workspace.eblk2val.view(l, num_eblk)?;
        l.launch(&MODULE, "tri2ddw_stvk", tri2vtx.n, |b| {
            b.arg_vec(tri2vtx);
            b.arg_vec(vtx2xy_ini);
            b.arg_vec(vtx2xy_def);
            b.arg_f32(lambda);
            b.arg_f32(myu);
            b.arg_u32(is_spd_projection as u32);
            b.arg_vec(&eblk2val);
        })?;
        launch_merge(l, map, &eblk2val, idx2val, row2val)
    })
}

#[cfg(test)]
mod tests {
    use crate::linear_solver::{cg::Workspace, sparse_square};
    use crate::test_util::*;
    use crate::{MtlVecMut, Queue};
    use del_msh_cpu::linear_solver::sparse_square::MatrixOwned;
    use del_msh_cpu::{trimesh2, trimesh2_solid, vtx2xn};

    type Matrix = MatrixOwned<[f64; 4], usize>;

    const GRAVITY: f64 = 9.8;

    /// Beam of the St.Venant-Kirchhoff material (plane strain, unit thickness). The left end is clamped at `x = 0`
    struct Beam {
        len: f64,
        /// number of the cells in the height direction
        num_cell_y: usize,
        tri2vtx: Vec<[usize; 3]>,
        vtx2xy_ini: Vec<[f64; 2]>,
        vtx2mass: Vec<f64>,
        vtx2isfix: Vec<[i32; 2]>,
        lambda: f64,
        myu: f64,
    }

    impl Beam {
        /// * `num_cell` - number of the cells in the x- and y-directions
        fn new(
            [len, height]: [f64; 2],
            num_cell: [usize; 2],
            young: f64,
            poisson: f64,
            density: f64,
        ) -> Self {
            let (tri2vtx, vtx2xy_ini) = trimesh2::rectangle(len, height, num_cell);
            let vtx2mass = trimesh2::vtx2area(&tri2vtx, &vtx2xy_ini)
                .iter()
                .map(|area| area * density)
                .collect();
            // the vertices are numbered column by column
            let vtx2isfix = (0..vtx2xy_ini.len())
                .map(|i_vtx| [(i_vtx <= num_cell[1]) as i32; 2])
                .collect();
            Self {
                len,
                num_cell_y: num_cell[1],
                tri2vtx,
                vtx2xy_ini,
                vtx2mass,
                vtx2isfix,
                lambda: young * poisson / ((1. + poisson) * (1. - 2. * poisson)),
                myu: young / (2. * (1. + poisson)),
            }
        }

        /// vertex at the center of the free end
        fn tip(&self) -> usize {
            self.vtx2xy_ini.len() - 1 - self.num_cell_y / 2
        }

        fn weight(&self) -> f64 {
            self.vtx2mass.iter().sum::<f64>() * GRAVITY
        }

        /// Incremental potential of a backward Euler step (i.e., elasticity + gravity + inertia), and its gradient
        /// where the clamped vertices are fixed
        /// * `vtx2ref` - positions after the step without any force
        fn wdw(&self, vtx2ref: &[[f64; 2]], vtx2xy: &[[f64; 2]], dt: f64) -> (f64, Vec<[f64; 2]>) {
            let (mut w, mut vtx2dw) = trimesh2_solid::wdw_stvk(
                &self.tri2vtx,
                &self.vtx2xy_ini,
                vtx2xy,
                self.lambda,
                self.myu,
            );
            for (i_vtx, mass) in self.vtx2mass.iter().enumerate() {
                w += mass * GRAVITY * vtx2xy[i_vtx][1];
                vtx2dw[i_vtx][1] += mass * GRAVITY;
                let coeff = mass / (dt * dt);
                for i_dim in 0..2 {
                    let d = vtx2xy[i_vtx][i_dim] - vtx2ref[i_vtx][i_dim];
                    w += 0.5 * coeff * d * d;
                    vtx2dw[i_vtx][i_dim] += coeff * d;
                }
            }
            vtx2xn::set_fixed(&mut vtx2dw, &self.vtx2isfix);
            (w, vtx2dw)
        }

        /// Positive definite approximation of the hessian of the energy in [`Self::wdw`].
        /// This is used only to check the matrix made by the GPU
        fn ddw(&self, vtx2xy: &[[f64; 2]], dt: f64) -> Matrix {
            let num_vtx = vtx2xy.len();
            let (vtx2idx_offset, idx2vtx) =
                del_msh_cpu::vtx2vtx::from_uniform_mesh(&self.tri2vtx, num_vtx, false);
            let mut ddw = Matrix::from_vtx2vtx(&vtx2idx_offset, &idx2vtx);
            trimesh2_solid::add_wdwddw_stvk(
                &self.tri2vtx,
                &self.vtx2xy_ini,
                vtx2xy,
                self.lambda,
                self.myu,
                true,
                &mut vec![[0.; 2]; num_vtx],
                &mut ddw,
            );
            for (val, mass) in ddw.row2val.iter_mut().zip(&self.vtx2mass) {
                (0..2).for_each(|i_dim| val[i_dim * 3] += mass / (dt * dt));
            }
            // the magnitude is similar to the other diagonal components
            ddw.set_fixed(self.myu, &self.vtx2isfix);
            ddw
        }

        fn assert_not_inverted(&self, vtx2xy: &[[f64; 2]]) {
            for i_tri in 0..self.tri2vtx.len() {
                let area = trimesh2::area_of_a_triangle(&self.tri2vtx, vtx2xy, i_tri);
                assert!(area > 0., "triangle {i_tri} is inverted");
            }
        }
    }

    /// The matrix is made and solved on the GPU
    struct Solver {
        queue: del_objc2_metal::objc2::rc::Retained<Queue>,
        tri2vtx: MtlVecMut<[u32; 3]>,
        vtx2xy_ini: MtlVecMut<[f32; 2]>,
        vtx2mass: MtlVecMut<f32>,
        vtx2isfix: MtlVecMut<[i32; 2]>,
        map: sparse_square::MergeMap,
        mat: Mat<2, 4>,
        workspace: super::Workspace,
        workspace_cg: Workspace,
        stats: Stats,
    }

    impl Solver {
        fn new(beam: &Beam) -> Self {
            let queue = crate::create_command_queue().unwrap();
            let num_vtx = beam.vtx2xy_ini.len();
            let (vtx2idx_offset, idx2vtx) =
                del_msh_cpu::vtx2vtx::from_uniform_mesh(&beam.tri2vtx, num_vtx, false);
            let mat = Matrix::from_vtx2vtx(&vtx2idx_offset, &idx2vtx);
            let vtx2mass: Vec<_> = beam.vtx2mass.iter().map(|&v| v as f32).collect();
            Self {
                tri2vtx: gpu(&queue, &to_u32(&beam.tri2vtx)),
                vtx2xy_ini: gpu(&queue, &to_f32(&beam.vtx2xy_ini)),
                vtx2mass: gpu(&queue, &vtx2mass),
                vtx2isfix: gpu(&queue, &beam.vtx2isfix),
                map: merge_map_from_cpu(&queue, &beam.tri2vtx, &mat),
                mat: Mat::from_cpu(&queue, &mat),
                workspace: Default::default(),
                workspace_cg: Default::default(),
                stats: Default::default(),
                queue,
            }
        }

        /// make the same matrix as `Beam::ddw`
        fn set_matrix(&mut self, beam: &Beam, vtx2xy: &[[f64; 2]], dt: f64) {
            let (queue, mat) = (&self.queue, &self.mat);
            sparse_square::set_zero(queue, &mat.idx2val, &mat.row2val).unwrap();
            super::add_ddw_stvk(
                queue,
                &self.tri2vtx,
                &self.vtx2xy_ini,
                &gpu(queue, &to_f32(vtx2xy)),
                beam.lambda as f32,
                beam.myu as f32,
                true,
                &self.map,
                &mat.idx2val,
                &mat.row2val,
                &mut self.workspace,
            )
            .unwrap();
            let coeff = (1. / (dt * dt)) as f32;
            sparse_square::add_diagonal(queue, coeff, &self.vtx2mass, &mat.row2val).unwrap();
            sparse_square::set_fixed(
                queue,
                beam.myu as f32,
                &self.vtx2isfix,
                &mat.row2idx_offset,
                &mat.idx2col,
                &mat.idx2val,
                &mat.row2val,
            )
            .unwrap();
        }

        /// Solve `[A]{x} = {rhs}` for the current matrix, and compare the matrix and the solution with the CPU version
        /// * `mat_cpu` - the matrix made by the CPU. This is used only for the comparison
        fn solve(&mut self, rhs: &[[f64; 2]], mat_cpu: &Matrix) -> Vec<[f64; 2]> {
            // the difference comes from rounding the positions to `f32`. The CPU version in `f32` has the same one (2e-5)
            assert_close_mat(&self.mat, mat_cpu, 4.0e-5);
            let (workspace, stats) = (&mut self.workspace_cg, &mut self.stats);
            solve_and_compare(&self.queue, &self.mat, mat_cpu, rhs, workspace, stats)
        }
    }

    #[test]
    fn test_add_ddw_stvk() {
        let queue = crate::create_command_queue().unwrap();
        let (mut tri2vtx, vtx2xy_ini) = trimesh2::rectangle(1., 0.7, [20, 13]);
        // the hessian is independent of the orientation of the triangles
        tri2vtx.iter_mut().step_by(3).for_each(|tri| tri.swap(1, 2));
        let num_vtx = vtx2xy_ini.len();
        let (vtx2idx_offset, idx2vtx) =
            del_msh_cpu::vtx2vtx::from_uniform_mesh(&tri2vtx, num_vtx, false);
        let (lambda, myu) = (1.3, 0.8);
        let noise = random(num_vtx * 2, 0);
        let mut workspace = super::Workspace::default();
        // compression, tension, tension only in a direction, large random deformation, and no deformation
        for (scale, magnitude) in [
            ([0.7, 0.6], 0.005),
            ([1.3, 1.4], 0.005),
            ([1.3, 0.7], 0.005),
            ([1., 1.], 0.05),
            ([1., 1.], 0.),
        ] {
            let vtx2xy_def: Vec<[f64; 2]> = std::iter::zip(&vtx2xy_ini, noise.as_chunks::<2>().0)
                .map(|(p, d)| {
                    let q = [0, 1].map(|i| p[i] * scale[i] + magnitude * d[i] as f64);
                    // rotation
                    [0.8 * q[0] - 0.6 * q[1], 0.6 * q[0] + 0.8 * q[1]]
                })
                .collect();
            for is_spd_projection in [false, true] {
                let mut mat = Matrix::from_vtx2vtx(&vtx2idx_offset, &idx2vtx);
                let d_mat = Mat::<2, 4>::from_cpu(&queue, &mat);
                trimesh2_solid::add_wdwddw_stvk(
                    &tri2vtx,
                    &vtx2xy_ini,
                    &vtx2xy_def,
                    lambda,
                    myu,
                    is_spd_projection,
                    &mut vec![[0.; 2]; num_vtx],
                    &mut mat,
                );
                super::add_ddw_stvk(
                    &queue,
                    &gpu(&queue, &to_u32(&tri2vtx)),
                    &gpu(&queue, &to_f32(&vtx2xy_ini)),
                    &gpu(&queue, &to_f32(&vtx2xy_def)),
                    lambda as f32,
                    myu as f32,
                    is_spd_projection,
                    &merge_map_from_cpu(&queue, &tri2vtx, &mat),
                    &d_mat.idx2val,
                    &d_mat.row2val,
                    &mut workspace,
                )
                .unwrap();
                assert_close_mat(&d_mat, &mat, 1.0e-5);
            }
        }
    }

    /// A soft horizontal beam starts to swing under the gravity.
    /// All the matrices in the Newton's method are made and solved on the GPU.
    /// The energy and the gradient are computed by the CPU in `f64`
    #[test]
    fn test_cantilever() {
        let beam = Beam::new([1., 0.1], [60, 4], 2.0e6, 0.3, 1000.);
        let (dt, num_step) = (0.02, 45);
        let tol_residual = 1.0e-4 * beam.weight();
        let mut vtx2xy = beam.vtx2xy_ini.clone();
        let mut vtx2velo = vec![[0.; 2]; vtx2xy.len()];
        let mut solver = Solver::new(&beam);
        let mut step2tip = vec![];
        for _i_step in 0..num_step {
            let vtx2xy_start = vtx2xy.clone();
            let mut vtx2ref = vtx2xy.clone();
            vtx2xn::add_scaled_vector(&mut vtx2ref, dt, &vtx2velo);
            vtx2xy = newton(
                &vtx2xy_start,
                tol_residual,
                |vtx2xy| Some(beam.wdw(&vtx2ref, vtx2xy, dt)),
                |vtx2xy, rhs| {
                    solver.set_matrix(&beam, vtx2xy, dt);
                    solver.solve(rhs, &beam.ddw(vtx2xy, dt))
                },
            );
            vtx2velo = diff(&vtx2xy, &vtx2xy_start)
                .iter()
                .map(|v| v.map(|v| v / dt))
                .collect();
            beam.assert_not_inverted(&vtx2xy);
            step2tip.push(vtx2xy[beam.tip()][1] - beam.vtx2xy_ini[beam.tip()][1]);
        }
        let stats = solver.stats;
        println!("{} vtx, {stats:?}", vtx2xy.len());
        assert!(stats.num_solve >= num_step);
        // The residual is larger than the tolerance of the solver, because the rounding error of `f32` accumulates
        // in the iterations. The CPU version in `f32` has the same problem.
        // This is accurate enough for the direction of the Newton's method
        assert!(stats.residual < 1.0e-2);
        assert!(stats.error < 1.0e-2);

        // the clamped end does not move
        for (i_vtx, _) in std::iter::zip(0.., &beam.vtx2isfix).filter(|(_, isfix)| isfix[0] != 0) {
            assert_eq!(vtx2xy[i_vtx], beam.vtx2xy_ini[i_vtx]);
        }
        // the beam bends largely, and swings back
        let (step_low, y_low) = step2tip
            .iter()
            .copied()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let y_end = *step2tip.last().unwrap();
        println!("lowest tip: {y_low} at step {step_low}, at the end: {y_end}");
        assert!(y_low < -0.5 * beam.len);
        assert!(y_end > y_low + 0.1 * beam.len);
    }
}
