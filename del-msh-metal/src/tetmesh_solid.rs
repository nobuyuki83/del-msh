//! elastic solids under large deformation on a tetrahedral mesh.
//! This is the counterpart of `del_msh_cpu::tetmesh_solid`

use crate::linear_solver::sparse_square::{check_size, launch_merge, MergeMap};
use crate::{kernels::TETMESH_SOLID as MODULE, MtlVec, MtlVecMut, Queue};
use del_objc2_metal::{run, to_u32, Scratch};

/// Temporary memory. Keep it while making many matrices, because the allocation takes time
#[derive(Default)]
pub struct Workspace {
    /// blocks of the element matrices
    eblk2val: Scratch<[f32; 9]>,
    is_inverted: Scratch<u32>,
}

/// Add the hessian of the elastic energy of the St.Venant-Kirchhoff material
///
/// This is the hessian in `del_msh_cpu::tetmesh_solid::add_wdwddw_stvk`. The energy and the gradient are not
/// computed here, because the rounding error of `f32` in the gradient limits the accuracy of the solution.
/// Use `del_msh_cpu::tetmesh_solid::wdw_stvk` in `f64` for them.
///
/// * `tet2vtx` - vertex indices of each tetrahedron. The undeformed volume needs to be positive
/// * `vtx2xyz_ini` - undeformed vertex positions
/// * `vtx2xyz_def` - deformed vertex positions
/// * `lambda`, `myu` - Lamé parameters
/// * `is_spd_projection` - make the element hessian positive semi-definite
/// * `map` - map from `tet2vtx` to the blocks of the sparse matrix
/// * `idx2val`, `row2val` - off-diagonal and diagonal blocks (column-major)
#[allow(clippy::too_many_arguments)]
pub fn add_ddw_stvk(
    queue: &Queue,
    tet2vtx: &MtlVec<[u32; 4]>,
    vtx2xyz_ini: &MtlVec<[f32; 3]>,
    vtx2xyz_def: &MtlVec<[f32; 3]>,
    lambda: f32,
    myu: f32,
    is_spd_projection: bool,
    map: &MergeMap,
    idx2val: &MtlVecMut<[f32; 9]>,
    row2val: &MtlVecMut<[f32; 9]>,
    workspace: &mut Workspace,
) -> Result<(), String> {
    add_ddw(
        queue,
        "tet2ddw_stvk",
        tet2vtx,
        vtx2xyz_ini,
        vtx2xyz_def,
        lambda,
        myu,
        is_spd_projection,
        map,
        idx2val,
        row2val,
        workspace,
    )
}

/// Add the hessian of the elastic energy of the compressible Neo-Hookean material
///
/// This is the hessian in `del_msh_cpu::tetmesh_solid::add_wdwddw_neohookean`.
/// Use `del_msh_cpu::tetmesh_solid::wdw_neohookean` for the energy and the gradient.
/// The arguments are the same as [`add_ddw_stvk`].
///
/// An error is returned if a tetrahedron is degenerate or inverted. The matrix is not correct in that case
#[allow(clippy::too_many_arguments)]
pub fn add_ddw_neohookean(
    queue: &Queue,
    tet2vtx: &MtlVec<[u32; 4]>,
    vtx2xyz_ini: &MtlVec<[f32; 3]>,
    vtx2xyz_def: &MtlVec<[f32; 3]>,
    lambda: f32,
    myu: f32,
    is_spd_projection: bool,
    map: &MergeMap,
    idx2val: &MtlVecMut<[f32; 9]>,
    row2val: &MtlVecMut<[f32; 9]>,
    workspace: &mut Workspace,
) -> Result<(), String> {
    add_ddw(
        queue,
        "tet2ddw_neohookean",
        tet2vtx,
        vtx2xyz_ini,
        vtx2xyz_def,
        lambda,
        myu,
        is_spd_projection,
        map,
        idx2val,
        row2val,
        workspace,
    )
}

#[allow(clippy::too_many_arguments)]
fn add_ddw(
    queue: &Queue,
    kernel: &'static str,
    tet2vtx: &MtlVec<[u32; 4]>,
    vtx2xyz_ini: &MtlVec<[f32; 3]>,
    vtx2xyz_def: &MtlVec<[f32; 3]>,
    lambda: f32,
    myu: f32,
    is_spd_projection: bool,
    map: &MergeMap,
    idx2val: &MtlVecMut<[f32; 9]>,
    row2val: &MtlVecMut<[f32; 9]>,
    workspace: &mut Workspace,
) -> Result<(), String> {
    check_size(&[
        ("vtx2xyz_ini", vtx2xyz_ini.n, row2val.n),
        ("vtx2xyz_def", vtx2xyz_def.n, row2val.n),
    ])?;
    let num_eblk = tet2vtx.n * 16;
    // the kernel computes the index of the columns of the blocks in uint32
    to_u32(num_eblk * 3)?;
    run(queue, |l| {
        let eblk2val = workspace.eblk2val.view(l, num_eblk)?;
        let is_inverted = workspace.is_inverted.view(l, 1)?;
        is_inverted.fill(l, 0)?;
        l.launch(&MODULE, kernel, tet2vtx.n, |b| {
            b.arg_vec(tet2vtx);
            b.arg_vec(vtx2xyz_ini);
            b.arg_vec(vtx2xyz_def);
            b.arg_f32(lambda);
            b.arg_f32(myu);
            b.arg_u32(is_spd_projection as u32);
            b.arg_vec(&eblk2val);
            b.arg_vec(&is_inverted);
        })?;
        launch_merge(l, map, &eblk2val, idx2val, row2val)?;
        l.synchronize()?;
        // the kernels are finished
        if unsafe { is_inverted.as_slice()? }[0] != 0 {
            return Err("a tetrahedron is degenerate or inverted".to_string());
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use crate::linear_solver::{cg::Workspace, sparse_square};
    use crate::test_util::*;
    use crate::{MtlVec, MtlVecMut, Queue};
    use del_msh_cpu::linear_solver::sparse_square::MatrixOwned;
    use del_msh_cpu::{tetmesh_solid, vtx2xn};

    type Matrix = MatrixOwned<[f64; 9], usize>;

    const GRAVITY: f64 = 9.8;

    /// Divide a box into cubic cells and each cell into six tetrahedra that share the diagonal
    fn tetmesh_box(size: [f64; 3], num_cell: [usize; 3]) -> (Vec<[usize; 4]>, Vec<[f64; 3]>) {
        let [nx, ny, nz] = num_cell;
        let mut vtx2xyz = vec![];
        let mut tet2vtx = vec![];
        let stride = [(ny + 1) * (nz + 1), nz + 1, 1];
        for i_vtx in 0..(nx + 1) * stride[0] {
            let i = [
                i_vtx / stride[0],
                i_vtx / stride[1] % (ny + 1),
                i_vtx % (nz + 1),
            ];
            vtx2xyz.push([0, 1, 2].map(|k| size[k] * i[k] as f64 / num_cell[k] as f64));
            if (0..3).any(|k| i[k] == num_cell[k]) {
                continue;
            }
            for k in 0..3 {
                let [a, b, c] = [0, 1, 2].map(|d| stride[(k + d) % 3]);
                let opposite = i_vtx + a + b + c;
                tet2vtx.push([i_vtx, i_vtx + a, i_vtx + a + b, opposite]);
                tet2vtx.push([i_vtx, i_vtx + a + b, i_vtx + b, opposite]);
            }
        }
        (tet2vtx, vtx2xyz)
    }

    fn volume(node2vtx: &[usize; 4], vtx2xyz: &[[f64; 3]]) -> f64 {
        let [a, b, c] = [1, 2, 3].map(|i_node| {
            [0, 1, 2].map(|k| vtx2xyz[node2vtx[i_node]][k] - vtx2xyz[node2vtx[0]][k])
        });
        let bc = [0, 1, 2].map(|k| {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            b[i] * c[j] - b[j] * c[i]
        });
        (a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2]) / 6.
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Material {
        StVenantKirchhoff,
        NeoHookean,
    }

    impl Material {
        /// energy and gradient. `None` if a tetrahedron of the Neo-Hookean material is inverted
        fn wdw(
            &self,
            tet2vtx: &[[usize; 4]],
            vtx2xyz_ini: &[[f64; 3]],
            vtx2xyz_def: &[[f64; 3]],
            lambda: f64,
            myu: f64,
        ) -> Option<(f64, Vec<[f64; 3]>)> {
            let (ini, def) = (vtx2xyz_ini, vtx2xyz_def);
            match self {
                Material::StVenantKirchhoff => {
                    Some(tetmesh_solid::wdw_stvk(tet2vtx, ini, def, lambda, myu))
                }
                Material::NeoHookean => {
                    tetmesh_solid::wdw_neohookean(tet2vtx, ini, def, lambda, myu)
                }
            }
        }

        /// the hessian is added to `ddw`. `None` if a tetrahedron of the Neo-Hookean material is inverted
        #[allow(clippy::too_many_arguments)]
        fn add_wdwddw(
            &self,
            tet2vtx: &[[usize; 4]],
            vtx2xyz_ini: &[[f64; 3]],
            vtx2xyz_def: &[[f64; 3]],
            lambda: f64,
            myu: f64,
            is_spd_projection: bool,
            vtx2dw: &mut [[f64; 3]],
            ddw: &mut Matrix,
        ) -> Option<f64> {
            let (ini, def, is_spd) = (vtx2xyz_ini, vtx2xyz_def, is_spd_projection);
            match self {
                Material::StVenantKirchhoff => Some(tetmesh_solid::add_wdwddw_stvk(
                    tet2vtx, ini, def, lambda, myu, is_spd, vtx2dw, ddw,
                )),
                Material::NeoHookean => tetmesh_solid::add_wdwddw_neohookean(
                    tet2vtx, ini, def, lambda, myu, is_spd, vtx2dw, ddw,
                ),
            }
        }

        /// function to make the hessian on the GPU
        #[allow(clippy::type_complexity)]
        fn add_ddw(
            &self,
        ) -> fn(
            &Queue,
            &MtlVec<[u32; 4]>,
            &MtlVec<[f32; 3]>,
            &MtlVec<[f32; 3]>,
            f32,
            f32,
            bool,
            &sparse_square::MergeMap,
            &MtlVecMut<[f32; 9]>,
            &MtlVecMut<[f32; 9]>,
            &mut super::Workspace,
        ) -> Result<(), String> {
            match self {
                Material::StVenantKirchhoff => super::add_ddw_stvk,
                Material::NeoHookean => super::add_ddw_neohookean,
            }
        }
    }

    /// Elastic beam. The end at `x = 0` is clamped. The gravity is in the -z direction
    struct Beam {
        material: Material,
        len: f64,
        tet2vtx: Vec<[usize; 4]>,
        vtx2xyz_ini: Vec<[f64; 3]>,
        vtx2mass: Vec<f64>,
        vtx2isfix: Vec<[i32; 3]>,
        lambda: f64,
        myu: f64,
        /// diagonal component of the fixed vertices. The magnitude is similar to the others
        val_dia: f64,
    }

    impl Beam {
        /// * `num_cell` - number of the cells in the x-, y- and z-directions
        fn new(
            material: Material,
            size: [f64; 3],
            num_cell: [usize; 3],
            young: f64,
            poisson: f64,
            density: f64,
        ) -> Self {
            let (tet2vtx, vtx2xyz_ini) = tetmesh_box(size, num_cell);
            let mut vtx2mass = vec![0.; vtx2xyz_ini.len()];
            for node2vtx in &tet2vtx {
                let mass = volume(node2vtx, &vtx2xyz_ini) * density;
                node2vtx
                    .iter()
                    .for_each(|&i_vtx| vtx2mass[i_vtx] += 0.25 * mass);
            }
            let myu = young / (2. * (1. + poisson));
            let vtx2isfix = vtx2xyz_ini.iter().map(|p| [(p[0] == 0.) as i32; 3]);
            Self {
                material,
                len: size[0],
                vtx2isfix: vtx2isfix.collect(),
                tet2vtx,
                vtx2xyz_ini,
                vtx2mass,
                lambda: young * poisson / ((1. + poisson) * (1. - 2. * poisson)),
                myu,
                val_dia: myu * size[2],
            }
        }

        fn weight(&self) -> f64 {
            self.vtx2mass.iter().sum::<f64>() * GRAVITY
        }

        /// Incremental potential of a backward Euler step (i.e., elasticity + gravity + inertia), and its gradient
        /// where the clamped vertices are fixed
        /// * `vtx2ref` - positions after the step without any force
        fn wdw(
            &self,
            vtx2ref: &[[f64; 3]],
            vtx2xyz: &[[f64; 3]],
            dt: f64,
        ) -> Option<(f64, Vec<[f64; 3]>)> {
            let (mut w, mut vtx2dw) = self.material.wdw(
                &self.tet2vtx,
                &self.vtx2xyz_ini,
                vtx2xyz,
                self.lambda,
                self.myu,
            )?;
            for (i_vtx, mass) in self.vtx2mass.iter().enumerate() {
                w += mass * GRAVITY * vtx2xyz[i_vtx][2];
                vtx2dw[i_vtx][2] += mass * GRAVITY;
                let coeff = mass / (dt * dt);
                for i_dim in 0..3 {
                    let d = vtx2xyz[i_vtx][i_dim] - vtx2ref[i_vtx][i_dim];
                    w += 0.5 * coeff * d * d;
                    vtx2dw[i_vtx][i_dim] += coeff * d;
                }
            }
            vtx2xn::set_fixed(&mut vtx2dw, &self.vtx2isfix);
            Some((w, vtx2dw))
        }

        /// Positive definite approximation of the hessian of the energy in [`Self::wdw`].
        /// This is used only to check the matrix made by the GPU
        fn ddw(&self, vtx2xyz: &[[f64; 3]], dt: f64) -> Matrix {
            let num_vtx = vtx2xyz.len();
            let (vtx2idx_offset, idx2vtx) =
                del_msh_cpu::vtx2vtx::from_uniform_mesh(&self.tet2vtx, num_vtx, false);
            let mut ddw = Matrix::from_vtx2vtx(&vtx2idx_offset, &idx2vtx);
            self.material
                .add_wdwddw(
                    &self.tet2vtx,
                    &self.vtx2xyz_ini,
                    vtx2xyz,
                    self.lambda,
                    self.myu,
                    true,
                    &mut vec![[0.; 3]; num_vtx],
                    &mut ddw,
                )
                .unwrap();
            for (val, mass) in ddw.row2val.iter_mut().zip(&self.vtx2mass) {
                (0..3).for_each(|i_dim| val[i_dim * 4] += mass / (dt * dt));
            }
            ddw.set_fixed(self.val_dia, &self.vtx2isfix);
            ddw
        }

        fn assert_not_inverted(&self, vtx2xyz: &[[f64; 3]]) {
            for (i_tet, node2vtx) in self.tet2vtx.iter().enumerate() {
                assert!(
                    volume(node2vtx, vtx2xyz) > 0.,
                    "tetrahedron {i_tet} is inverted"
                );
            }
        }

        /// average displacement of the free end in the direction of the gravity
        fn tip_displacement(&self, vtx2xyz: &[[f64; 3]]) -> f64 {
            let tips: Vec<_> = (0..vtx2xyz.len())
                .filter(|&i_vtx| self.vtx2xyz_ini[i_vtx][0] == self.len)
                .map(|i_vtx| vtx2xyz[i_vtx][2] - self.vtx2xyz_ini[i_vtx][2])
                .collect();
            tips.iter().sum::<f64>() / tips.len() as f64
        }
    }

    /// The matrix is made and solved on the GPU
    struct Solver {
        queue: del_objc2_metal::objc2::rc::Retained<Queue>,
        tet2vtx: MtlVecMut<[u32; 4]>,
        vtx2xyz_ini: MtlVecMut<[f32; 3]>,
        vtx2mass: MtlVecMut<f32>,
        vtx2isfix: MtlVecMut<[i32; 3]>,
        map: sparse_square::MergeMap,
        mat: Mat<3, 9>,
        workspace: super::Workspace,
        workspace_cg: Workspace,
        stats: Stats,
    }

    impl Solver {
        fn new(beam: &Beam) -> Self {
            let queue = crate::create_command_queue().unwrap();
            let num_vtx = beam.vtx2xyz_ini.len();
            let (vtx2idx_offset, idx2vtx) =
                del_msh_cpu::vtx2vtx::from_uniform_mesh(&beam.tet2vtx, num_vtx, false);
            let mat = Matrix::from_vtx2vtx(&vtx2idx_offset, &idx2vtx);
            let vtx2mass: Vec<_> = beam.vtx2mass.iter().map(|&v| v as f32).collect();
            Self {
                tet2vtx: gpu(&queue, &to_u32(&beam.tet2vtx)),
                vtx2xyz_ini: gpu(&queue, &to_f32(&beam.vtx2xyz_ini)),
                vtx2mass: gpu(&queue, &vtx2mass),
                vtx2isfix: gpu(&queue, &beam.vtx2isfix),
                map: merge_map_from_cpu(&queue, &beam.tet2vtx, &mat),
                mat: Mat::from_cpu(&queue, &mat),
                workspace: Default::default(),
                workspace_cg: Default::default(),
                stats: Default::default(),
                queue,
            }
        }

        /// make the same matrix as `Beam::ddw`
        fn set_matrix(&mut self, beam: &Beam, vtx2xyz: &[[f64; 3]], dt: f64) {
            let (queue, mat) = (&self.queue, &self.mat);
            sparse_square::set_zero(queue, &mat.idx2val, &mat.row2val).unwrap();
            beam.material.add_ddw()(
                queue,
                &self.tet2vtx,
                &self.vtx2xyz_ini,
                &gpu(queue, &to_f32(vtx2xyz)),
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
                beam.val_dia as f32,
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
        fn solve(&mut self, rhs: &[[f64; 3]], mat_cpu: &Matrix) -> Vec<[f64; 3]> {
            // the difference comes from rounding the positions to `f32`. The CPU version in `f32` has the same one (2e-5)
            assert_close_mat(&self.mat, mat_cpu, 4.0e-5);
            let (workspace, stats) = (&mut self.workspace_cg, &mut self.stats);
            solve_and_compare(&self.queue, &self.mat, mat_cpu, rhs, workspace, stats)
        }
    }

    #[test]
    fn test_add_ddw_stvk() {
        compare_with_cpu(Material::StVenantKirchhoff, 1.0e-5);
    }

    #[test]
    fn test_add_ddw_neohookean() {
        compare_with_cpu(Material::NeoHookean, 1.0e-5);
    }

    /// * `tol` - tolerance of the matrix relative to the maximum component
    fn compare_with_cpu(material: Material, tol: f32) {
        let queue = crate::create_command_queue().unwrap();
        let (tet2vtx, vtx2xyz_ini) = tetmesh_box([1., 0.7, 0.6], [9, 6, 5]);
        let num_vtx = vtx2xyz_ini.len();
        let (vtx2idx_offset, idx2vtx) =
            del_msh_cpu::vtx2vtx::from_uniform_mesh(&tet2vtx, num_vtx, false);
        let (lambda, myu) = (1.3, 0.8);
        let noise = random(num_vtx * 3, 0);
        let mut workspace = super::Workspace::default();
        // compression, tension, tension only in a direction, large stretch, random deformation, and no deformation
        for (scale, magnitude) in [
            ([0.7, 0.6, 0.8], 0.005),
            ([1.3, 1.4, 1.2], 0.005),
            ([1.3, 0.7, 0.8], 0.005),
            ([4., 1., 1.], 0.005),
            ([1., 1., 1.], 0.015),
            ([1., 1., 1.], 0.),
        ] {
            let vtx2xyz_def: Vec<[f64; 3]> = std::iter::zip(&vtx2xyz_ini, noise.as_chunks::<3>().0)
                .map(|(p, d)| {
                    let q = [0, 1, 2].map(|i| p[i] * scale[i] + magnitude * d[i] as f64);
                    // rotation
                    let q = [0.8 * q[0] - 0.6 * q[1], 0.6 * q[0] + 0.8 * q[1], q[2]];
                    [q[0], 0.8 * q[1] - 0.6 * q[2], 0.6 * q[1] + 0.8 * q[2]]
                })
                .collect();
            for is_spd_projection in [false, true] {
                let mut mat = Matrix::from_vtx2vtx(&vtx2idx_offset, &idx2vtx);
                let d_mat = Mat::<3, 9>::from_cpu(&queue, &mat);
                let w = material.add_wdwddw(
                    &tet2vtx,
                    &vtx2xyz_ini,
                    &vtx2xyz_def,
                    lambda,
                    myu,
                    is_spd_projection,
                    &mut vec![[0.; 3]; num_vtx],
                    &mut mat,
                );
                assert!(w.is_some());
                material.add_ddw()(
                    &queue,
                    &gpu(&queue, &to_u32(&tet2vtx)),
                    &gpu(&queue, &to_f32(&vtx2xyz_ini)),
                    &gpu(&queue, &to_f32(&vtx2xyz_def)),
                    lambda as f32,
                    myu as f32,
                    is_spd_projection,
                    &merge_map_from_cpu(&queue, &tet2vtx, &mat),
                    &d_mat.idx2val,
                    &d_mat.row2val,
                    &mut workspace,
                )
                .unwrap();
                assert_close_mat(&d_mat, &mat, tol);
            }
        }
    }

    /// the Neo-Hookean material is not defined for an inverted tetrahedron
    #[test]
    fn test_inverted_neohookean() {
        let beam = Beam::new(
            Material::NeoHookean,
            [1., 0.1, 0.1],
            [20, 2, 2],
            1.0e6,
            0.3,
            1000.,
        );
        let solver = Solver::new(&beam);
        let mut workspace = super::Workspace::default();
        let mut add_ddw = |vtx2xyz: &[[f64; 3]]| {
            super::add_ddw_neohookean(
                &solver.queue,
                &solver.tet2vtx,
                &solver.vtx2xyz_ini,
                &gpu(&solver.queue, &to_f32(vtx2xyz)),
                beam.lambda as f32,
                beam.myu as f32,
                true,
                &solver.map,
                &solver.mat.idx2val,
                &solver.mat.row2val,
                &mut workspace,
            )
        };
        let mut vtx2xyz = beam.vtx2xyz_ini.clone();
        assert!(add_ddw(&vtx2xyz).is_ok());
        vtx2xyz[0][0] += 0.2;
        assert!(add_ddw(&vtx2xyz).is_err());
        // the error does not remain
        assert!(add_ddw(&beam.vtx2xyz_ini).is_ok());
    }

    #[test]
    fn test_cantilever_stvk() {
        cantilever(Material::StVenantKirchhoff);
    }

    #[test]
    fn test_cantilever_neohookean() {
        cantilever(Material::NeoHookean);
    }

    /// A soft horizontal beam starts to swing under the gravity.
    /// All the matrices in the Newton's method are made and solved on the GPU.
    /// The energy and the gradient are computed by the CPU in `f64`
    fn cantilever(material: Material) {
        let beam = Beam::new(material, [1., 0.1, 0.1], [20, 2, 2], 1.0e6, 0.3, 1000.);
        let (dt, num_step) = (0.02, 45);
        let tol_residual = 1.0e-4 * beam.weight();
        let mut vtx2xyz = beam.vtx2xyz_ini.clone();
        let mut vtx2velo = vec![[0.; 3]; vtx2xyz.len()];
        let mut solver = Solver::new(&beam);
        let mut step2tip = vec![];
        for _i_step in 0..num_step {
            let vtx2xyz_start = vtx2xyz.clone();
            let mut vtx2ref = vtx2xyz.clone();
            vtx2xn::add_scaled_vector(&mut vtx2ref, dt, &vtx2velo);
            vtx2xyz = newton(
                &vtx2xyz_start,
                tol_residual,
                |vtx2xyz| beam.wdw(&vtx2ref, vtx2xyz, dt),
                |vtx2xyz, rhs| {
                    solver.set_matrix(&beam, vtx2xyz, dt);
                    solver.solve(rhs, &beam.ddw(vtx2xyz, dt))
                },
            );
            vtx2velo = diff(&vtx2xyz, &vtx2xyz_start)
                .iter()
                .map(|v| v.map(|v| v / dt))
                .collect();
            beam.assert_not_inverted(&vtx2xyz);
            step2tip.push(beam.tip_displacement(&vtx2xyz));
        }
        let stats = solver.stats;
        println!("{material:?}, {} vtx, {stats:?}", vtx2xyz.len());
        assert!(stats.num_solve >= num_step);
        // The residual is larger than the tolerance of the solver, because the rounding error of `f32` accumulates
        // in the iterations. The CPU version in `f32` has the same problem.
        // This is accurate enough for the direction of the Newton's method
        assert!(stats.residual < 1.0e-2);
        assert!(stats.error < 1.0e-2);

        // the clamped end does not move
        for (i_vtx, _) in std::iter::zip(0.., &beam.vtx2isfix).filter(|(_, isfix)| isfix[0] != 0) {
            assert_eq!(vtx2xyz[i_vtx], beam.vtx2xyz_ini[i_vtx]);
        }
        // the beam bends largely, and swings back
        let (step_low, z_low) = step2tip
            .iter()
            .copied()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let z_end = *step2tip.last().unwrap();
        println!("{material:?}, lowest tip: {z_low} at step {step_low}, at the end: {z_end}");
        assert!(z_low < -0.5 * beam.len);
        assert!(z_end > z_low + 0.1 * beam.len);
    }
}
