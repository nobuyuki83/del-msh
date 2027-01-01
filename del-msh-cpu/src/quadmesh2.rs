//! methods for 2D quad mesh

use crate::linear_solver::sparse_square::MatrixOwned;
use del_geo_core::eqn_elastoplastic::{Material, PlasticState};

/// global stiffness matrix of the static linear elastic solid in the plane strain condition
///
/// No boundary condition is applied. The stiffness is per unit thickness.
///
/// * `quad2vtx` - vertex indices of each quad (counter-clockwise)
/// * `vtx2xy` - undeformed vertex positions
/// * `lambda`, `myu` - Lamé parameters
/// * `i_gauss_degree` - index of the Gaussian quadrature (`i_gauss_degree + 1` points in each axis).
///   Use 1 or larger because the 1-point quadrature has hourglass modes
pub fn stiffness_matrix_solidlinear<Real>(
    quad2vtx: &[[usize; 4]],
    vtx2xy: &[[Real; 2]],
    lambda: Real,
    myu: Real,
    i_gauss_degree: usize,
) -> MatrixOwned<[Real; 4], usize>
where
    Real: num_traits::Float + 'static,
    del_geo_core::quadrature_line::Quad<Real>: del_geo_core::quadrature_line::QuadratureLine<Real>,
{
    let (vtx2idx, idx2vtx) = crate::vtx2vtx::from_uniform_mesh(quad2vtx, vtx2xy.len(), false);
    let mut mat = MatrixOwned::<[Real; 4], usize>::from_vtx2vtx(&vtx2idx, &idx2vtx);
    let mut col2idx = Vec::<usize>::new();
    for node2vtx in quad2vtx {
        let node2xy = node2vtx.map(|i_vtx| vtx2xy[i_vtx]);
        let emat = del_geo_core::quad2::ddw_solidlinear(&node2xy, lambda, myu, i_gauss_degree);
        mat.merge(&emat, node2vtx, &mut col2idx);
    }
    mat
}

/// incremental potential of the elasto-plastic solid in the plane strain condition
///
/// The elasticity is the quadratic energy of the Hencky strain and the plasticity is the von Mises
/// model with the linear isotropic hardening (see [`del_geo_core::eqn_elastoplastic`]).
/// No boundary condition is applied. The values are per unit thickness.
///
/// During the Newton iterations of a step, `quad2state` should be the one at the beginning of
/// the step. Replace it with the returned one after the convergence.
///
/// * `quad2vtx` - vertex indices of each quad (counter-clockwise)
/// * `vtx2xy_ini` - undeformed vertex positions
/// * `vtx2xy_def` - deformed vertex positions at the end of the step
/// * `quad2state` - history variables of the 2x2 quadrature points at the beginning of the step
/// * `material` - material parameters
/// * `ddw` - (output) hessian w.r.t. `vtx2xy_def`, i.e., consistent tangent stiffness matrix.
///   The sparsity pattern should be set in advance
///
/// # Return
/// `None` if an element is inverted. Otherwise, `(w, vtx2dw, quad2state)`
/// * `w` - incremental potential (elastic energy plus the plastic work of the step)
/// * `vtx2dw` - gradient w.r.t. `vtx2xy_def`, i.e., internal force
/// * `quad2state` - history variables at the end of the step
#[allow(clippy::type_complexity)]
pub fn wdwddw_elastoplastic<Real>(
    quad2vtx: &[[usize; 4]],
    vtx2xy_ini: &[[Real; 2]],
    vtx2xy_def: &[[Real; 2]],
    quad2state: &[[PlasticState<Real>; 4]],
    material: &Material<Real>,
    ddw: &mut MatrixOwned<[Real; 4], usize>,
) -> Option<(Real, Vec<[Real; 2]>, Vec<[PlasticState<Real>; 4]>)>
where
    Real: num_traits::Float + std::fmt::Debug + 'static,
    del_geo_core::quadrature_line::Quad<Real>: del_geo_core::quadrature_line::QuadratureLine<Real>,
{
    assert_eq!(quad2vtx.len(), quad2state.len());
    assert_eq!(vtx2xy_ini.len(), vtx2xy_def.len());
    ddw.set_zero();
    let mut w = Real::zero();
    let mut vtx2dw = vec![[Real::zero(); 2]; vtx2xy_def.len()];
    let mut quad2state_new = Vec::with_capacity(quad2state.len());
    let mut col2idx = Vec::<usize>::new();
    for (node2vtx, quadrature2state) in quad2vtx.iter().zip(quad2state) {
        let (w_e, dw_e, ddw_e, quadrature2state_new) = del_geo_core::quad2::wdwddw_elastoplastic(
            &node2vtx.map(|i_vtx| vtx2xy_ini[i_vtx]),
            &node2vtx.map(|i_vtx| vtx2xy_def[i_vtx]),
            quadrature2state,
            material,
        )?;
        w = w + w_e;
        for (&i_vtx, dw) in node2vtx.iter().zip(&dw_e) {
            vtx2dw[i_vtx] = std::array::from_fn(|i| vtx2dw[i_vtx][i] + dw[i]);
        }
        ddw.merge(&ddw_e, node2vtx, &mut col2idx);
        quad2state_new.push(quadrature2state_new);
    }
    Some((w, vtx2dw, quad2state_new))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tip deflection of the cantilever beam computed by the FEM.
    /// The left end is clamped and the downward shear force is distributed on the right end.
    fn cantilever_tip_deflection(
        [len, height]: [f64; 2],
        [nx, ny]: [usize; 2],
        [lambda, myu]: [f64; 2],
        force: f64,
    ) -> f64 {
        use crate::linear_solver::sparse_ilu;
        let (quad2vtx, mut vtx2xy) = crate::quadmesh::from_grid::<f64>(nx, ny);
        for xy in vtx2xy.iter_mut() {
            *xy = [xy[0] * len / nx as f64, xy[1] * height / ny as f64];
        }
        let num_vtx = vtx2xy.len();
        let mut mat = stiffness_matrix_solidlinear(&quad2vtx, &vtx2xy, lambda, myu, 1);
        // boundary conditions
        let mut vtx2isfix = vec![[0; 2]; num_vtx];
        let mut vtx2force = vec![[0f64; 2]; num_vtx];
        for iy in 0..ny + 1 {
            vtx2isfix[iy * (nx + 1)] = [1; 2];
        }
        for iy in 0..ny {
            for i_vtx in [iy * (nx + 1) + nx, (iy + 1) * (nx + 1) + nx] {
                vtx2force[i_vtx][1] -= 0.5 * force / ny as f64;
            }
        }
        mat.set_fixed(1.0, &vtx2isfix);
        crate::vtx2xn::set_fixed(&mut vtx2force, &vtx2isfix);
        // solve the linear system
        let mut ilu = sparse_ilu::Preconditioner::<[f64; 4]>::new();
        ilu.initialize_ilu0(&mat);
        sparse_ilu::copy_value(&mut ilu, &mat);
        sparse_ilu::decompose::<f64, 2, 4>(&mut ilu).unwrap();
        let mut vtx2disp = vec![];
        let conv_ratio_tol = 1.0e-8;
        let hist = crate::linear_solver::cg::preconditioned_conjugate_gradient(
            &mut vtx2force,
            &mut vtx2disp,
            &mut vec![],
            &mut vec![],
            conv_ratio_tol,
            1000,
            &mat,
            &ilu,
        );
        assert!(hist.last().unwrap() / hist[0] < conv_ratio_tol);
        // output the deformed mesh (the displacement is not exaggerated)
        let vtx2xyz_def: Vec<[f64; 3]> = vtx2xy
            .iter()
            .zip(&vtx2disp)
            .map(|(p, u)| [p[0] + u[0], p[1] + u[1], 0.0])
            .collect();
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out).unwrap();
        crate::io::wavefront_obj::save_quad2vtx_vtx2xyz(
            path_dir_out.join(format!("quadmesh2__cantilever_bending__{nx}x{ny}.obj")),
            &quad2vtx,
            &vtx2xyz_def,
        )
        .unwrap();
        -vtx2disp[(ny / 2) * (nx + 1) + nx][1]
    }

    /// compare the bending of a cantilever with the Timoshenko beam theory
    #[test]
    fn test_cantilever_bending() {
        let (len, height) = (10.0, 1.0);
        let (young, poisson) = (1000.0, 0.3);
        let force = 0.1;
        let myu = young / (2.0 * (1.0 + poisson));
        let lambda = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
        let deflection_beam = {
            let young_plane_strain = young / (1.0 - poisson * poisson);
            let inertia = height * height * height / 12.0;
            let bending = force * len * len * len / (3.0 * young_plane_strain * inertia);
            let shear = force * len / (5.0 / 6.0 * myu * height);
            bending + shear
        };
        // relative errors of the deflection for the refined meshes
        let errs = [2, 4, 8].map(|ny| {
            let deflection =
                cantilever_tip_deflection([len, height], [10 * ny, ny], [lambda, myu], force);
            (deflection - deflection_beam).abs() / deflection_beam
        });
        println!("deflection of beam theory: {deflection_beam}, relative errors: {errs:?}");
        assert!(errs[0] > 2.5 * errs[1] && errs[1] > 2.5 * errs[2]);
        assert!(errs[2] < 0.02);
    }

    /// Dynamic deformation of a cantilever beam that starts to bend from the rest shape by gravity.
    /// The left end is clamped. The motion is integrated by the Newmark-beta method
    /// (average acceleration), which conserves the energy of a linear system.
    ///
    /// The period is compared with the beam theory.
    /// The initial shape is saved as an OBJ file and the history of the vertices as a PC2 file.
    #[test]
    fn test_cantilever_dynamic() -> anyhow::Result<()> {
        use crate::linear_solver::{cg::preconditioned_conjugate_gradient, sparse_ilu};
        use crate::vtx2xn::{add_scaled_vector, dot};
        let (len, height) = (10.0f64, 1.0f64);
        let (nx, ny) = (40, 4);
        let (young, poisson) = (1000.0f64, 0.3f64);
        let (density, gravity) = (1.0, 0.04);
        let myu = young / (2.0 * (1.0 + poisson));
        let lambda = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
        // deflection under gravity and period of the first mode in the beam theory
        let (deflection_beam, period_beam) = {
            let bending = young / (1.0 - poisson * poisson) * height * height * height / 12.0;
            let shear = 5.0 / 6.0 * myu * height;
            let mass = density * height; // per unit length
            let deflection = mass * gravity * len.powi(4) / (8.0 * bending)
                + mass * gravity * len.powi(2) / (2.0 * shear);
            // angular frequencies with only the bending and only the shear compliance,
            // combined by Dunkerley's formula
            let omega_bending = 1.8751f64.powi(2) * (bending / (mass * len.powi(4))).sqrt();
            let omega_shear = std::f64::consts::FRAC_PI_2 / len * (shear / mass).sqrt();
            let period =
                std::f64::consts::TAU * (omega_bending.powi(-2) + omega_shear.powi(-2)).sqrt();
            (deflection, period)
        };
        let num_step_per_period = 60;
        let num_period = 3;
        let dt = period_beam / num_step_per_period as f64;
        //
        let (quad2vtx, mut vtx2xy) = crate::quadmesh::from_grid::<f64>(nx, ny);
        for xy in vtx2xy.iter_mut() {
            *xy = [xy[0] * len / nx as f64, xy[1] * height / ny as f64];
        }
        let num_vtx = vtx2xy.len();
        let i_vtx_tip = (ny / 2) * (nx + 1) + nx;
        let mut vtx2isfix = vec![[0; 2]; num_vtx];
        for iy in 0..ny + 1 {
            vtx2isfix[iy * (nx + 1)] = [1; 2];
        }
        // lumped mass: all the elements are the same rectangle
        let mut vtx2mass = vec![0f64; num_vtx];
        for &i_vtx in quad2vtx.as_flattened() {
            vtx2mass[i_vtx] += 0.25 * density * len * height / (nx * ny) as f64;
        }
        let mut vtx2gravity: Vec<[f64; 2]> = vtx2mass.iter().map(|m| [0., -gravity * m]).collect();
        crate::vtx2xn::set_fixed(&mut vtx2gravity, &vtx2isfix);
        // system matrix: [K] + 4/dt^2 [M]
        let stiffness = stiffness_matrix_solidlinear(&quad2vtx, &vtx2xy, lambda, myu, 1);
        let mut mat = stiffness_matrix_solidlinear(&quad2vtx, &vtx2xy, lambda, myu, 1);
        for (val, mass) in mat.row2val.iter_mut().zip(&vtx2mass) {
            val[0] += 4.0 / (dt * dt) * mass;
            val[3] += 4.0 / (dt * dt) * mass;
        }
        mat.set_fixed(1.0, &vtx2isfix);
        let mut ilu = sparse_ilu::Preconditioner::<[f64; 4]>::new();
        ilu.initialize_ilu0(&mat);
        sparse_ilu::copy_value(&mut ilu, &mat);
        sparse_ilu::decompose::<f64, 2, 4>(&mut ilu).unwrap();
        // output
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        let vtx2xyz_from_disp = |vtx2disp: &[[f64; 2]]| -> Vec<[f64; 3]> {
            vtx2xy
                .iter()
                .zip(vtx2disp)
                .map(|(p, u)| [p[0] + u[0], p[1] + u[1], 0.0])
                .collect()
        };
        // initial condition: at rest in the undeformed shape
        let mut vtx2disp = vec![[0f64; 2]; num_vtx];
        let mut vtx2velo = vec![[0f64; 2]; num_vtx];
        let mut vtx2acc: Vec<[f64; 2]> = vtx2gravity
            .iter()
            .zip(&vtx2mass)
            .map(|(f, m)| f.map(|v| v / m))
            .collect();
        crate::io::wavefront_obj::save_quad2vtx_vtx2xyz(
            path_dir_out.join("quadmesh2__cantilever_dynamic.obj"),
            &quad2vtx,
            &vtx2xyz_from_disp(&vtx2disp),
        )?;
        let mut cache = crate::io::pc2::Writer::new(
            path_dir_out.join("quadmesh2__cantilever_dynamic.pc2"),
            num_vtx,
            1.0,
            1.0,
        )?;
        cache.write_frame(vtx2xyz_from_disp(&vtx2disp).as_flattened())?;
        //
        let mut step2deflection = vec![0f64];
        let (mut energy_err_max, mut kinetic_max) = (0f64, 0f64);
        let (mut vtx2disp_new, mut pr_vec, mut p_vec) = (vec![], vec![], vec![]);
        for _i_step in 0..num_step_per_period * num_period {
            // displacement when the acceleration at the end of the step is zero
            let mut vtx2pred = vtx2disp.clone();
            add_scaled_vector(&mut vtx2pred, dt, &vtx2velo);
            add_scaled_vector(&mut vtx2pred, 0.25 * dt * dt, &vtx2acc);
            let mut rhs = vtx2gravity.clone();
            for ((r, p), m) in rhs.iter_mut().zip(&vtx2pred).zip(&vtx2mass) {
                *r = std::array::from_fn(|i| r[i] + 4.0 / (dt * dt) * m * p[i]);
            }
            let conv_ratio_tol = 1.0e-10;
            let hist = preconditioned_conjugate_gradient(
                &mut rhs,
                &mut vtx2disp_new,
                &mut pr_vec,
                &mut p_vec,
                conv_ratio_tol,
                1000,
                &mat,
                &ilu,
            );
            assert!(hist.last().unwrap() / hist[0] < conv_ratio_tol);
            // update the acceleration, the velocity and the displacement
            add_scaled_vector(&mut vtx2velo, 0.5 * dt, &vtx2acc);
            for ((a, u), p) in vtx2acc.iter_mut().zip(&vtx2disp_new).zip(&vtx2pred) {
                *a = std::array::from_fn(|i| 4.0 / (dt * dt) * (u[i] - p[i]));
            }
            add_scaled_vector(&mut vtx2velo, 0.5 * dt, &vtx2acc);
            std::mem::swap(&mut vtx2disp, &mut vtx2disp_new);
            cache.write_frame(vtx2xyz_from_disp(&vtx2disp).as_flattened())?;
            step2deflection.push(-vtx2disp[i_vtx_tip][1]);
            // the total energy is zero at the initial state
            let kinetic = vtx2velo
                .iter()
                .zip(&vtx2mass)
                .map(|(v, m)| 0.5 * m * (v[0] * v[0] + v[1] * v[1]))
                .sum::<f64>();
            let mut vtx2ku = vec![[0f64; 2]; num_vtx];
            stiffness.mult_vec(&mut vtx2ku, 0.0, 1.0, &vtx2disp);
            let potential = 0.5 * dot(&vtx2disp, &vtx2ku) - dot(&vtx2disp, &vtx2gravity);
            energy_err_max = energy_err_max.max((kinetic + potential).abs());
            kinetic_max = kinetic_max.max(kinetic);
        }
        cache.finish()?;
        assert!(energy_err_max < 1.0e-6 * kinetic_max);
        // the tip oscillates between zero and twice the static deflection
        let deflection_max = step2deflection.iter().copied().fold(f64::MIN, f64::max);
        let deflection_min = step2deflection.iter().copied().fold(f64::MAX, f64::min);
        // times at which the tip goes down through the static deflection
        let crossings: Vec<f64> = step2deflection
            .windows(2)
            .enumerate()
            .filter(|(_, d)| d[0] < deflection_beam && d[1] >= deflection_beam)
            .map(|(i, d)| dt * (i as f64 + (deflection_beam - d[0]) / (d[1] - d[0])))
            .collect();
        assert_eq!(crossings.len(), num_period);
        let period = (crossings[num_period - 1] - crossings[0]) / (num_period - 1) as f64;
        println!(
            "period: {period} (beam theory: {period_beam}), \
             deflection: {deflection_min}..{deflection_max} (static beam theory: {deflection_beam}), \
             relative energy error: {}",
            energy_err_max / kinetic_max
        );
        // the static deflection of this mesh has 4% error (see `test_cantilever_bending`),
        // which corresponds to 2% error in the period
        assert!((period - period_beam).abs() < 0.03 * period_beam);
        assert!((deflection_max - 2.0 * deflection_beam).abs() < 0.05 * 2.0 * deflection_beam);
        assert!(deflection_min.abs() < 0.05 * deflection_beam);
        Ok(())
    }

    /// Minimize the incremental potential minus the work of the external force by the Newton's
    /// method with the line search.
    ///
    /// * `vtx2xy_def` - (input) initial guess, (output) equilibrium positions
    /// * `quad2state` - (input) state at the beginning of the step, (output) state at the end
    ///
    /// # Return
    /// number of the Newton iterations
    #[allow(clippy::too_many_arguments)]
    fn solve_elastoplastic_step(
        quad2vtx: &[[usize; 4]],
        vtx2xy_ini: &[[f64; 2]],
        vtx2xy_def: &mut Vec<[f64; 2]>,
        quad2state: &mut Vec<[PlasticState<f64>; 4]>,
        material: &Material<f64>,
        vtx2force: &[[f64; 2]],
        vtx2isfix: &[[i32; 2]],
        tol_residual: f64,
        mat: &mut MatrixOwned<[f64; 4], usize>,
    ) -> usize {
        use crate::linear_solver::{cg::preconditioned_conjugate_gradient, sparse_ilu};
        use crate::vtx2xn::{add_scaled_vector, dot, set_fixed};
        // The state at the beginning of the step is always used during the iterations.
        // Otherwise, the plastic flow is accumulated by the number of the iterations.
        let eval = |vtx2xy: &[[f64; 2]], mat: &mut MatrixOwned<[f64; 4], usize>| {
            let (w, mut vtx2res, quad2state_new) =
                wdwddw_elastoplastic(quad2vtx, vtx2xy_ini, vtx2xy, quad2state, material, mat)?;
            add_scaled_vector(&mut vtx2res, -1.0, vtx2force);
            set_fixed(&mut vtx2res, vtx2isfix);
            Some((w - dot(vtx2xy, vtx2force), vtx2res, quad2state_new))
        };
        let (mut w, mut vtx2res, mut quad2state_new) = eval(vtx2xy_def, mat).unwrap();
        let mut ilu = sparse_ilu::Preconditioner::<[f64; 4]>::new();
        for i_iter in 0..50 {
            let norm_res = dot(&vtx2res, &vtx2res).sqrt();
            if norm_res < tol_residual {
                *quad2state = quad2state_new;
                return i_iter;
            }
            mat.set_fixed(1.0, vtx2isfix);
            if i_iter == 0 {
                ilu.initialize_ilu0(mat);
            }
            sparse_ilu::copy_value(&mut ilu, mat);
            sparse_ilu::decompose::<f64, 2, 4>(&mut ilu).unwrap();
            // The right-hand side is normalized because the CG solver returns zero for a tiny one
            let mut rhs: Vec<_> = vtx2res.iter().map(|r| r.map(|v| v / norm_res)).collect();
            let mut vtx2dir = vec![];
            // the convergence of the equilibrium is judged by `tol_residual`
            let conv_ratio_tol = 1.0e-4;
            let hist = preconditioned_conjugate_gradient(
                &mut rhs,
                &mut vtx2dir,
                &mut vec![],
                &mut vec![],
                conv_ratio_tol,
                1000,
                mat,
                &ilu,
            );
            assert!(hist.last().unwrap() / hist[0] < conv_ratio_tol);
            vtx2dir
                .iter_mut()
                .for_each(|d| *d = d.map(|v| v * norm_res));
            let slope = -dot(&vtx2dir, &vtx2res);
            assert!(slope < 0.0, "the search direction is not descent");
            // Back-tracking line search. Near the convergence, the decrease of the potential is
            // smaller than its rounding error. Then, the decrease of the residual is checked instead
            let eps = 1.0e-12;
            let mut step = 1.0;
            loop {
                let mut vtx2xy_new = vtx2xy_def.clone();
                add_scaled_vector(&mut vtx2xy_new, -step, &vtx2dir);
                match eval(&vtx2xy_new, mat) {
                    Some(new)
                        if new.0 <= w + 1.0e-4 * step * slope
                            || ((new.0 - w).abs() < eps
                                && dot(&new.1, &new.1).sqrt() < 0.5 * norm_res) =>
                    {
                        *vtx2xy_def = vtx2xy_new;
                        (w, vtx2res, quad2state_new) = new;
                        break;
                    }
                    _ => step *= 0.5,
                }
                assert!(step > 1.0e-6, "the line search failed");
            }
        }
        panic!("the Newton's method did not converge");
    }

    /// Quasi-static bending of an elasto-plastic cantilever, followed by the unloading.
    /// The left end is clamped and the downward dead load is distributed on the right end.
    ///
    /// After the unloading, the elastic deformation is recovered (i.e., springback)
    /// but the plastic deformation remains.
    /// The initial shape is saved as an OBJ file and the history of the vertices as a PC2 file.
    #[test]
    fn test_cantilever_elastoplastic() -> anyhow::Result<()> {
        let (len, height) = (10.0f64, 1.0f64);
        let (nx, ny) = (40, 4);
        let (young, poisson) = (1000.0f64, 0.3f64);
        let material = Material {
            lambda: young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)),
            myu: young / (2.0 * (1.0 + poisson)),
            yield_stress: 10.0,
            hardening: 50.0,
        };
        let force_max = 0.45;
        let (num_step_load, num_step_unload) = (45, 45);
        //
        let (quad2vtx, mut vtx2xy_ini) = crate::quadmesh::from_grid::<f64>(nx, ny);
        for xy in vtx2xy_ini.iter_mut() {
            *xy = [xy[0] * len / nx as f64, xy[1] * height / ny as f64];
        }
        let num_vtx = vtx2xy_ini.len();
        let i_vtx_tip = (ny / 2) * (nx + 1) + nx;
        let mut vtx2isfix = vec![[0; 2]; num_vtx];
        for iy in 0..ny + 1 {
            vtx2isfix[iy * (nx + 1)] = [1; 2];
        }
        let mut mat = {
            let (vtx2idx, idx2vtx) = crate::vtx2vtx::from_uniform_mesh(&quad2vtx, num_vtx, false);
            MatrixOwned::<[f64; 4], usize>::from_vtx2vtx(&vtx2idx, &idx2vtx)
        };
        // output
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        let to_vtx2xyz = |vtx2xy: &[[f64; 2]]| -> Vec<[f64; 3]> {
            vtx2xy.iter().map(|p| [p[0], p[1], 0.0]).collect()
        };
        crate::io::wavefront_obj::save_quad2vtx_vtx2xyz(
            path_dir_out.join("quadmesh2__cantilever_elastoplastic.obj"),
            &quad2vtx,
            &to_vtx2xyz(&vtx2xy_ini),
        )?;
        let mut cache = crate::io::pc2::Writer::new(
            path_dir_out.join("quadmesh2__cantilever_elastoplastic.pc2"),
            num_vtx,
            1.0,
            1.0,
        )?;
        cache.write_frame(to_vtx2xyz(&vtx2xy_ini).as_flattened())?;
        //
        let mut vtx2xy_def = vtx2xy_ini.clone();
        let mut quad2state = vec![[PlasticState::<f64>::new(); 4]; quad2vtx.len()];
        let mut step2deflection = vec![0f64];
        let mut step2alpha = vec![0f64]; // maximum equivalent plastic strain
        let mut max_iter = 0;
        for i_step in 1..=num_step_load + num_step_unload {
            let ratio = if i_step <= num_step_load {
                i_step as f64 / num_step_load as f64
            } else {
                (num_step_load + num_step_unload - i_step) as f64 / num_step_unload as f64
            };
            let mut vtx2force = vec![[0f64; 2]; num_vtx];
            for iy in 0..ny {
                for i_vtx in [iy * (nx + 1) + nx, (iy + 1) * (nx + 1) + nx] {
                    vtx2force[i_vtx][1] -= 0.5 * ratio * force_max / ny as f64;
                }
            }
            let num_iter = solve_elastoplastic_step(
                &quad2vtx,
                &vtx2xy_ini,
                &mut vtx2xy_def,
                &mut quad2state,
                &material,
                &vtx2force,
                &vtx2isfix,
                1.0e-8 * force_max,
                &mut mat,
            );
            max_iter = max_iter.max(num_iter);
            cache.write_frame(to_vtx2xyz(&vtx2xy_def).as_flattened())?;
            step2deflection.push(vtx2xy_ini[i_vtx_tip][1] - vtx2xy_def[i_vtx_tip][1]);
            step2alpha.push(
                quad2state
                    .as_flattened()
                    .iter()
                    .fold(0f64, |max, state| max.max(state.alpha)),
            );
        }
        cache.finish()?;
        // elastic deflection per force and force of the first yielding in the beam theory
        let (compliance_beam, force_yield_beam) = {
            let bending = young / (1.0 - poisson * poisson) * height.powi(3) / 12.0;
            let shear = 5.0 / 6.0 * material.myu * height;
            // the out-of-plane stress is `poisson * sigma` in the plane strain condition
            let sigma_yield = material.yield_stress / (1.0 - poisson + poisson * poisson).sqrt();
            let moment_yield = sigma_yield * height * height / 6.0;
            (
                len.powi(3) / (3.0 * bending) + len / shear,
                moment_yield / len,
            )
        };
        let deflection_max = step2deflection[num_step_load];
        let deflection_residual = *step2deflection.last().unwrap();
        let springback = deflection_max - deflection_residual;
        let deflection_elastic = compliance_beam * force_max;
        println!(
            "deflection at the maximum load: {deflection_max}, after unloading: {deflection_residual}, \
             springback: {springback} (elastic beam theory: {deflection_elastic}), \
             maximum plastic strain: {}, maximum Newton iterations: {max_iter}",
            step2alpha[num_step_load]
        );
        assert!(max_iter < 10);
        // The solid is elastic until the first yielding
        for i_step in 1..=num_step_load {
            let force = force_max * i_step as f64 / num_step_load as f64;
            if force < force_yield_beam {
                assert_eq!(step2alpha[i_step], 0.0);
                let deflection = compliance_beam * force;
                assert!((step2deflection[i_step] - deflection).abs() < 0.06 * deflection);
            }
        }
        // The plastic flow makes the deflection larger than the elastic one
        assert!(step2alpha[num_step_load] > 0.01);
        assert!(deflection_max > 1.3 * deflection_elastic);
        // The unloading is elastic, and the plastic deformation remains
        for alpha in &step2alpha[num_step_load..] {
            assert_eq!(*alpha, step2alpha[num_step_load]);
        }
        assert!((springback - deflection_elastic).abs() < 0.15 * deflection_elastic);
        assert!(deflection_residual > 0.3 * deflection_max);
        // The plastic flow keeps the volume
        for state in quad2state.as_flattened() {
            let fp = &state.fp;
            let det = (fp[0][0] * fp[1][1] - fp[0][1] * fp[1][0]) * state.fp_zz;
            assert!((det - 1.0).abs() < 1.0e-10);
        }
        Ok(())
    }
}
