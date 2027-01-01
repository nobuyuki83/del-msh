//! static and dynamic simulation of elasto-plastic thin shells on a triangle mesh
//!
//! The kinematics is the same as [`crate::trimesh3_shell`]: the CST element for the membrane and
//! the DKT element for the bending under large rotation. The strain should be small.
//! There are two models for the plasticity ([`SectionModel`]). See
//! [`del_geo_core::eqn_elastoplastic_shell`] for their constitutive equations.
//!
//! In each time (or load) step, find the pose with [`crate::trimesh3_shell::minimize_potential`] or
//! [`crate::trimesh3_shell::DynamicSolver::step`], and then update the plastic state with
//! [`ElastoPlasticShell::accept_step`].

use crate::linear_solver::sparse_square::MatrixOwned;
use crate::trimesh3_shell::{InternalPotential, Pose, Shell};
use del_geo_core::eqn_elastoplastic_shell::{self as eqn, PlasticState};

/// number of the quadrature points in a triangle
const NUM_QUAD: usize = 3;

/// model of the plasticity in the thickness direction
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectionModel {
    /// plane stress plasticity at the Gauss points in the thickness direction.
    /// The value is the number of the points (from 2 to 7)
    Layered(usize),
    /// stress resultant plasticity, i.e., the yield condition of the membrane force and the moment
    StressResultant,
}

/// history variables at all the quadrature points
#[derive(Clone, Debug)]
enum History<T> {
    /// the index is `(i_tri * NUM_QUAD + i_quad) * num_layer + i_layer`
    Layered {
        num_layer: usize,
        states: Vec<PlasticState<T, 3>>,
    },
    /// the index is `i_tri * NUM_QUAD + i_quad`
    StressResultant(Vec<PlasticState<T, 6>>),
}

/// shell with the history of the plastic deformation
pub struct ElastoPlasticShell<T> {
    /// undeformed shape and elasticity
    shell: Shell<T>,
    material: eqn::Material<T>,
    history: History<T>,
}

impl<T> ElastoPlasticShell<T>
where
    T: num_traits::Float + std::fmt::Debug + std::ops::AddAssign + std::ops::MulAssign,
{
    /// shell without plastic deformation
    ///
    /// * `yield_stress` - initial yield stress in the uniaxial tension
    /// * `hardening` - linear isotropic hardening modulus
    pub fn new(shell: Shell<T>, yield_stress: T, hardening: T, model: SectionModel) -> Self {
        let num_quad = shell.tri2vtx.len() * NUM_QUAD;
        let history = match model {
            SectionModel::Layered(num_layer) => {
                assert!((2..=7).contains(&num_layer));
                History::Layered {
                    num_layer,
                    states: vec![PlasticState::new(); num_quad * num_layer],
                }
            }
            SectionModel::StressResultant => {
                History::StressResultant(vec![PlasticState::new(); num_quad])
            }
        };
        let material = eqn::Material {
            young: shell.young,
            poisson: shell.poisson,
            yield_stress,
            hardening,
        };
        Self {
            shell,
            material,
            history,
        }
    }

    pub fn shell(&self) -> &Shell<T> {
        &self.shell
    }

    /// `[p_ini, d_ini, p_def, d_def]` of a triangle
    fn element_pose(&self, node2vtx: &[usize; 3], pose: &Pose<T>) -> [[[T; 3]; 3]; 4] {
        [
            node2vtx.map(|i_vtx| self.shell.vtx2xyz_ini[i_vtx]),
            node2vtx.map(|i_vtx| self.shell.vtx2director_ini[i_vtx]),
            node2vtx.map(|i_vtx| pose.vtx2xyz[i_vtx]),
            node2vtx.map(|i_vtx| pose.vtx2director[i_vtx]),
        ]
    }

    /// Update the plastic state after the pose at the end of the step is found.
    ///
    /// Call this once for each step, not for each Newton iteration.
    pub fn accept_step(&mut self, pose: &Pose<T>) {
        for i_tri in 0..self.shell.tri2vtx.len() {
            let [p0, d0, p1, d1] = self.element_pose(&self.shell.tri2vtx[i_tri], pose);
            let quad2strain = del_geo_core::tri3_dkt::generalized_strain(&p0, &d0, &p1, &d1);
            for (i_quad, strain) in quad2strain.iter().enumerate() {
                let i = i_tri * NUM_QUAD + i_quad;
                let (thick, material) = (self.shell.thick, &self.material);
                match &mut self.history {
                    History::Layered { num_layer, states } => {
                        let n = *num_layer;
                        eqn::update_layers(strain, thick, &mut states[i * n..(i + 1) * n], material)
                    }
                    History::StressResultant(states) => {
                        states[i] = eqn::stress_resultant(strain, thick, &states[i], material).1
                    }
                }
            }
        }
    }

    /// largest accumulated equivalent plastic strain in each triangle
    pub fn tri2plastic_strain(&self) -> Vec<T> {
        let alphas: Vec<T> = match &self.history {
            History::Layered { states, .. } => states.iter().map(|s| s.alpha).collect(),
            History::StressResultant(states) => states.iter().map(|s| s.alpha).collect(),
        };
        alphas
            .chunks(alphas.len() / self.shell.tri2vtx.len())
            .map(|a| a.iter().fold(T::zero(), |m, &v| m.max(v)))
            .collect()
    }
}

impl<T> InternalPotential<T> for ElastoPlasticShell<T>
where
    T: num_traits::Float + std::fmt::Debug + std::ops::AddAssign + std::ops::MulAssign,
{
    fn new_matrix(&self) -> MatrixOwned<[T; 36], usize> {
        self.shell.new_matrix()
    }

    fn add_wdwddw(
        &self,
        pose: &Pose<T>,
        is_spd_projection: bool,
        vtx2dw: &mut [[T; 6]],
        ddw: &mut MatrixOwned<[T; 36], usize>,
    ) -> T {
        let mut w = T::zero();
        let mut col2idx = Vec::<usize>::new();
        let (thick, material) = (self.shell.thick, &self.material);
        for (i_tri, node2vtx) in self.shell.tri2vtx.iter().enumerate() {
            let [p0, d0, p1, d1] = self.element_pose(node2vtx, pose);
            let section = |i_quad: usize, strain: &[T; 6]| {
                let i = i_tri * NUM_QUAD + i_quad;
                match &self.history {
                    History::Layered {
                        num_layer: n,
                        states,
                    } => eqn::layered_section(strain, thick, &states[i * n..(i + 1) * n], material),
                    History::StressResultant(states) => {
                        eqn::stress_resultant(strain, thick, &states[i], material).0
                    }
                }
            };
            let (w_e, dw_e, ddw_e) = del_geo_core::tri3_dkt::wdwddw_shell_section(
                &p0,
                &d0,
                &p1,
                &d1,
                section,
                is_spd_projection,
            );
            w += w_e;
            for (&i_vtx, dw) in node2vtx.iter().zip(&dw_e) {
                del_geo_core::vecn::add_in_place(&mut vtx2dw[i_vtx], dw);
            }
            ddw.merge(&ddw_e, node2vtx, &mut col2idx);
        }
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trimesh3_shell::tests::{period_beam, Cantilever, LEN, WIDTH};
    use crate::trimesh3_shell::{minimize_potential, DynamicSolver, Load};

    /// tip force and tip deflection at the initial yield in the beam theory
    fn yield_force_deflection(beam: &Cantilever, yield_stress: f64) -> (f64, f64) {
        let force = yield_stress * WIDTH * beam.shell.thick.powi(2) / (6. * LEN);
        (force, force * LEN.powi(3) / (3. * beam.bending))
    }

    /// apply the loads in order by the quasi-static steps and return the pose after each step
    fn simulate_static(
        shell: &mut ElastoPlasticShell<f64>,
        loads: &[Load<f64>],
        vtx2isfix: &[[i32; 6]],
        tol_residual: f64,
    ) -> Vec<Pose<f64>> {
        let mut pose = shell.shell().pose_ini();
        let mut poses = vec![];
        for load in loads {
            minimize_potential(shell, &mut pose, None, load, vtx2isfix, tol_residual, 50).unwrap();
            shell.accept_step(&pose);
            poses.push(pose.clone());
        }
        poses
    }

    /// shell whose shape and elasticity are the same as the beam
    fn elastoplastic_shell(
        beam: &Cantilever,
        yield_stress: f64,
        hardening: f64,
        model: SectionModel,
    ) -> ElastoPlasticShell<f64> {
        let s = &beam.shell;
        let shell = Shell {
            tri2vtx: s.tri2vtx.clone(),
            vtx2xyz_ini: s.vtx2xyz_ini.clone(),
            vtx2director_ini: s.vtx2director_ini.clone(),
            ..*s
        };
        ElastoPlasticShell::new(shell, yield_stress, hardening, model)
    }

    /// Quasi-static loading and unloading by the force at the tip under small deflection for the
    /// perfect plasticity.
    ///
    /// The exact deflection of the beam for the force `r * f_yield` (`1 <= r <= 1.5`) is
    /// `d_yield / r^2 * (5 - (3 + r) * sqrt(3 - 2 * r))` and the unloading is elastic.
    #[test]
    fn test_static_tip_force() {
        let beam = Cantilever::new(0.1, [20, 2]);
        let yield_stress = 5.0e-5 * beam.shell.young;
        let (f_yield, d_yield) = yield_force_deflection(&beam, yield_stress);
        for (model, ratio) in itertools::iproduct!(
            [SectionModel::Layered(7), SectionModel::StressResultant],
            [0.9, 1.2, 1.35]
        ) {
            let loads: Vec<_> = (1..=10)
                .map(|i| ratio * i as f64 / 10.)
                .chain([0.])
                .map(|r| beam.tip_load(r * f_yield, 0.))
                .collect();
            let mut shell = elastoplastic_shell(&beam, yield_stress, 0., model);
            let tol = 1.0e-6 * f_yield;
            let poses = simulate_static(&mut shell, &loads, &beam.vtx2isfix, tol);
            let [d_max, d_residual] =
                [9, 10].map(|i| -beam.tip_displacement(&poses[i])[1] / d_yield);
            // the stress resultant model is elastic below the fully plastic moment
            let is_plastic = ratio > 1. && model != SectionModel::StressResultant;
            let d_exact = if is_plastic {
                (5. - (3. + ratio) * f64::sqrt(3. - 2. * ratio)) / (ratio * ratio)
            } else {
                ratio
            };
            println!("{model:?} {ratio}: {d_max} (exact: {d_exact}), residual: {d_residual}");
            // The transverse curvature is constrained at the clamped edge, where the plastic
            // deformation concentrates. Hence, the shell is a bit stiffer than the beam
            assert!((d_max / d_exact - 1.).abs() < 0.03);
            assert!((d_residual - (d_max - ratio)).abs() < 0.002);
            assert_eq!(d_residual > 0.005, is_plastic);
        }
    }

    /// Quasi-static loading and unloading by the moment at the tip for the perfect plasticity.
    ///
    /// The exact curvature of the beam for the moment `r * m_yield` (`1 <= r < 1.5`) is
    /// `k_yield / sqrt(3 - 2 * r)`, and the residual curvature is smaller than this by `r * k_yield`.
    /// The curvature is measured away from the clamped edge
    #[test]
    fn test_static_tip_moment() {
        let (nx, ny) = (20, 2);
        let beam = Cantilever::new(0.1, [nx, ny]);
        let yield_stress = 5.0e-5 * beam.shell.young;
        let m_yield = yield_force_deflection(&beam, yield_stress).0 * LEN;
        let k_yield = m_yield / beam.bending;
        for ratio in [0.9, 1.2, 1.35] {
            let loads: Vec<_> = (1..=10)
                .map(|i| ratio * i as f64 / 10.)
                .chain([0.])
                .map(|r| beam.tip_load(0., r * m_yield))
                .collect();
            let model = SectionModel::Layered(7);
            let mut shell = elastoplastic_shell(&beam, yield_stress, 0., model);
            let tol = 1.0e-6 * m_yield;
            let poses = simulate_static(&mut shell, &loads, &beam.vtx2isfix, tol);
            let [k_max, k_residual] = [9, 10].map(|i| {
                // rotation of the directors on the center line
                let angle = |ix: usize| {
                    let d = poses[i].vtx2director[(ny / 2) * (nx + 1) + ix];
                    (-d[0]).atan2(d[2])
                };
                (angle(nx * 3 / 4) - angle(nx / 2)) / (LEN / 4.) / k_yield
            });
            let k_exact = if ratio > 1. {
                1. / f64::sqrt(3. - 2. * ratio)
            } else {
                ratio
            };
            println!(
                "{ratio}: {k_max} (exact: {k_exact}), {k_residual} (exact: {})",
                k_exact - ratio
            );
            assert!((k_max - k_exact).abs() < 0.05 * k_exact);
            assert!((k_residual - (k_exact - ratio)).abs() < 0.05 * k_exact);
        }
    }

    /// Push down the tip of the cantilever dynamically and release it.
    ///
    /// The force is smoothly increased, kept, and smoothly removed. After that, the beam vibrates
    /// around the permanently bent shape. The initial shape is saved as an OBJ file and the
    /// motion as a PC2 file for the two plasticity models and for the elastic shell.
    #[test]
    fn test_dynamic_tip_loading_and_unloading() -> anyhow::Result<()> {
        let beam = Cantilever::new(0.1, [20, 2]);
        let young = beam.shell.young;
        let (yield_stress, hardening) = (0.002 * young, 0.05 * young);
        let force_max = 2.0 * yield_force_deflection(&beam, yield_stress).0;
        let tol_residual = 1.0e-6 * force_max;
        let num_step_per_period = 60; // period of the small elastic vibration
        let dt = period_beam(&beam) / num_step_per_period as f64;
        // ratio of the force to the largest one. The time is normalized by the period
        let ratio = |t: f64| {
            let smooth = |t: f64| {
                let t = t.clamp(0., 1.);
                t * t * (3. - 2. * t)
            };
            smooth(t) - smooth(t - 1.5)
        };
        let i_step_unloaded = num_step_per_period * 5 / 2;
        let num_step = num_step_per_period * 9 / 2;
        let simulate = |name: &str, yield_stress: f64, model: SectionModel| -> anyhow::Result<_> {
            let mut shell = elastoplastic_shell(&beam, yield_stress, hardening, model);
            let mut solver = DynamicSolver::new(shell.shell(), dt);
            let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
            std::fs::create_dir_all(path_dir_out)?;
            let stem =
                format!("trimesh3_shell_elastoplastic__dynamic_tip_loading_and_unloading__{name}");
            crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
                path_dir_out.join(format!("{stem}.obj")),
                &shell.shell().tri2vtx,
                &solver.pose.vtx2xyz,
            )?;
            let mut cache = crate::io::pc2::Writer::new(
                path_dir_out.join(format!("{stem}.pc2")),
                solver.pose.vtx2xyz.len(),
                1.0,
                1.0,
            )?;
            cache.write_frame(solver.pose.vtx2xyz.as_flattened())?;
            let mut step2tip = vec![0f64];
            let mut step2alpha = vec![0f64];
            let mut max_iter = 0;
            for i_step in 1..=num_step {
                let force = force_max * ratio(i_step as f64 / num_step_per_period as f64);
                let load = beam.tip_load(force, 0.);
                let num_iter = solver
                    .step(&shell, &load, &beam.vtx2isfix, tol_residual, 50)
                    .map_err(anyhow::Error::msg)?;
                max_iter = max_iter.max(num_iter);
                shell.accept_step(&solver.pose);
                cache.write_frame(solver.pose.vtx2xyz.as_flattened())?;
                step2tip.push(beam.tip_displacement(&solver.pose)[1]);
                step2alpha.push(shell.tri2plastic_strain().into_iter().fold(0., f64::max));
            }
            cache.finish()?;
            // static equilibrium without the load, i.e., the permanent deformation
            let mut pose = solver.pose.clone();
            let no_load = beam.tip_load(0., 0.);
            let fix = &beam.vtx2isfix;
            minimize_potential(&shell, &mut pose, None, &no_load, fix, tol_residual, 100)
                .map_err(anyhow::Error::msg)?;
            let z_residual = beam.tip_displacement(&pose)[1];
            let z_min = step2tip.iter().copied().fold(0., f64::min);
            // range of the free vibration
            let range = step2tip[i_step_unloaded..]
                .iter()
                .fold([f64::MAX, f64::MIN], |r, &z| [r[0].min(z), r[1].max(z)]);
            println!(
                "{name}: lowest tip: {z_min}, permanent: {z_residual}, free vibration: {range:?}, \
                 plastic strain: {}, maximum Newton iterations: {max_iter}",
                step2alpha[num_step]
            );
            assert!(max_iter < 20);
            // The plastic strain never decreases, and the beam is elastic after the unloading
            assert!(step2alpha.windows(2).all(|a| a[1] >= a[0]));
            assert_eq!(step2alpha[i_step_unloaded], step2alpha[num_step]);
            // the beam vibrates around the permanent shape
            assert!(range[0] < z_residual && z_residual < range[1]);
            let z_center = 0.5 * (range[0] + range[1]);
            assert!((z_center - z_residual).abs() < 0.01 * LEN);
            Ok((z_min, z_residual, step2alpha[num_step]))
        };
        let simulate = &simulate;
        let cases = [
            ("elastic", f64::INFINITY, SectionModel::StressResultant),
            ("layered", yield_stress, SectionModel::Layered(5)),
            (
                "stress_resultant",
                yield_stress,
                SectionModel::StressResultant,
            ),
        ];
        let [elastic, layered, resultant] = std::thread::scope(|scope| {
            cases
                .map(|(name, yield_stress, model)| {
                    scope.spawn(move || simulate(name, yield_stress, model))
                })
                .map(|handle| handle.join().unwrap())
        });
        let (z_min0, z_residual0, alpha0) = elastic?;
        let (z_min1, z_residual1, alpha1) = layered?;
        let (z_min2, z_residual2, alpha2) = resultant?;
        assert_eq!(alpha0, 0.);
        assert!(z_residual0.abs() < 1.0e-6 * LEN);
        assert!(alpha1 > 0. && alpha2 > 0.);
        // The stress resultant model is elastic until the whole thickness yields.
        // Hence, the permanent deformation is smaller than the one of the layered model
        assert!(z_min1 < z_min2 && z_min2 < 1.5 * z_min0);
        assert!(z_residual1 < z_residual2 && z_residual2 < 0.75 * z_residual1);
        Ok(())
    }
}
