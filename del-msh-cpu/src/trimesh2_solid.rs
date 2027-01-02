//! dynamic simulation of 2D elastic solids under large deformation on a triangle mesh
//!
//! See [`crate::trimesh2_meshing`] for generating and re-meshing a 2D triangle mesh.

use crate::linear_solver::sparse_square::MatrixOwned;

/// Energy and gradient of the elastic energy of the St.Venant-Kirchhoff material (per unit thickness)
///
/// This is the same as [`add_wdwddw_stvk`] without the hessian. This is faster, so use this for the line search.
///
/// # return
/// `(w, vtx2dw)` where `vtx2dw` is the gradient w.r.t. `vtx2xy_def` (i.e., the elastic force is `-vtx2dw`)
pub fn wdw_stvk<T>(
    tri2vtx: &[[usize; 3]],
    vtx2xy_ini: &[[T; 2]],
    vtx2xy_def: &[[T; 2]],
    lambda: T,
    myu: T,
) -> (T, Vec<[T; 2]>)
where
    T: num_traits::Float,
{
    assert_eq!(vtx2xy_ini.len(), vtx2xy_def.len());
    let mut w = T::zero();
    let mut vtx2dw = vec![[T::zero(); 2]; vtx2xy_def.len()];
    for node2vtx in tri2vtx {
        let p_ini = node2vtx.map(|i_vtx| vtx2xy_ini[i_vtx]);
        // the element is for a triangle in 3D
        let p_def = node2vtx.map(|i_vtx| [vtx2xy_def[i_vtx][0], vtx2xy_def[i_vtx][1], T::zero()]);
        let (w_e, dw_e) = del_geo_core::tri3_cst::wdw_stvk(&p_ini, &p_def, lambda, myu);
        w = w + w_e;
        for (&i_vtx, dw) in node2vtx.iter().zip(&dw_e) {
            del_geo_core::vecn::add_in_place(&mut vtx2dw[i_vtx], &[dw[0], dw[1]]);
        }
    }
    (w, vtx2dw)
}

/// add the gradient and hessian of the elastic energy of the St.Venant-Kirchhoff material
/// and return the energy (per unit thickness)
///
/// * `tri2vtx` - vertex indices of each triangle
/// * `vtx2xy_ini` - undeformed vertex positions
/// * `vtx2xy_def` - deformed vertex positions
/// * `lambda`, `myu` - Lamé parameters
/// * `is_spd_projection` - make the element hessian positive semi-definite
/// * `vtx2dw` - gradient w.r.t. `vtx2xy_def`
/// * `ddw` - hessian w.r.t. `vtx2xy_def`
#[allow(clippy::too_many_arguments)]
pub fn add_wdwddw_stvk<T>(
    tri2vtx: &[[usize; 3]],
    vtx2xy_ini: &[[T; 2]],
    vtx2xy_def: &[[T; 2]],
    lambda: T,
    myu: T,
    is_spd_projection: bool,
    vtx2dw: &mut [[T; 2]],
    ddw: &mut MatrixOwned<[T; 4], usize>,
) -> T
where
    T: num_traits::Float + std::fmt::Debug + std::ops::AddAssign,
{
    // the element is for a triangle in 3D. The derivatives in the xy-plane are extracted.
    let to_3d = |p: [T; 2]| [p[0], p[1], T::zero()];
    let mut w = T::zero();
    let mut col2idx = Vec::<usize>::new();
    for node2vtx in tri2vtx {
        let p_ini = node2vtx.map(|i_vtx| to_3d(vtx2xy_ini[i_vtx]));
        let p_def = node2vtx.map(|i_vtx| to_3d(vtx2xy_def[i_vtx]));
        let (w_e, dw_e, ddw_e) =
            del_geo_core::tri3_cst::wdwddw_stvk(&p_ini, &p_def, lambda, myu, is_spd_projection);
        w += w_e;
        for (&i_vtx, dw) in node2vtx.iter().zip(&dw_e) {
            vtx2dw[i_vtx][0] += dw[0];
            vtx2dw[i_vtx][1] += dw[1];
        }
        let ddw_e = ddw_e.map(|row| row.map(|m| [m[0], m[1], m[3], m[4]]));
        ddw.merge(&ddw_e, node2vtx, &mut col2idx);
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_solver::sparse_ilu;
    use del_geo_core::vec2::Vec2;
    use del_geo_core::{circle2, point2_contact};

    const GRAVITY: f64 = 9.8;

    /// The energy and the gradient are the same as the ones computed with the hessian
    #[test]
    fn test_wdw_stvk() {
        let (tri2vtx, vtx2xy_ini) = crate::trimesh2::rectangle::<f64>(1., 0.7, [5, 4]);
        let num_vtx = vtx2xy_ini.len();
        let def: Vec<_> = vtx2xy_ini
            .iter()
            .map(|p| [p[0] * 0.8, p[1] * 1.3 + 0.2 * p[0] * p[0]])
            .collect();
        let (vtx2idx_offset, idx2vtx) = crate::vtx2vtx::from_uniform_mesh(&tri2vtx, num_vtx, false);
        let mut ddw = MatrixOwned::<[f64; 4], usize>::from_vtx2vtx(&vtx2idx_offset, &idx2vtx);
        let mut dw0 = vec![[0.; 2]; num_vtx];
        let ini = &vtx2xy_ini;
        let w0 = add_wdwddw_stvk(&tri2vtx, ini, &def, 1.3, 0.8, true, &mut dw0, &mut ddw);
        let (w1, dw1) = wdw_stvk(&tri2vtx, ini, &def, 1.3, 0.8);
        assert!(w0 > 0. && (w0 - w1).abs() < 1.0e-14);
        for (a, b) in dw0.iter().flatten().zip(dw1.iter().flatten()) {
            assert!((a - b).abs() < 1.0e-14, "{a} {b}");
        }
    }

    /// rigid floor of a concave circular arc. The solid is inside the circle
    struct Floor {
        center: [f64; 2],
        rad: f64,
        /// Coulomb friction coefficient
        friction: f64,
        /// distance where the contact force starts
        dhat: f64,
        /// stiffness of the contact barrier
        stiff: f64,
        /// sliding speed where the friction reaches the Coulomb limit
        eps_velocity: f64,
    }

    /// elastic solid of the St.Venant-Kirchhoff material (plane strain, unit thickness)
    struct Solid {
        tri2vtx: Vec<[usize; 3]>,
        vtx2xy_ini: Vec<[f64; 2]>,
        lambda: f64,
        myu: f64,
        vtx2mass: Vec<f64>,
    }

    struct State {
        vtx2xy: Vec<[f64; 2]>,
        vtx2velo: Vec<[f64; 2]>,
    }

    impl Solid {
        fn new_disk(
            center: [f64; 2],
            rad: f64,
            elen: f64,
            young: f64,
            poisson: f64,
            density: f64,
        ) -> Self {
            let num_edge = (std::f64::consts::TAU * rad / elen).ceil() as usize;
            let vtxl2xy: Vec<_> = (0..num_edge)
                .map(|i| std::f64::consts::TAU * i as f64 / num_edge as f64)
                .map(|t| [center[0] + rad * t.cos(), center[1] + rad * t.sin()])
                .collect();
            let (tri2vtx, vtx2xy_ini) =
                crate::trimesh2_meshing::meshing_from_polyloop2::<usize, _>(&vtxl2xy, -1., elen);
            let vtx2mass = crate::trimesh2::vtx2area(&tri2vtx, &vtx2xy_ini)
                .into_iter()
                .map(|area| area * density)
                .collect();
            Self {
                tri2vtx,
                vtx2xy_ini,
                lambda: young * poisson / ((1. + poisson) * (1. - 2. * poisson)),
                myu: young / (2. * (1. + poisson)),
                vtx2mass,
            }
        }

        fn new_matrix(&self) -> MatrixOwned<[f64; 4], usize> {
            let (vtx2idx, idx2vtx) =
                crate::vtx2vtx::from_uniform_mesh(&self.tri2vtx, self.vtx2xy_ini.len(), false);
            MatrixOwned::from_vtx2vtx(&vtx2idx, &idx2vtx)
        }

        fn center_of_mass(&self, vtx2xy: &[[f64; 2]]) -> [f64; 2] {
            let mass: f64 = self.vtx2mass.iter().sum();
            let sum = vtx2xy
                .iter()
                .zip(&self.vtx2mass)
                .fold([0.; 2], |s, (p, &m)| s.add(&p.scale(m)));
            sum.scale(1. / mass)
        }

        /// Angle of the best-fit rigid rotation from the undeformed shape (`-pi < angle <= pi`).
        /// Used only in the drop tests to verify that the disk slides without friction
        /// and rolls with little slip when friction is present.
        fn rotation_angle(&self, vtx2xy: &[[f64; 2]]) -> f64 {
            let c_ini = self.center_of_mass(&self.vtx2xy_ini);
            let c_def = self.center_of_mass(vtx2xy);
            let (mut sin, mut cos) = (0., 0.);
            for (i_vtx, &m) in self.vtx2mass.iter().enumerate() {
                let a = self.vtx2xy_ini[i_vtx].sub(&c_ini);
                let b = vtx2xy[i_vtx].sub(&c_def);
                sin += m * (a[0] * b[1] - a[1] * b[0]);
                cos += m * a.dot(&b);
            }
            sin.atan2(cos)
        }

        /// normal of the floor and magnitude of the contact force for each vertex
        fn vtx2contact(&self, floor: &Floor, vtx2xy: &[[f64; 2]]) -> Vec<([f64; 2], f64)> {
            vtx2xy
                .iter()
                .map(|p| {
                    let (_, normal) = circle2::distance_normal_inside(p, &floor.center, floor.rad);
                    let (_, dw, _) = circle2::wdwddw_barrier_inside(
                        p,
                        &floor.center,
                        floor.rad,
                        floor.dhat,
                        floor.stiff,
                    )
                    .unwrap();
                    (normal, dw.norm())
                })
                .collect()
        }

        /// elastic energy + gravity + contact. `None` if the solid penetrates the floor
        fn add_wdwddw_potential(
            &self,
            floor: &Floor,
            vtx2xy: &[[f64; 2]],
            vtx2dw: &mut [[f64; 2]],
            ddw: &mut MatrixOwned<[f64; 4], usize>,
        ) -> Option<f64> {
            let mut w = add_wdwddw_stvk(
                &self.tri2vtx,
                &self.vtx2xy_ini,
                vtx2xy,
                self.lambda,
                self.myu,
                true,
                vtx2dw,
                ddw,
            );
            for (i_vtx, p) in vtx2xy.iter().enumerate() {
                let (w_c, dw_c, ddw_c) = circle2::wdwddw_barrier_inside(
                    p,
                    &floor.center,
                    floor.rad,
                    floor.dhat,
                    floor.stiff,
                )?;
                let weight = self.vtx2mass[i_vtx] * GRAVITY;
                w += w_c + weight * p[1];
                vtx2dw[i_vtx].add_in_place(&[dw_c[0], dw_c[1] + weight]);
                del_geo_core::matn_col_major::add_in_place(&mut ddw.row2val[i_vtx], &ddw_c);
            }
            Some(w)
        }

        /// kinetic + elastic + gravitational + contact energies
        fn total_energy(&self, floor: &Floor, state: &State) -> f64 {
            let mut vtx2dw = vec![[0.; 2]; state.vtx2xy.len()];
            let potential = self
                .add_wdwddw_potential(floor, &state.vtx2xy, &mut vtx2dw, &mut self.new_matrix())
                .unwrap();
            let kinetic: f64 = state
                .vtx2velo
                .iter()
                .zip(&self.vtx2mass)
                .map(|(v, m)| 0.5 * m * v.squared_norm())
                .sum();
            potential + kinetic
        }

        /// Backward Euler step by minimizing the incremental potential with the Newton's method.
        ///
        /// The normal and the contact force in the friction are lagged. The minimization is repeated
        /// with the updated ones until the friction is consistent with the contact force.
        ///
        /// # Return
        /// the norm of the residual with the consistent friction
        fn step(
            &self,
            floor: &Floor,
            state: &mut State,
            ilu: &mut sparse_ilu::Preconditioner<[f64; 4]>,
            dt: f64,
            tol_residual: f64,
        ) -> f64 {
            let vtx2xy_start = state.vtx2xy.clone();
            // positions after the step without any force
            let vtx2trg: Vec<_> = vtx2xy_start
                .iter()
                .zip(&state.vtx2velo)
                .map(|(p, v)| p.add(&v.scale(dt)))
                .collect();
            let mut mat = self.new_matrix();
            // `mat` is the hessian of the last evaluation
            let eval = |vtx2xy: &[[f64; 2]],
                        vtx2contact: &[([f64; 2], f64)],
                        mat: &mut MatrixOwned<[f64; 4], usize>| {
                mat.set_zero();
                let mut vtx2dw = vec![[0.; 2]; vtx2xy.len()];
                let mut w = self.add_wdwddw_potential(floor, vtx2xy, &mut vtx2dw, mat)?;
                for (i_vtx, (normal, force)) in vtx2contact.iter().enumerate() {
                    let coeff = self.vtx2mass[i_vtx] / (dt * dt);
                    let d = vtx2xy[i_vtx].sub(&vtx2trg[i_vtx]);
                    let (w_f, dw_f, ddw_f) = point2_contact::wdwddw_friction(
                        &vtx2xy[i_vtx].sub(&vtx2xy_start[i_vtx]),
                        normal,
                        *force,
                        floor.friction,
                        floor.eps_velocity * dt,
                    );
                    w += w_f + 0.5 * coeff * d.squared_norm();
                    vtx2dw[i_vtx].add_in_place(&dw_f.add(&d.scale(coeff)));
                    let dia = &mut mat.row2val[i_vtx];
                    del_geo_core::matn_col_major::add_in_place(dia, &ddw_f);
                    dia[0] += coeff;
                    dia[3] += coeff;
                }
                Some((w, vtx2dw))
            };
            let mut residual = f64::MAX;
            for _i_lag in 0..30 {
                let vtx2contact = self.vtx2contact(floor, &state.vtx2xy);
                let (mut w, mut vtx2dw) = eval(&state.vtx2xy, &vtx2contact, &mut mat).unwrap();
                residual = crate::vtx2xn::dot(&vtx2dw, &vtx2dw).sqrt();
                if residual < tol_residual {
                    break;
                }
                let mut is_converged = false;
                for _i_newton in 0..100 {
                    let vtx2dir = solve(&mat, ilu, &vtx2dw);
                    let slope = crate::vtx2xn::dot(&vtx2dir, &vtx2dw);
                    assert!(slope < 0.);
                    let mut scale = 1.;
                    // The feasible region is convex, so it is enough to check the end of the step
                    let (vtx2xy_new, new) = loop {
                        let vtx2xy_new: Vec<_> = state
                            .vtx2xy
                            .iter()
                            .zip(&vtx2dir)
                            .map(|(p, d)| p.add(&d.scale(scale)))
                            .collect();
                        if let Some(new) = eval(&vtx2xy_new, &vtx2contact, &mut mat) {
                            // the second term is for the rounding error near the convergence
                            if new.0 <= w + 1.0e-4 * scale * slope + 1.0e-12 * w.abs() {
                                break (vtx2xy_new, new);
                            }
                        }
                        scale *= 0.5;
                        assert!(scale > 1.0e-10, "the line search failed");
                    };
                    state.vtx2xy = vtx2xy_new;
                    (w, vtx2dw) = new;
                    if crate::vtx2xn::dot(&vtx2dw, &vtx2dw).sqrt() < 0.1 * tol_residual {
                        is_converged = true;
                        break;
                    }
                }
                assert!(is_converged, "the Newton's method did not converge");
            }
            state.vtx2velo = state
                .vtx2xy
                .iter()
                .zip(&vtx2xy_start)
                .map(|(p1, p0)| p1.sub(p0).scale(1. / dt))
                .collect();
            residual
        }
    }

    /// solve `ddw * x = -dw`
    fn solve(
        ddw: &MatrixOwned<[f64; 4], usize>,
        ilu: &mut sparse_ilu::Preconditioner<[f64; 4]>,
        vtx2dw: &[[f64; 2]],
    ) -> Vec<[f64; 2]> {
        sparse_ilu::copy_value(ilu, ddw);
        sparse_ilu::decompose::<f64, 2, 4>(ilu).unwrap();
        // The right-hand side is normalized because the CG solver returns zero for a tiny one
        let norm = crate::vtx2xn::dot(vtx2dw, vtx2dw).sqrt();
        let mut rhs: Vec<_> = vtx2dw.iter().map(|r| r.scale(-1. / norm)).collect();
        let mut vtx2dir = vec![];
        let conv_ratio_tol = 1.0e-6;
        let hist = crate::linear_solver::cg::preconditioned_conjugate_gradient::<f64, 2, 4>(
            &mut rhs,
            &mut vtx2dir,
            &mut vec![],
            &mut vec![],
            conv_ratio_tol,
            1000,
            ddw,
            ilu,
        );
        assert!(*hist.last().unwrap() < conv_ratio_tol * hist[0]);
        vtx2dir.iter().map(|d| d.scale(norm)).collect()
    }

    /// motion of the solid at the end of each step
    struct Motion {
        /// angle of the center of mass around the center of the floor. Zero at the bottom
        phi: f64,
        /// rotation angle of the solid
        theta: f64,
        /// total energy
        energy: f64,
    }

    /// The initial shape is saved as an OBJ file and the history of the vertices as a PC2 file.
    fn simulate(
        solid: &Solid,
        floor: &Floor,
        dt: f64,
        num_step: usize,
        name: &str,
    ) -> anyhow::Result<Vec<Motion>> {
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        let to_xyz =
            |vtx2xy: &[[f64; 2]]| -> Vec<_> { vtx2xy.iter().map(|p| [p[0], p[1], 0.]).collect() };
        crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
            path_dir_out.join(format!("{name}.obj")),
            &solid.tri2vtx,
            &to_xyz(&solid.vtx2xy_ini),
        )?;
        let num_vtx = solid.vtx2xy_ini.len();
        let path = path_dir_out.join(format!("{name}.pc2"));
        let mut cache = crate::io::pc2::Writer::new(path, num_vtx, 1.0, 1.0)?;
        cache.write_frame(to_xyz(&solid.vtx2xy_ini).as_flattened())?;
        let vtx2xy_floor: Vec<_> = (0..=64)
            .map(|i| std::f64::consts::PI * (1. + i as f64 / 64.)) // lower half of the circle
            .map(|t| {
                floor
                    .center
                    .add(&[floor.rad * t.cos(), floor.rad * t.sin()])
            })
            .collect();
        crate::io::wavefront_obj::save_vtx2xyz_as_polyline(
            path_dir_out.join(format!("{name}__floor.obj")),
            &to_xyz(&vtx2xy_floor),
        )?;
        //
        let mut ilu = sparse_ilu::Preconditioner::<[f64; 4]>::new();
        ilu.initialize_iluk(&solid.new_matrix(), 1);
        let weight = solid.vtx2mass.iter().sum::<f64>() * GRAVITY;
        let tol_residual = 1.0e-4 * weight;
        let mut state = State {
            vtx2xy: solid.vtx2xy_ini.clone(),
            vtx2velo: vec![[0.; 2]; num_vtx],
        };
        let mut theta = 0.;
        let mut history = vec![];
        for i_step in 0..num_step {
            let residual = solid.step(floor, &mut state, &mut ilu, dt, tol_residual);
            assert!(residual < tol_residual, "step:{i_step} {residual}");
            cache.write_frame(to_xyz(&state.vtx2xy).as_flattened())?;
            // no triangle is inverted
            for i_tri in 0..solid.tri2vtx.len() {
                let area =
                    crate::trimesh2::area_of_a_triangle(&solid.tri2vtx, &state.vtx2xy, i_tri);
                assert!(area > 0., "step:{i_step} tri:{i_tri} {area}");
            }
            let c = solid.center_of_mass(&state.vtx2xy).sub(&floor.center);
            // unwrap the angle
            let dtheta = solid.rotation_angle(&state.vtx2xy) - theta;
            let tau = std::f64::consts::TAU;
            theta += dtheta - (dtheta / tau).round() * tau;
            history.push(Motion {
                phi: c[0].atan2(-c[1]),
                theta,
                energy: solid.total_energy(floor, &state),
            });
        }
        cache.finish()?;
        Ok(history)
    }

    const RAD_DISK: f64 = 0.3;
    const RAD_FLOOR: f64 = 1.0;

    /// drop an elastic disk on the slope of a concave circular floor
    fn drop_disk(friction: f64, name: &str) -> anyhow::Result<Vec<Motion>> {
        let solid = Solid::new_disk([-0.5, 0.2], RAD_DISK, 0.07, 6.0e5, 0.3, 1000.);
        let floor = Floor {
            center: [0., 0.],
            rad: RAD_FLOOR,
            friction,
            dhat: 0.01,
            stiff: 1.0e6,
            eps_velocity: 1.0e-2,
        };
        let history = simulate(&solid, &floor, 0.005, 600, name)?;
        // the energy does not increase
        let energy_scale = solid.vtx2mass.iter().sum::<f64>() * GRAVITY * RAD_DISK;
        for m in history.windows(2) {
            let diff = m[1].energy - m[0].energy;
            assert!(diff < 1.0e-3 * energy_scale, "{diff} {energy_scale}");
        }
        // the disk crosses the bottom of the floor
        assert!(history[0].phi < -0.5);
        assert!(history.iter().any(|m| m.phi > 0.1));
        Ok(history)
    }

    /// difference between the maximum and the minimum
    fn range(history: &[Motion], f: impl Fn(&Motion) -> f64) -> f64 {
        let min = history.iter().map(&f).fold(f64::MAX, f64::min);
        let max = history.iter().map(&f).fold(f64::MIN, f64::max);
        max - min
    }

    /// The disk slides without the friction
    #[test]
    fn test_drop_without_friction() -> anyhow::Result<()> {
        let history = drop_disk(0.0, "trimesh2_solid__drop_without_friction")?;
        let range_theta = range(&history, |m| m.theta);
        println!("rotation: {range_theta}");
        // The contact force goes through the center of the floor, so an undeformed disk does not
        // rotate. The deformation in the impact causes small rotation
        assert!(range_theta < 0.5);
        Ok(())
    }

    /// The disk rolls with the friction
    #[test]
    fn test_drop_with_friction() -> anyhow::Result<()> {
        let history = drop_disk(0.5, "trimesh2_solid__drop_with_friction")?;
        // The disk slips just after the impact
        let history = &history[history.len() / 2..];
        // rolling without slipping: `RAD_DISK * dtheta = -(RAD_FLOOR - RAD_DISK) * dphi`
        let ratio = (RAD_FLOOR - RAD_DISK) / RAD_DISK;
        let range_theta = range(history, |m| m.theta);
        let range_slip = range(history, |m| m.theta + ratio * m.phi);
        println!("rotation: {range_theta}, slip: {range_slip}");
        assert!(range_theta > 1.0);
        assert!(range_slip < 0.1 * range_theta);
        Ok(())
    }
}
