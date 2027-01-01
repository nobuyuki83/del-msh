//! Dynamic simulation of a cloth on a triangle mesh.
//!
//! The elastic potential is the sum of
//! - the membrane energy for each triangle: the CST element with the St.Venant-Kirchhoff material
//!   ([`del_geo_core::tri3_cst::wdwddw_stvk`])
//! - the bending energy for each pair of adjacent triangles: the quadratic bending
//!   ([`del_geo_core::trihinge3::wdwddw_quadratic_bending`])
//!
//! The contact with a fixed sphere is frictionless and is handled by a barrier potential.
//!
//! The sensitivity of the static equilibrium w.r.t. the undeformed shape is also computed.

use del_geo_core::vec3::Vec3;
use del_msh_cpu::linear_solver::sparse_ilu;
use del_msh_cpu::linear_solver::sparse_square::MatrixOwned;
use del_msh_cpu::trimesh_topology::trihinge2vtx;
use del_msh_cpu::vtx2xn;

/// fixed rigid sphere, which the vertices of the cloth cannot enter
struct Sphere {
    center: [f64; 3],
    rad: f64,
    /// distance from the sphere where the contact force starts
    dhat: f64,
    /// stiffness of the barrier
    stiff: f64,
}

impl Sphere {
    fn wdwddw_barrier(
        &self,
        p: &[f64; 3],
        is_spd_projection: bool,
    ) -> Option<(f64, [f64; 3], [f64; 9])> {
        del_geo_core::sphere::wdwddw_barrier(
            self.rad,
            &self.center,
            p,
            self.dhat,
            self.stiff,
            is_spd_projection,
        )
    }
}

#[derive(Clone)]
struct Cloth {
    tri2vtx: Vec<[usize; 3]>,
    hinge2vtx: Vec<[usize; 4]>,
    vtx2xyz_ini: Vec<[f64; 3]>,
    /// mass per area
    density: f64,
    vtx2mass: Vec<f64>,
    /// Lamé parameters multiplied by the thickness
    lambda: f64,
    myu: f64,
    stiff_bend: f64,
    gravity: [f64; 3],
    /// drag force per mass and velocity
    drag: f64,
}

impl Cloth {
    /// horizontal square cloth `[0, len] x [0, len]` at `z = 0`
    /// * `n` - number of the edges on a side
    /// * `stiff_bend` - bending stiffness [N m]
    fn new_square(len: f64, n: usize, stiff_bend: f64) -> Self {
        let density = 0.2; // [kg/m^2]
        let (young, poisson) = (1000.0, 0.3); // Young's modulus is multiplied by the thickness [N/m]
        let (quad2vtx, vtx2xy) = del_msh_cpu::quadmesh::from_grid::<f64>(n, n);
        let tri2vtx = del_msh_cpu::tri2vtx::from_quad_mesh(&quad2vtx);
        let vtx2xyz_ini: Vec<_> = vtx2xy
            .iter()
            .map(|p| [p[0] * len / n as f64, p[1] * len / n as f64, 0.])
            .collect();
        let mut cloth = Self {
            hinge2vtx: trihinge2vtx(&tri2vtx, vtx2xyz_ini.len()),
            tri2vtx,
            vtx2xyz_ini: vec![],
            density,
            vtx2mass: vec![],
            lambda: young * poisson / (1. - poisson * poisson), // plane stress
            myu: young / (2. * (1. + poisson)),
            stiff_bend,
            gravity: [0., 0., -9.8],
            drag: 2.0,
        };
        cloth.set_undeformed_shape(vtx2xyz_ini);
        cloth
    }

    /// set the undeformed shape and update the mass, where the mass per area is constant
    fn set_undeformed_shape(&mut self, vtx2xyz_ini: Vec<[f64; 3]>) {
        self.vtx2mass = del_msh_cpu::trimesh3::vtx2area(del_msh_cpu::trimesh3::TriMesh3Ref {
            tri2vtx: &self.tri2vtx,
            vtx2xyz: &vtx2xyz_ini,
        })
        .iter()
        .map(|area| area * self.density)
        .collect();
        self.vtx2xyz_ini = vtx2xyz_ini;
    }

    fn weight(&self) -> f64 {
        self.vtx2mass.iter().sum::<f64>() * self.gravity.norm()
    }

    /// sum of the forces from the support to the fixed vertices in the static equilibrium
    fn reaction(&self, vtx2xyz: &[[f64; 3]], vtxs_fix: &[usize]) -> [f64; 3] {
        let mut vtx2dw = vec![[0f64; 3]; vtx2xyz.len()];
        self.add_wdwddw_elastic(vtx2xyz, true, &mut vtx2dw, &mut self.new_matrix());
        vtxs_fix.iter().fold([0.; 3], |sum, &i_vtx| {
            let own_weight = self.gravity.scale(self.vtx2mass[i_vtx]);
            sum.add(&vtx2dw[i_vtx]).sub(&own_weight)
        })
    }

    /// add the gradient and hessian of the elastic energy and return the energy
    /// * `is_spd_projection` - make the hessian positive semi-definite. The hessian is exact if `false`
    fn add_wdwddw_elastic(
        &self,
        vtx2xyz: &[[f64; 3]],
        is_spd_projection: bool,
        vtx2dw: &mut [[f64; 3]],
        ddw: &mut MatrixOwned<[f64; 9], usize>,
    ) -> f64 {
        let mut w = 0.;
        let mut col2idx = vec![];
        for node2vtx in &self.tri2vtx {
            let (w_e, dw_e, ddw_e) = del_geo_core::tri3_cst::wdwddw_stvk(
                &node2vtx.map(|i_vtx| self.vtx2xyz_ini[i_vtx]),
                &node2vtx.map(|i_vtx| vtx2xyz[i_vtx]),
                self.lambda,
                self.myu,
                is_spd_projection,
            );
            w += w_e;
            for (&i_vtx, dw) in node2vtx.iter().zip(&dw_e) {
                vtx2dw[i_vtx].add_in_place(dw);
            }
            ddw.merge(&ddw_e, node2vtx, &mut col2idx);
        }
        for node2vtx in &self.hinge2vtx {
            let (w_e, dw_e, ddw_e) = del_geo_core::trihinge3::wdwddw_quadratic_bending(
                &node2vtx.map(|i_vtx| self.vtx2xyz_ini[i_vtx]),
                &node2vtx.map(|i_vtx| vtx2xyz[i_vtx]),
                self.stiff_bend,
            );
            w += w_e;
            for (&i_vtx, dw) in node2vtx.iter().zip(&dw_e) {
                vtx2dw[i_vtx].add_in_place(dw);
            }
            ddw.merge(&ddw_e, node2vtx, &mut col2idx);
        }
        w
    }

    /// matrix for the hessian where the sparsity pattern is set and the values are zero
    fn new_matrix(&self) -> MatrixOwned<[f64; 9], usize> {
        // every triangle is included in a hinge
        let (vtx2idx, idx2vtx) =
            del_msh_cpu::vtx2vtx::from_uniform_mesh(&self.hinge2vtx, self.vtx2xyz_ini.len(), false);
        MatrixOwned::from_vtx2vtx(&vtx2idx, &idx2vtx)
    }

    /// Advance one time step by the backward Euler method.
    ///
    /// The incremental potential (elastic + inertia + drag + gravity + contact) is minimized by the
    /// Newton's method with the back-tracking line search. Return the number of the iterations.
    fn step(
        &self,
        vtx2xyz: &mut Vec<[f64; 3]>,
        vtx2velo: &mut [[f64; 3]],
        vtx2isfix: &[[i32; 3]],
        sphere: Option<&Sphere>,
        dt: f64,
        tol_residual: f64,
    ) -> anyhow::Result<usize> {
        const MAX_ITER: usize = 200;
        let vtx2xyz_start = vtx2xyz.clone();
        let eval = |vtx2xyz: &[[f64; 3]], mat: &mut MatrixOwned<[f64; 9], usize>| {
            mat.set_zero();
            let mut vtx2dw = vec![[0f64; 3]; vtx2xyz.len()];
            let mut w = self.add_wdwddw_elastic(vtx2xyz, true, &mut vtx2dw, mat);
            for (i_vtx, &mass) in self.vtx2mass.iter().enumerate() {
                let u = vtx2xyz[i_vtx].sub(&vtx2xyz_start[i_vtx]);
                let du = u.sub(&vtx2velo[i_vtx].scale(dt));
                let k_inertia = mass / (dt * dt);
                let k_drag = mass * self.drag / dt;
                w += 0.5 * k_inertia * du.squared_norm() + 0.5 * k_drag * u.squared_norm()
                    - mass * self.gravity.dot(&u);
                for i in 0..3 {
                    vtx2dw[i_vtx][i] += k_inertia * du[i] + k_drag * u[i] - mass * self.gravity[i];
                    mat.row2val[i_vtx][i * 4] += k_inertia + k_drag;
                }
                if let Some(sphere) = sphere {
                    let Some((w_c, dw_c, ddw_c)) = sphere.wdwddw_barrier(&vtx2xyz[i_vtx], true)
                    else {
                        return (f64::INFINITY, vtx2dw);
                    };
                    w += w_c;
                    vtx2dw[i_vtx].add_in_place(&dw_c);
                    del_geo_core::matn_col_major::add_in_place(&mut mat.row2val[i_vtx], &ddw_c);
                }
            }
            vtx2xn::set_fixed(&mut vtx2dw, vtx2isfix);
            mat.set_fixed(1., vtx2isfix);
            (w, vtx2dw)
        };
        let mut mat = self.new_matrix();
        let mut ilu = sparse_ilu::Preconditioner::<[f64; 9]>::new();
        ilu.initialize_iluk(&mat, 2); // the fill-in is effective for a large bending stiffness
        let (mut w, mut vtx2dw) = eval(vtx2xyz, &mut mat);
        anyhow::ensure!(w.is_finite(), "the cloth is initially inside the sphere");
        for i_iter in 0..MAX_ITER {
            if vtx2xn::dot(&vtx2dw, &vtx2dw).sqrt() < tol_residual {
                for (i_vtx, velo) in vtx2velo.iter_mut().enumerate() {
                    *velo = vtx2xyz[i_vtx].sub(&vtx2xyz_start[i_vtx]).scale(1. / dt);
                }
                return Ok(i_iter);
            }
            // descent direction
            sparse_ilu::copy_value(&mut ilu, &mat);
            sparse_ilu::decompose::<f64, 3, 9>(&mut ilu).map_err(anyhow::Error::msg)?;
            let mut rhs: Vec<_> = vtx2dw.iter().map(|r| r.scale(-1.)).collect();
            let mut vtx2dir = vec![];
            del_msh_cpu::linear_solver::cg::preconditioned_conjugate_gradient(
                &mut rhs,
                &mut vtx2dir,
                &mut vec![],
                &mut vec![],
                1.0e-3,
                1000,
                &mat,
                &ilu,
            );
            let slope = vtx2xn::dot(&vtx2dir, &vtx2dw);
            anyhow::ensure!(slope < 0., "not a descent direction: {slope}");
            // line search
            let mut scale = 1.;
            loop {
                let mut vtx2xyz_new = vtx2xyz.clone();
                vtx2xn::add_scaled_vector(&mut vtx2xyz_new, scale, &vtx2dir);
                // the vertices should not pass through the sphere
                let is_hit = sphere.is_some_and(|sphere| {
                    vtx2xyz.iter().zip(&vtx2xyz_new).any(|(p0, p1)| {
                        del_geo_core::sphere::is_intersect_edge3(sphere.rad, &sphere.center, p0, p1)
                    })
                });
                if is_hit {
                    scale *= 0.5;
                    anyhow::ensure!(scale > 1.0e-8, "the line search failed");
                    continue;
                }
                let (w_new, vtx2dw_new) = eval(&vtx2xyz_new, &mut mat);
                if w_new <= w + 1.0e-4 * scale * slope {
                    *vtx2xyz = vtx2xyz_new;
                    (w, vtx2dw) = (w_new, vtx2dw_new);
                    break;
                }
                scale *= 0.5;
                anyhow::ensure!(scale > 1.0e-8, "the line search failed");
            }
        }
        anyhow::bail!("the Newton's method did not converge")
    }
}

/// solve the linear system accurately. The matrix should be positive definite
fn solve_linear_system(
    mat: &MatrixOwned<[f64; 9], usize>,
    vtx2rhs: &[[f64; 3]],
) -> anyhow::Result<Vec<[f64; 3]>> {
    let mut ilu = sparse_ilu::Preconditioner::<[f64; 9]>::new();
    ilu.initialize_iluk(mat, 3);
    sparse_ilu::copy_value(&mut ilu, mat);
    sparse_ilu::decompose::<f64, 3, 9>(&mut ilu).map_err(anyhow::Error::msg)?;
    // The right-hand side is normalized because the CG solver returns zero for a tiny one
    let norm = vtx2xn::dot(vtx2rhs, vtx2rhs).sqrt();
    let mut rhs: Vec<_> = vtx2rhs.iter().map(|r| r.scale(1. / norm)).collect();
    let mut vtx2sol = vec![];
    let tol = 1.0e-10;
    let hist = del_msh_cpu::linear_solver::cg::preconditioned_conjugate_gradient(
        &mut rhs,
        &mut vtx2sol,
        &mut vec![],
        &mut vec![],
        tol,
        2000,
        mat,
        &ilu,
    );
    let residual = *hist.last().unwrap();
    anyhow::ensure!(residual < tol, "CG did not converge: {residual}");
    Ok(vtx2sol.iter().map(|v| v.scale(norm)).collect())
}

/// static equilibrium of the cloth and its sensitivity w.r.t. the undeformed shape
struct StaticProblem<'a> {
    cloth: &'a Cloth,
    sphere: &'a Sphere,
    vtx2isfix: &'a [[i32; 3]],
}

impl StaticProblem<'_> {
    /// gradient of the potential (elastic + gravity + contact) and its exact hessian.
    /// `None` if a vertex is inside the sphere
    #[allow(clippy::type_complexity)]
    fn dwddw(&self, vtx2xyz: &[[f64; 3]]) -> Option<(Vec<[f64; 3]>, MatrixOwned<[f64; 9], usize>)> {
        let mut mat = self.cloth.new_matrix();
        let mut vtx2dw = vec![[0f64; 3]; vtx2xyz.len()];
        self.cloth
            .add_wdwddw_elastic(vtx2xyz, false, &mut vtx2dw, &mut mat);
        for (i_vtx, &mass) in self.cloth.vtx2mass.iter().enumerate() {
            vtx2dw[i_vtx].sub_in_place(&self.cloth.gravity.scale(mass));
            let (_, dw, ddw) = self.sphere.wdwddw_barrier(&vtx2xyz[i_vtx], false)?;
            vtx2dw[i_vtx].add_in_place(&dw);
            del_geo_core::matn_col_major::add_in_place(&mut mat.row2val[i_vtx], &ddw);
        }
        vtx2xn::set_fixed(&mut vtx2dw, self.vtx2isfix);
        mat.set_fixed(1., self.vtx2isfix);
        Some((vtx2dw, mat))
    }

    /// Find the equilibrium by the Newton's method with the exact hessian.
    /// The initial guess `vtx2xyz` should be close to the solution.
    fn solve(&self, vtx2xyz: &[[f64; 3]], tol_residual: f64) -> anyhow::Result<Vec<[f64; 3]>> {
        let norm = |v: &[[f64; 3]]| vtx2xn::dot(v, v).sqrt();
        let mut vtx2xyz = vtx2xyz.to_vec();
        let (mut vtx2dw, mut mat) = self
            .dwddw(&vtx2xyz)
            .ok_or_else(|| anyhow::anyhow!("the initial guess is inside the sphere"))?;
        for _i_iter in 0..30 {
            if norm(&vtx2dw) < tol_residual {
                return Ok(vtx2xyz);
            }
            let vtx2dir = solve_linear_system(&mat, &vtx2dw)?;
            let mut scale = 1.;
            loop {
                let mut vtx2xyz_new = vtx2xyz.clone();
                vtx2xn::add_scaled_vector(&mut vtx2xyz_new, -scale, &vtx2dir);
                if let Some((vtx2dw_new, mat_new)) = self.dwddw(&vtx2xyz_new) {
                    if norm(&vtx2dw_new) < norm(&vtx2dw) {
                        (vtx2xyz, vtx2dw, mat) = (vtx2xyz_new, vtx2dw_new, mat_new);
                        break;
                    }
                }
                scale *= 0.5;
                anyhow::ensure!(
                    scale > 1.0e-6,
                    "the residual does not decrease: {}",
                    norm(&vtx2dw)
                );
            }
        }
        anyhow::bail!("the Newton's method did not converge")
    }

    /// Derivative of the equilibrium `x` when the undeformed vertices `X` move with the velocity `V`.
    ///
    /// The equilibrium satisfies `r(x, X) = 0` where `r` is the gradient of the potential.
    /// By differentiating it, `dr/dx * dx = -dr/dX * V`, where `dr/dx` is the hessian.
    ///
    /// * `vtx2xyz` - equilibrium `x`
    /// * `vtx2velo_ini` - velocity `V` of the undeformed vertices
    fn sensitivity(
        &self,
        vtx2xyz: &[[f64; 3]],
        vtx2velo_ini: &[[f64; 3]],
    ) -> anyhow::Result<Vec<[f64; 3]>> {
        /// add `-drdp * V` to the right-hand side
        fn add_rhs<const N: usize>(
            node2vtx: &[usize; N],
            drdp: &[[[f64; 9]; N]; N],
            vtx2velo_ini: &[[f64; 3]],
            vtx2rhs: &mut [[f64; 3]],
        ) {
            for (i_node, j_node) in itertools::iproduct!(0..N, 0..N) {
                let velo = &vtx2velo_ini[node2vtx[j_node]];
                let dr = del_geo_core::mat3_col_major::mult_vec(&drdp[i_node][j_node], velo);
                vtx2rhs[node2vtx[i_node]].sub_in_place(&dr);
            }
        }
        let cloth = self.cloth;
        let vtx2xyz_ini = &cloth.vtx2xyz_ini;
        let mut vtx2rhs = vec![[0f64; 3]; vtx2xyz.len()];
        for node2vtx in &cloth.tri2vtx {
            let p_ini = node2vtx.map(|i_vtx| vtx2xyz_ini[i_vtx]);
            let (_, _, drdp) = del_geo_core::tri3_cst::dwddw_stvk_sensitivity(
                &p_ini,
                &node2vtx.map(|i_vtx| vtx2xyz[i_vtx]),
                cloth.lambda,
                cloth.myu,
                false,
            );
            add_rhs(node2vtx, &drdp, vtx2velo_ini, &mut vtx2rhs);
            // the gravity changes with the area because the mass per area is constant
            let [v0, v1, v2] = node2vtx.map(|i_vtx| vtx2velo_ini[i_vtx]);
            let (e1, e2) = (p_ini[1].sub(&p_ini[0]), p_ini[2].sub(&p_ini[0]));
            let (de1, de2) = (v1.sub(&v0), v2.sub(&v0));
            let (normal, _) = del_geo_core::tri3::unit_normal_area(&p_ini[0], &p_ini[1], &p_ini[2]);
            let darea = 0.5 * normal.dot(&de1.cross(&e2).add(&e1.cross(&de2)));
            for &i_vtx in node2vtx {
                vtx2rhs[i_vtx].add_in_place(&cloth.gravity.scale(cloth.density * darea / 3.));
            }
        }
        for node2vtx in &cloth.hinge2vtx {
            let (_, _, drdp) = del_geo_core::trihinge3::dwddw_quadratic_bending_sensitivity(
                &node2vtx.map(|i_vtx| vtx2xyz_ini[i_vtx]),
                &node2vtx.map(|i_vtx| vtx2xyz[i_vtx]),
                cloth.stiff_bend,
            );
            add_rhs(node2vtx, &drdp, vtx2velo_ini, &mut vtx2rhs);
        }
        vtx2xn::set_fixed(&mut vtx2rhs, self.vtx2isfix);
        let (_, mat) = self
            .dwddw(vtx2xyz)
            .ok_or_else(|| anyhow::anyhow!("the cloth is inside the sphere"))?;
        solve_linear_system(&mat, &vtx2rhs)
    }
}

/// Motion of the cloth from the rest.
/// The initial shape is saved as an OBJ file and the motion as a PC2 file.
///
/// # Return
/// the final positions and velocities
#[allow(clippy::type_complexity)]
fn simulate(
    cloth: &Cloth,
    vtxs_fix: &[usize],
    sphere: Option<&Sphere>,
    num_step: usize,
    name: &str,
) -> anyhow::Result<(Vec<[f64; 3]>, Vec<[f64; 3]>)> {
    let dt = 1.0 / 30.0;
    let mut vtx2isfix = vec![[0; 3]; cloth.vtx2xyz_ini.len()];
    vtxs_fix.iter().for_each(|&i_vtx| vtx2isfix[i_vtx] = [1; 3]);

    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out)?;
    del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join(format!("{name}.obj")),
        &cloth.tri2vtx,
        &cloth.vtx2xyz_ini,
    )?;
    let mut cache = del_msh_cpu::io::pc2::Writer::new(
        path_dir_out.join(format!("{name}.pc2")),
        cloth.vtx2xyz_ini.len(),
        1.0,
        1.0,
    )?;

    let mut vtx2xyz = cloth.vtx2xyz_ini.clone();
    let mut vtx2velo = vec![[0f64; 3]; vtx2xyz.len()];
    cache.write_frame(vtx2xyz.as_flattened())?;
    let mut max_iter = 0;
    for _i_step in 0..num_step {
        let num_iter = cloth.step(
            &mut vtx2xyz,
            &mut vtx2velo,
            &vtx2isfix,
            sphere,
            dt,
            1.0e-4 * cloth.weight(),
        )?;
        max_iter = max_iter.max(num_iter);
        cache.write_frame(vtx2xyz.as_flattened())?;
    }
    cache.finish()?;
    println!("maximum Newton iterations: {max_iter}");
    for &i_vtx in vtxs_fix {
        assert_eq!(vtx2xyz[i_vtx], cloth.vtx2xyz_ini[i_vtx]);
    }
    Ok((vtx2xyz, vtx2velo))
}

/// A square cloth is initially horizontal and its two adjacent corners are pinned.
/// It swings down by gravity and finally hangs from the corners.
#[test]
fn test_hanging() -> anyhow::Result<()> {
    const LEN: f64 = 1.0; // [m]
    const N: usize = 10; // number of the edges on a side
    let cloth = Cloth::new_square(LEN, N, 1.0e-4);
    // boundary edges do not make a hinge
    assert_eq!(cloth.hinge2vtx.len(), 3 * N * N - 2 * N);
    let vtxs_pin = [0, N]; // both ends of the side at `y = 0`
    let (vtx2xyz, vtx2velo) = simulate(&cloth, &vtxs_pin, None, 240, "cloth__hanging")?;

    let weight = cloth.weight();
    let reaction = cloth.reaction(&vtx2xyz, &vtxs_pin);
    let speed_max = vtx2velo.iter().map(|v| v.norm()).fold(0., f64::max);
    let z_min = vtx2xyz.iter().map(|p| p[2]).fold(f64::MAX, f64::min);
    let z_max = vtx2xyz.iter().map(|p| p[2]).fold(f64::MIN, f64::max);
    let y_abs_max = vtx2xyz.iter().map(|p| p[1].abs()).fold(0., f64::max);
    println!("maximum speed: {speed_max}, z: {z_min} {z_max}, max |y|: {y_abs_max}");
    println!("weight: {weight}, reaction: {reaction:?}");

    assert!(speed_max < 0.03);
    // the force at the pinned vertices balances with the weight
    assert!(reaction.sub(&[0., 0., weight]).norm() < 1.0e-2 * weight);
    // the cloth is below the pinned corners, almost in the vertical plane, and is hardly stretched
    assert!(z_max < 1.0e-3 * LEN);
    assert!(z_min < -LEN && z_min > -1.15 * LEN);
    assert!(y_abs_max < 0.1 * LEN);
    Ok(())
}

/// A square cloth is initially horizontal and one side is fixed.
/// While it swings down by gravity, it hits a frictionless sphere and finally drapes over it.
///
/// The sphere is also saved as an OBJ file.
///
/// After the cloth comes to rest, the sensitivity of the equilibrium is computed for stretching the
/// undeformed cloth by moving the free side opposite to the fixed one, and is compared with the
/// finite difference.
#[test]
fn test_drape_over_sphere() -> anyhow::Result<()> {
    const LEN: f64 = 1.0; // [m]
    const N: usize = 20; // number of the edges on a side
    let cloth = Cloth::new_square(LEN, N, 1.0e-2); // stiff enough not to make small folds
    let vtxs_fix: Vec<usize> = (0..N + 1).collect(); // the side at `y = 0`
                                                     // Without the friction, the cloth slips off if the sphere is far from the fixed side
    let center = [0.5 * LEN, 0.4 * LEN, -0.45 * LEN];
    let rad = 0.3 * LEN;
    // Only the vertices are tested for the contact, so the sphere is slightly enlarged such that
    // the triangles do not enter the original one.
    let edge_len = 2f64.sqrt() * LEN / N as f64;
    let sphere = Sphere {
        center,
        rad: rad + edge_len * edge_len / (8. * rad),
        dhat: 0.01,
        stiff: 10.0,
    };
    let name = "cloth__drape_over_sphere";
    let (vtx2xyz, vtx2velo) = simulate(&cloth, &vtxs_fix, Some(&sphere), 120, name)?;
    {
        let mut trimesh = del_msh_cpu::trimesh3_primitive::sphere_yup::<usize, f64>(rad, 32, 32);
        trimesh
            .vtx2xyz
            .iter_mut()
            .for_each(|p| p.add_in_place(&center));
        del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz(
            format!("../target/out_del_msh_cpu/{name}__sphere.obj"),
            &trimesh.tri2vtx,
            &trimesh.vtx2xyz,
        )?;
    }

    let weight = cloth.weight();
    let reaction = cloth.reaction(&vtx2xyz, &vtxs_fix);
    let vtx2contact: Vec<_> = vtx2xyz
        .iter()
        .map(|p| {
            let (_, dw, _) = sphere.wdwddw_barrier(p, true).unwrap();
            dw.scale(-1.)
        })
        .collect();
    let num_contact = vtx2contact.iter().filter(|f| f.norm() > 0.).count();
    let contact = vtx2contact.iter().fold([0.; 3], |sum, f| sum.add(f));
    let speed_max = vtx2velo.iter().map(|v| v.norm()).fold(0., f64::max);
    let vtx2xyz_f32: Vec<_> = vtx2xyz.iter().map(|p| p.map(|v| v as f32)).collect();
    let distance = del_msh_cpu::trimesh3::distance_to_point3(
        &cloth.tri2vtx,
        &vtx2xyz_f32,
        &center.map(|v| v as f32),
    ) as f64;
    // middle of the side opposite to the fixed one
    let tip = vtx2xyz[N * (N + 1) + N / 2];
    println!("maximum speed: {speed_max}, tip: {tip:?}");
    println!("distance from the center of the sphere: {distance}, radius: {rad}");
    println!("weight: {weight}, reaction: {reaction:?}, contact: {contact:?} ({num_contact})");

    assert!(speed_max < 0.03);
    // the triangles do not enter the sphere
    assert!(distance > rad);
    // the sphere supports a part of the weight and the fixed side supports the rest
    assert!(contact[2] > 0.1 * weight);
    let support = reaction.add(&contact);
    assert!(support.sub(&[0., 0., weight]).norm() < 1.0e-2 * weight);
    // the cloth goes over the sphere and hangs down on the other side
    assert!(tip[1] > center[1] && tip[2] < center[2] + 0.5 * rad);

    // -----------------------
    // sensitivity

    // velocity of the undeformed vertices when the free side moves outward by the unit velocity.
    // The velocity at the corners is interpolated inside by the positive mean value coordinates.
    let vtx2velo_ini: Vec<[f64; 3]> = {
        let corner2vtx = [0, N, (N + 1) * (N + 1) - 1, N * (N + 1)];
        let corner2velo = [[0., 0.], [0., 0.], [0., 1.], [0., 1.]];
        let xy = |i_vtx: usize| [cloth.vtx2xyz_ini[i_vtx][0], cloth.vtx2xyz_ini[i_vtx][1]];
        let corner2xy = corner2vtx.map(xy);
        (0..cloth.vtx2xyz_ini.len())
            .map(|i_vtx| {
                let corner2weight =
                    del_msh_cpu::polyloop2::positive_mean_value_coordinates(&corner2xy, &xy(i_vtx))
                        .unwrap();
                let sum = |i_dim: usize| -> f64 {
                    std::iter::zip(&corner2weight, &corner2velo)
                        .map(|(w, v)| w * v[i_dim])
                        .sum()
                };
                [sum(0), sum(1), 0.]
            })
            .collect()
    };
    // the coordinates reproduce a linear function, so this is the uniform stretch along the y-axis
    for (p, v) in cloth.vtx2xyz_ini.iter().zip(&vtx2velo_ini) {
        assert!(v.sub(&[0., p[1] / LEN, 0.]).norm() < 1.0e-10);
    }
    let mut vtx2isfix = vec![[0; 3]; vtx2xyz.len()];
    vtxs_fix.iter().for_each(|&i_vtx| vtx2isfix[i_vtx] = [1; 3]);
    let tol_residual = 1.0e-11 * weight; // close to the rounding error
    let problem = StaticProblem {
        cloth: &cloth,
        sphere: &sphere,
        vtx2isfix: &vtx2isfix,
    };
    // remove the small residual of the dynamic simulation
    let vtx2xyz = problem.solve(&vtx2xyz, tol_residual)?;
    let vtx2dxyz = problem.sensitivity(&vtx2xyz, &vtx2velo_ini)?;

    // central difference of the equilibria for the slightly stretched and shrunk cloths
    let eps = 1.0e-5 * LEN;
    let solve_stretched = |stretch: f64| {
        let mut cloth = cloth.clone();
        let mut vtx2xyz_ini = cloth.vtx2xyz_ini.clone();
        vtx2xn::add_scaled_vector(&mut vtx2xyz_ini, stretch, &vtx2velo_ini);
        cloth.set_undeformed_shape(vtx2xyz_ini);
        StaticProblem {
            cloth: &cloth,
            ..problem
        }
        .solve(&vtx2xyz, tol_residual)
    };
    let mut vtx2diff = solve_stretched(eps)?;
    vtx2xn::add_scaled_vector(&mut vtx2diff, -1., &solve_stretched(-eps)?);
    vtx2diff.iter_mut().for_each(|d| *d = d.scale(0.5 / eps));
    let norm = vtx2xn::dot(&vtx2diff, &vtx2diff).sqrt();
    vtx2xn::add_scaled_vector(&mut vtx2diff, -1., &vtx2dxyz);
    let err = vtx2xn::dot(&vtx2diff, &vtx2diff).sqrt() / norm;
    println!(
        "sensitivity: norm {norm}, tip {:?}",
        vtx2dxyz[N * (N + 1) + N / 2]
    );
    println!("relative error from the finite difference: {err}");
    assert!(err < 1.0e-3);

    // the equilibrium and the linear prediction for the 5% stretch
    let mut vtx2xyz_pred = vtx2xyz.clone();
    vtx2xn::add_scaled_vector(&mut vtx2xyz_pred, 0.05 * LEN, &vtx2dxyz);
    for (detail, vtx2xyz) in [("equilibrium", &vtx2xyz), ("prediction", &vtx2xyz_pred)] {
        del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz(
            format!("../target/out_del_msh_cpu/{name}__{detail}.obj"),
            &cloth.tri2vtx,
            vtx2xyz,
        )?;
    }
    Ok(())
}
