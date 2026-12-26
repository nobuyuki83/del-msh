//! static and dynamic simulation of thin shells under large deformation on a triangle mesh
//!
//! The membrane is the CST element with the St.Venant-Kirchhoff material
//! ([`del_geo_core::tri3_cst`]) and the bending is the DKT element
//! ([`del_geo_core::tri3_dkt::wdwddw_shell_bending`]).
//!
//! Each vertex has a position and a director, i.e., a unit vector normal to the undeformed
//! mid-surface. The unknowns of a vertex are `[x, omega]`: the displacement and the axis-angle vector
//! that rotates the *current* director as `d <- R(omega) * d`. Both of them are obtained by
//! minimizing the incremental potential (elastic + inertia - external work) by the Newton's method.
//! Since `omega` is reset to zero in every iteration, there is no singularity for a large rotation.

use crate::sparse_solver::sparse_ilu;
use crate::sparse_solver::sparse_square::MatrixOwned;
use del_geo_core::vec3::Vec3;

/// undeformed shape and material of a shell
pub struct Shell<T> {
    pub tri2vtx: Vec<[usize; 3]>,
    pub vtx2xyz_ini: Vec<[T; 3]>,
    /// unit vectors normal to the undeformed mid-surface
    pub vtx2director_ini: Vec<[T; 3]>,
    /// thickness
    pub thick: T,
    /// Young's modulus
    pub young: T,
    /// Poisson's ratio (plane stress is assumed)
    pub poisson: T,
    /// mass per volume
    pub density: T,
}

/// deformed shape of a shell
#[derive(Clone, Debug)]
pub struct Pose<T> {
    pub vtx2xyz: Vec<[T; 3]>,
    pub vtx2director: Vec<[T; 3]>,
}

impl<T> Pose<T>
where
    T: num_traits::Float + std::fmt::Debug,
{
    /// move the vertices and rotate the directors by `scale * vtx2dof`
    ///
    /// * `vtx2dof` - displacement and axis-angle vector `[x, omega]`
    pub fn updated(&self, vtx2dof: &[[T; 6]], scale: T) -> Self {
        let vtx2xyz = self
            .vtx2xyz
            .iter()
            .zip(vtx2dof)
            .map(|(p, u)| del_geo_core::vec3::axpy(scale, &[u[0], u[1], u[2]], p))
            .collect();
        let vtx2director = self
            .vtx2director
            .iter()
            .zip(vtx2dof)
            .map(|(d, u)| {
                let omega = [u[3], u[4], u[5]].scale(scale);
                let rot = del_geo_core::vec3::to_mat3_from_axisangle_vec(&omega);
                // the normalization is for avoiding the accumulation of the round-off error
                del_geo_core::mat3_col_major::mult_vec(&rot, d).normalize()
            })
            .collect();
        Self {
            vtx2xyz,
            vtx2director,
        }
    }

    /// `sum_i coeff_i * pose_i` for the positions and for the directors (not normalized)
    fn linear_combination(terms: &[(T, &Self)]) -> Self {
        let combine = |field: fn(&Self) -> &Vec<[T; 3]>| {
            let mut res = vec![[T::zero(); 3]; field(terms[0].1).len()];
            for (coeff, pose) in terms {
                crate::vtx2xn::add_scaled_vector(&mut res, *coeff, field(pose));
            }
            res
        };
        Self {
            vtx2xyz: combine(|p| &p.vtx2xyz),
            vtx2director: combine(|p| &p.vtx2director),
        }
    }
}

/// potential of the inertia `0.5 * coeff * |pose - target|^2` weighted by the lumped mass
pub struct Inertia<T> {
    /// inverse of the squared time step (with a factor depending on the time integration)
    pub coeff: T,
    /// positions and directors after the step without any force. The directors are not normalized
    pub target: Pose<T>,
    /// lumped mass for the position and the director. See [`Shell::vtx2mass_lumped`]
    pub vtx2mass: Vec<[T; 2]>,
}

impl<T> Shell<T>
where
    T: num_traits::Float + std::fmt::Debug + std::ops::AddAssign + std::ops::MulAssign,
{
    /// undeformed shape
    pub fn pose_ini(&self) -> Pose<T> {
        Pose {
            vtx2xyz: self.vtx2xyz_ini.clone(),
            vtx2director: self.vtx2director_ini.clone(),
        }
    }

    /// lumped mass `[m, m * thick^2 / 12]` for the velocities of the position and the director
    pub fn vtx2mass_lumped(&self) -> Vec<[T; 2]> {
        let twelve = T::from(12).unwrap();
        crate::trimesh3::vtx2area(crate::trimesh3::TriMesh3Ref {
            tri2vtx: &self.tri2vtx,
            vtx2xyz: &self.vtx2xyz_ini,
        })
        .into_iter()
        .map(|area| {
            let m = area * self.thick * self.density;
            [m, m * self.thick * self.thick / twelve]
        })
        .collect()
    }

    /// matrix for the hessian where the sparsity pattern is set and the values are zero
    pub fn new_matrix(&self) -> MatrixOwned<[T; 36], usize> {
        let (vtx2idx, idx2vtx) =
            crate::vtx2vtx::from_uniform_mesh(&self.tri2vtx, self.vtx2xyz_ini.len(), false);
        MatrixOwned::<[T; 36], usize>::from_vtx2vtx(&vtx2idx, &idx2vtx)
    }

    /// add the gradient and hessian of the elastic energy and return the energy
    ///
    /// The derivatives are w.r.t. `[x, omega]` at `omega = 0`.
    /// * `is_spd_projection` - make the element hessian positive semi-definite
    pub fn add_wdwddw_elastic(
        &self,
        pose: &Pose<T>,
        is_spd_projection: bool,
        vtx2dw: &mut [[T; 6]],
        ddw: &mut MatrixOwned<[T; 36], usize>,
    ) -> T {
        let one = T::one();
        // Lamé parameters for the plane stress
        let lambda = self.young * self.poisson / (one - self.poisson * self.poisson);
        let myu = self.young / ((one + one) * (one + self.poisson));
        let mut w = T::zero();
        let mut col2idx = Vec::<usize>::new();
        for node2vtx in &self.tri2vtx {
            let p_ini = node2vtx.map(|i_vtx| self.vtx2xyz_ini[i_vtx]);
            let d_ini = node2vtx.map(|i_vtx| self.vtx2director_ini[i_vtx]);
            let p_def = node2vtx.map(|i_vtx| pose.vtx2xyz[i_vtx]);
            let d_def = node2vtx.map(|i_vtx| pose.vtx2director[i_vtx]);
            let (w_b, mut dw_e, mut ddw_e) = del_geo_core::tri3_dkt::wdwddw_shell_bending(
                &p_ini,
                &d_ini,
                &p_def,
                &d_def,
                self.thick,
                self.young,
                self.poisson,
                is_spd_projection,
            );
            // the energy of the membrane is per unit thickness
            let (w_m, dw_m, ddw_m) = del_geo_core::tri3_cst::wdwddw_stvk(
                &p_ini,
                &p_def,
                lambda * self.thick,
                myu * self.thick,
                is_spd_projection,
            );
            w += w_b + w_m;
            for (i_node, i) in itertools::iproduct!(0..3, 0..3) {
                dw_e[i_node][i] += dw_m[i_node][i];
                for (j_node, j) in itertools::iproduct!(0..3, 0..3) {
                    ddw_e[i_node][j_node][i + 6 * j] += ddw_m[i_node][j_node][i + 3 * j];
                }
            }
            for (&i_vtx, dw) in node2vtx.iter().zip(&dw_e) {
                del_geo_core::vecn::add_in_place(&mut vtx2dw[i_vtx], dw);
            }
            ddw.merge(&ddw_e, node2vtx, &mut col2idx);
        }
        w
    }
}

/// add the gradient and hessian of the potential of the inertia and return the potential
///
/// The derivatives are w.r.t. `[x, omega]` at `omega = 0`.
pub fn add_wdwddw_inertia<T>(
    inertia: &Inertia<T>,
    pose: &Pose<T>,
    vtx2dw: &mut [[T; 6]],
    vtx2ddw: &mut [[T; 36]],
) -> T
where
    T: num_traits::Float + std::ops::AddAssign,
{
    let half = T::one() / (T::one() + T::one());
    let mut w = T::zero();
    for (i_vtx, mass) in inertia.vtx2mass.iter().enumerate() {
        let [km, kd] = mass.map(|m| m * inertia.coeff);
        let dx = pose.vtx2xyz[i_vtx].sub(&inertia.target.vtx2xyz[i_vtx]);
        let (d, d_trg) = (
            &pose.vtx2director[i_vtx],
            &inertia.target.vtx2director[i_vtx],
        );
        let dd = d.sub(d_trg);
        w += half * (km * dx.squared_norm() + kd * dd.squared_norm());
        // `|d - d_trg|^2 = const - 2 * d * d_trg` because the length of the director is fixed
        let dw_omega = d_trg.cross(d).scale(kd);
        let cos = d.dot(d_trg);
        for i in 0..3 {
            vtx2dw[i_vtx][i] += km * dx[i];
            vtx2dw[i_vtx][3 + i] += dw_omega[i];
            vtx2ddw[i_vtx][i * 7] += km;
            vtx2ddw[i_vtx][(3 + i) * 7] += kd * cos;
            for j in 0..3 {
                vtx2ddw[i_vtx][3 + i + 6 * (3 + j)] +=
                    -kd * half * (d[i] * d_trg[j] + d_trg[i] * d[j]);
            }
        }
    }
    w
}

/// external load on the vertices
#[derive(Clone, Debug)]
pub struct Load<T> {
    /// force whose direction is fixed in the space (i.e., dead load)
    pub vtx2force: Vec<[T; 3]>,
    /// moment around an axis fixed in the space. The length of the vector is the magnitude
    ///
    /// The potential is `-|moment| * phi` where `phi` is the angle of the director around the axis,
    /// so the moment is conservative. The director should not be parallel to the axis.
    ///
    /// The shell cannot receive the moment around the director. Hence, if the director is free to
    /// tilt toward the axis, a large moment can cause the out-of-plane buckling.
    pub vtx2moment: Vec<[T; 3]>,
}

impl<T> Load<T>
where
    T: num_traits::Float + std::ops::AddAssign,
{
    /// add the gradient and hessian of the potential of the load and return the potential
    ///
    /// The derivatives are w.r.t. `[x, omega]` at `omega = 0`.
    /// * `pose_ref` - pose where the potential is zero. The rotation of the directors
    ///   from this pose should be less than the half turn, because the angle is `-pi < phi <= pi`
    pub fn add_wdwddw(
        &self,
        pose: &Pose<T>,
        pose_ref: &Pose<T>,
        vtx2dw: &mut [[T; 6]],
        vtx2ddw: &mut [[T; 36]],
    ) -> T {
        let mut w = T::zero();
        for (i_vtx, force) in self.vtx2force.iter().enumerate() {
            w += -force.dot(&pose.vtx2xyz[i_vtx].sub(&pose_ref.vtx2xyz[i_vtx]));
            for i in 0..3 {
                vtx2dw[i_vtx][i] += -force[i];
            }
        }
        for (i_vtx, moment) in self.vtx2moment.iter().enumerate() {
            let magnitude = moment.norm();
            if magnitude.is_zero() {
                continue;
            }
            let axis = moment.scale(T::one() / magnitude);
            let (phi, dphi, ddphi) = rotation_angle_around_axis(
                &axis,
                &pose_ref.vtx2director[i_vtx],
                &pose.vtx2director[i_vtx],
            );
            w += -magnitude * phi;
            for i in 0..3 {
                vtx2dw[i_vtx][3 + i] += -magnitude * dphi[i];
                for j in 0..3 {
                    vtx2ddw[i_vtx][3 + i + 6 * (3 + j)] += -magnitude * ddphi[i][j];
                }
            }
        }
        w
    }
}

/// Angle between two unit vectors `d_ref` and `d` around an axis, and its derivatives
///
/// The vectors are projected on the plane orthogonal to the axis.
/// * `axis` - unit vector, which should not be parallel to `d_ref` and `d`
///
/// # return
/// `(phi, dphi, ddphi)`: angle `-pi < phi <= pi`, its gradient and hessian w.r.t. the axis-angle vector
/// `omega` that rotates `d` as `R(omega) * d`. The derivatives are evaluated at `omega = 0`
fn rotation_angle_around_axis<T>(
    axis: &[T; 3],
    d_ref: &[T; 3],
    d: &[T; 3],
) -> (T, [T; 3], [[T; 3]; 3])
where
    T: num_traits::Float,
{
    let two = T::one() + T::one();
    let ex = del_geo_core::vec3::orthogonalize(axis, d_ref).normalize();
    let ey = axis.cross(&ex);
    let phi = d.dot(&ey).atan2(d.dot(&ex));
    let c = axis.dot(d);
    let sq_inv = T::one() / (T::one() - c * c);
    let g = axis.sub(&d.scale(c)).scale(sq_inv);
    // The hessian is the symmetric part of the derivative of `g`.
    // `b` is the derivative of `c`
    let b = d.cross(axis);
    let h = g.scale(two * c).sub(d).scale(sq_inv);
    let ddphi = std::array::from_fn(|i| std::array::from_fn(|j| (h[i] * b[j] + b[i] * h[j]) / two));
    (phi, g, ddphi)
}

/// The rotation around the director does not change the potential.
/// Add the stiffness for this rotation to make the hessian regular. This does not change the solution
fn add_drilling_stiffness<T>(vtx2director: &[[T; 3]], vtx2ddw: &mut [[T; 36]])
where
    T: num_traits::Float + std::ops::AddAssign,
{
    let half = T::one() / (T::one() + T::one());
    for (d, ddw) in vtx2director.iter().zip(vtx2ddw) {
        let stiff = half * (ddw[21] + ddw[28] + ddw[35]).abs();
        for (i, j) in itertools::iproduct!(0..3, 0..3) {
            ddw[3 + i + 6 * (3 + j)] += stiff * d[i] * d[j];
        }
    }
}

/// solve the linear system for the descent direction. `None` if the matrix is not positive definite
fn solve_newton_direction<T>(
    mat: &MatrixOwned<[T; 36], usize>,
    ilu: &mut sparse_ilu::Preconditioner<[T; 36]>,
    vtx2dw: &[[T; 6]],
) -> Option<Vec<[T; 6]>>
where
    T: num_traits::Float + std::fmt::Debug,
{
    sparse_ilu::copy_value(ilu, mat);
    sparse_ilu::decompose::<T, 6, 36>(ilu).ok()?;
    // The right-hand side is normalized because the CG solver returns zero for a tiny one
    let norm = crate::vtx2xn::dot(vtx2dw, vtx2dw).sqrt();
    let mut rhs: Vec<_> = vtx2dw.iter().map(|r| r.map(|v| -v / norm)).collect();
    let mut vtx2dir = vec![];
    let conv_ratio_tol = T::epsilon().sqrt();
    let hist = crate::sparse_solver::cg::preconditioned_conjugate_gradient(
        &mut rhs,
        &mut vtx2dir,
        &mut vec![],
        &mut vec![],
        conv_ratio_tol,
        2000,
        mat,
        ilu,
    );
    let is_converged = *hist.last()? < conv_ratio_tol * hist[0];
    let slope = crate::vtx2xn::dot(&vtx2dir, vtx2dw);
    if !is_converged || slope.is_nan() || slope >= T::zero() {
        return None;
    }
    vtx2dir.iter_mut().for_each(|d| *d = d.map(|v| v * norm));
    Some(vtx2dir)
}

/// find the pose which minimizes the (incremental) potential by the Newton's method with the
/// back-tracking line search
///
/// * `pose` - input: initial guess, output: solution
/// * `inertia` - potential of the inertia. `None` for the static equilibrium
/// * `load` - external load. The directors should rotate less than the half turn from the initial guess
/// * `vtx2isfix` - the DoF `[x, omega]` is fixed if the flag is not zero
/// * `tol_residual` - the iteration stops if the norm of the gradient is smaller than this
///
/// # Return
/// the number of the Newton iterations. `Err` if the iteration does not converge
pub fn minimize_potential<T>(
    shell: &Shell<T>,
    pose: &mut Pose<T>,
    inertia: Option<&Inertia<T>>,
    load: &Load<T>,
    vtx2isfix: &[[i32; 6]],
    tol_residual: T,
    max_iter: usize,
) -> Result<usize, String>
where
    T: num_traits::Float + std::fmt::Debug + std::ops::AddAssign + std::ops::MulAssign,
{
    let half = T::one() / (T::one() + T::one());
    let armijo = T::from(1.0e-4).unwrap();
    let pose_ref = pose.clone();
    let eval = |pose: &Pose<T>, is_spd: bool, mat: &mut MatrixOwned<[T; 36], usize>| {
        mat.set_zero();
        let mut vtx2dw = vec![[T::zero(); 6]; pose.vtx2xyz.len()];
        let mut w = shell.add_wdwddw_elastic(pose, is_spd, &mut vtx2dw, mat);
        if let Some(inertia) = inertia {
            w += add_wdwddw_inertia(inertia, pose, &mut vtx2dw, &mut mat.row2val);
        }
        w += load.add_wdwddw(pose, &pose_ref, &mut vtx2dw, &mut mat.row2val);
        add_drilling_stiffness(&pose.vtx2director, &mut mat.row2val);
        crate::vtx2xn::set_fixed(&mut vtx2dw, vtx2isfix);
        mat.set_fixed(T::one(), vtx2isfix);
        (w, vtx2dw)
    };
    let mut mat = shell.new_matrix();
    let mut ilu = sparse_ilu::Preconditioner::<[T; 36]>::new();
    ilu.initialize_iluk(&mat, 1);
    let (mut w, mut vtx2dw) = eval(pose, false, &mut mat);
    for i_iter in 0..max_iter {
        let norm = crate::vtx2xn::dot(&vtx2dw, &vtx2dw).sqrt();
        if norm < tol_residual {
            return Ok(i_iter);
        }
        let vtx2dir = match solve_newton_direction(&mat, &mut ilu, &vtx2dw) {
            Some(vtx2dir) => vtx2dir,
            None => {
                eval(pose, true, &mut mat);
                solve_newton_direction(&mat, &mut ilu, &vtx2dw)
                    .ok_or("the linear system cannot be solved")?
            }
        };
        let slope = crate::vtx2xn::dot(&vtx2dir, &vtx2dw);
        let mut step = T::one();
        loop {
            let pose_new = pose.updated(&vtx2dir, step);
            let (w_new, vtx2dw_new) = eval(&pose_new, false, &mut mat);
            // Near the convergence, the decrease of the potential is smaller than its rounding error.
            // Then, the decrease of the gradient is checked instead
            let is_rounding = slope.abs() < T::epsilon().sqrt() * w.abs().max(w_new.abs());
            let norm_new = crate::vtx2xn::dot(&vtx2dw_new, &vtx2dw_new).sqrt();
            if w_new <= w + armijo * step * slope || (is_rounding && norm_new < half * norm) {
                *pose = pose_new;
                (w, vtx2dw) = (w_new, vtx2dw_new);
                break;
            }
            step *= half;
            if step < T::epsilon().sqrt() {
                return Err(format!("the line search failed. residual: {norm:?}"));
            }
        }
    }
    Err("the Newton's method did not converge".to_string())
}

/// Time integration of a shell by the 2nd-order backward differentiation formula (BDF2)
///
/// BDF2 is 2nd-order accurate and L-stable: the slow motion is integrated with little dissipation,
/// while the high-frequency vibration of the membrane is damped.
/// The first step is integrated by the backward Euler method.
pub struct DynamicSolver<T> {
    pub pose: Pose<T>,
    /// velocities of the positions and the directors
    pub velo: Pose<T>,
    /// pose and velocity of the previous step
    prev: Option<(Pose<T>, Pose<T>)>,
    vtx2mass: Vec<[T; 2]>,
    dt: T,
}

impl<T> DynamicSolver<T>
where
    T: num_traits::Float + std::fmt::Debug + std::ops::AddAssign + std::ops::MulAssign,
{
    /// The shell is at rest in the undeformed shape
    /// * `dt` - time step, which is constant
    pub fn new(shell: &Shell<T>, dt: T) -> Self {
        let pose = shell.pose_ini();
        let velo = Pose::linear_combination(&[(T::zero(), &pose)]);
        Self {
            pose,
            velo,
            prev: None,
            vtx2mass: shell.vtx2mass_lumped(),
            dt,
        }
    }

    /// Advance one time step. See [`minimize_potential`] for the arguments and the return value
    pub fn step(
        &mut self,
        shell: &Shell<T>,
        load: &Load<T>,
        vtx2isfix: &[[i32; 6]],
        tol_residual: T,
        max_iter: usize,
    ) -> Result<usize, String> {
        let one = T::one();
        // The scheme is `z1 = history(z) + h * dz1/dt` for both `z = pose` and `z = velo`,
        // where `history(z)` is `z0` for the backward Euler and `(4 * z0 - z_prev) / 3` for BDF2
        let (h, hist_pose, hist_velo) = match &self.prev {
            None => (self.dt, self.pose.clone(), self.velo.clone()),
            Some((pose_prev, velo_prev)) => {
                let third = one / T::from(3).unwrap();
                let (a, b) = (T::from(4).unwrap() * third, -third);
                (
                    (one - third) * self.dt,
                    Pose::linear_combination(&[(a, &self.pose), (b, pose_prev)]),
                    Pose::linear_combination(&[(a, &self.velo), (b, velo_prev)]),
                )
            }
        };
        let inertia = Inertia {
            coeff: one / (h * h),
            target: Pose::linear_combination(&[(one, &hist_pose), (h, &hist_velo)]),
            vtx2mass: self.vtx2mass.clone(),
        };
        let mut pose = self.pose.clone();
        let num_iter = minimize_potential(
            shell,
            &mut pose,
            Some(&inertia),
            load,
            vtx2isfix,
            tol_residual,
            max_iter,
        )?;
        let velo = Pose::linear_combination(&[(one / h, &pose), (-one / h, &hist_pose)]);
        self.prev = Some((
            std::mem::replace(&mut self.pose, pose),
            std::mem::replace(&mut self.velo, velo),
        ));
        Ok(num_iter)
    }

    /// kinetic energy including the rotation of the directors
    pub fn kinetic_energy(&self) -> T {
        let half = T::one() / (T::one() + T::one());
        let mut w = T::zero();
        for (i_vtx, mass) in self.vtx2mass.iter().enumerate() {
            w += half * mass[0] * self.velo.vtx2xyz[i_vtx].squared_norm();
            w += half * mass[1] * self.velo.vtx2director[i_vtx].squared_norm();
        }
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEN: f64 = 10.0;
    const WIDTH: f64 = 2.0;

    /// the same cantilever as the static tests in [`crate::trimesh2_plate_bending`]
    struct Cantilever {
        shell: Shell<f64>,
        vtx2isfix: Vec<[i32; 6]>,
        /// downward force distributed on the edge at `x = LEN`, whose sum is one
        vtx2unitforce: Vec<[f64; 3]>,
        i_vtx_tip: usize,
        /// bending stiffness as a beam
        bending: f64,
    }

    impl Cantilever {
        fn new(thick: f64, [nx, ny]: [usize; 2]) -> Self {
            let (quad2vtx, vtx2xy) = crate::quadmesh::from_grid::<f64>(nx, ny);
            let vtx2xyz_ini: Vec<_> = vtx2xy
                .iter()
                .map(|p| [p[0] * LEN / nx as f64, p[1] * WIDTH / ny as f64, 0.])
                .collect();
            let num_vtx = vtx2xyz_ini.len();
            let young = 1000.0;
            let shell = Shell {
                tri2vtx: crate::tri2vtx::from_quad_mesh(&quad2vtx),
                vtx2xyz_ini,
                vtx2director_ini: vec![[0., 0., 1.]; num_vtx],
                thick,
                young,
                poisson: 0.0, // the beam theory is exact for the plate
                density: 1.0,
            };
            let mut vtx2isfix = vec![[0; 6]; num_vtx];
            for iy in 0..ny + 1 {
                vtx2isfix[iy * (nx + 1)] = [1; 6];
            }
            let mut vtx2unitforce = vec![[0f64; 3]; num_vtx];
            for iy in 0..ny {
                for i_vtx in [iy * (nx + 1) + nx, (iy + 1) * (nx + 1) + nx] {
                    vtx2unitforce[i_vtx][2] -= 0.5 / ny as f64;
                }
            }
            Self {
                shell,
                vtx2isfix,
                vtx2unitforce,
                i_vtx_tip: (ny / 2) * (nx + 1) + nx,
                bending: young * WIDTH * thick.powi(3) / 12.0,
            }
        }

        /// downward force and upward bending moment on the edge at `x = LEN`
        fn tip_load(&self, force: f64, moment: f64) -> Load<f64> {
            Load {
                vtx2force: self.vtx2unitforce.iter().map(|f| f.scale(force)).collect(),
                vtx2moment: self
                    .vtx2unitforce
                    .iter()
                    .map(|f| [0., f[2] * moment, 0.])
                    .collect(),
            }
        }

        /// `[x, z]` displacement of the tip
        fn tip_displacement(&self, pose: &Pose<f64>) -> [f64; 2] {
            let u = pose.vtx2xyz[self.i_vtx_tip].sub(&self.shell.vtx2xyz_ini[self.i_vtx_tip]);
            [u[0], u[2]]
        }

        fn elastic_energy(&self, pose: &Pose<f64>) -> f64 {
            let mut vtx2dw = vec![[0f64; 6]; pose.vtx2xyz.len()];
            let mut mat = self.shell.new_matrix();
            self.shell
                .add_wdwddw_elastic(pose, false, &mut vtx2dw, &mut mat)
        }
    }

    /// `[x, z]` displacement of the tip of the inextensible beam under the dead load (elastica)
    ///
    /// The angle of the tangent satisfies `theta'' = -load * cos(theta)`, `theta(0) = 0` and
    /// `theta'(1) = 0`, where the length is one and `load = force * LEN^2 / bending`.
    fn elastica_tip_displacement(load: f64) -> [f64; 2] {
        // integrate `[theta, theta', x, z]` from the clamped end by the Runge-Kutta method
        let shoot = |curvature: f64| {
            let n = 1000;
            let h = 1.0 / n as f64;
            let deriv = |s: &[f64; 4]| [s[1], -load * s[0].cos(), s[0].cos(), -s[0].sin()];
            let mut s = [0., curvature, 0., 0.];
            for _ in 0..n {
                let add = |k: &[f64; 4], a: f64| std::array::from_fn(|i| s[i] + a * k[i]);
                let k0 = deriv(&s);
                let k1 = deriv(&add(&k0, 0.5 * h));
                let k2 = deriv(&add(&k1, 0.5 * h));
                let k3 = deriv(&add(&k2, h));
                s = std::array::from_fn(|i| {
                    s[i] + h / 6. * (k0[i] + 2. * k1[i] + 2. * k2[i] + k3[i])
                });
            }
            s
        };
        let (mut lo, mut hi) = (0., load);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if shoot(mid)[1] > 0. {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let s = shoot(hi);
        [(s[2] - 1.) * LEN, s[3] * LEN]
    }

    /// compare the static equilibrium with the elastica from small to large deflections
    #[test]
    fn test_static_large_deflection() {
        // Table in Bisshopp, K.E. & Drucker, D.C. (1945). "Large deflection of cantilever beams"
        let [_, z] = elastica_tip_displacement(1.0);
        assert!((z / LEN + 0.3017).abs() < 1.0e-3, "{z}");
        for load in [0.01, 1.0, 5.0] {
            let [x_ana, z_ana] = elastica_tip_displacement(load);
            let errs = [2, 4].map(|ny| {
                let beam = Cantilever::new(0.1, [5 * ny, ny]);
                let force = load * beam.bending / (LEN * LEN);
                let mut pose = beam.shell.pose_ini();
                let num_iter = minimize_potential(
                    &beam.shell,
                    &mut pose,
                    None,
                    &beam.tip_load(force, 0.),
                    &beam.vtx2isfix,
                    1.0e-6 * force,
                    200,
                )
                .unwrap();
                let [x, z] = beam.tip_displacement(&pose);
                assert!(num_iter < 100);
                (x - x_ana).hypot(z - z_ana) / z_ana.abs()
            });
            println!("load: {load}, elastica: {x_ana} {z_ana}, relative errors: {errs:?}");
            assert!(errs[0] > 2.5 * errs[1]);
            assert!(errs[1] < 0.002);
        }
    }

    /// motion of the cantilever from the rest
    ///
    /// * `load` - load at the step
    /// * `name` - name of the output files: OBJ for the initial shape and PC2 for the motion
    ///
    /// # Return
    /// pose and kinetic energy of each step including the initial state
    fn simulate(
        beam: &Cantilever,
        load: impl Fn(usize) -> Load<f64>,
        tol_residual: f64,
        dt: f64,
        num_step: usize,
        name: Option<&str>,
    ) -> anyhow::Result<Vec<(Pose<f64>, f64)>> {
        let mut solver = DynamicSolver::new(&beam.shell, dt);
        let mut cache = match name {
            None => None,
            Some(name) => {
                let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
                std::fs::create_dir_all(path_dir_out)?;
                crate::io_wavefront_obj::save_tri2vtx_vtx2xyz(
                    path_dir_out.join(format!("{name}.obj")),
                    &beam.shell.tri2vtx,
                    &solver.pose.vtx2xyz,
                )?;
                let path = path_dir_out.join(format!("{name}.pc2"));
                let mut cache =
                    crate::io_pc2::Writer::new(path, solver.pose.vtx2xyz.len(), 1.0, 1.0)?;
                cache.write_frame(solver.pose.vtx2xyz.as_flattened())?;
                Some(cache)
            }
        };
        let mut history = vec![(solver.pose.clone(), 0f64)];
        let mut max_iter = 0;
        for i_step in 1..=num_step {
            let num_iter = solver
                .step(
                    &beam.shell,
                    &load(i_step),
                    &beam.vtx2isfix,
                    tol_residual,
                    50,
                )
                .map_err(anyhow::Error::msg)?;
            max_iter = max_iter.max(num_iter);
            history.push((solver.pose.clone(), solver.kinetic_energy()));
            if let Some(cache) = &mut cache {
                cache.write_frame(solver.pose.vtx2xyz.as_flattened())?;
            }
        }
        if let Some(cache) = cache {
            cache.finish()?;
        }
        println!("maximum Newton iterations: {max_iter}");
        assert!(max_iter < 20);
        Ok(history)
    }

    /// period of the first mode in the Euler-Bernoulli beam theory
    fn period_beam(beam: &Cantilever) -> f64 {
        let mass = beam.shell.density * beam.shell.thick * WIDTH; // per unit length
        let omega = 1.8751f64.powi(2) * (beam.bending / (mass * LEN.powi(4))).sqrt();
        std::f64::consts::TAU / omega
    }

    /// compare the vibration with the modal superposition of the Euler-Bernoulli beam
    #[test]
    fn test_dynamic_small_deflection() -> anyhow::Result<()> {
        let beam = Cantilever::new(0.1, [10, 2]);
        let load = 0.01; // `force * LEN^2 / bending`
        let force = load * beam.bending / (LEN * LEN);
        let period = period_beam(&beam);
        let dt = period / 80.;
        let tip_load = |_| beam.tip_load(force, 0.);
        let history = simulate(&beam, tip_load, 1.0e-7 * force, dt, 100, None)?;
        let err_max = history
            .iter()
            .enumerate()
            .map(|(i_step, (pose, _))| {
                let tip = beam.tip_displacement(pose);
                let phase = std::f64::consts::TAU * i_step as f64 * dt / period;
                let betas = [1.87510f64, 4.69409, 7.85476, 10.99554];
                let z: f64 = betas
                    .iter()
                    .map(|b| 4. / b.powi(4) * (1. - (phase * (b / betas[0]).powi(2)).cos()))
                    .sum();
                (tip[1] + load * LEN * z).abs()
            })
            .fold(0., f64::max);
        // the vibration is between zero and twice of the static deflection
        let err = err_max / (2. * load * LEN / 3.);
        println!("relative error: {err}");
        assert!(err < 0.05);
        Ok(())
    }

    /// The deflection reaches 78% of the length.
    /// The initial shape is saved as an OBJ file and the history of the vertices as a PC2 file.
    #[test]
    fn test_dynamic_large_deflection() -> anyhow::Result<()> {
        let beam = Cantilever::new(0.1, [10, 2]);
        let force = 2.0 * beam.bending / (LEN * LEN);
        let period = period_beam(&beam); // of the small vibration
        let dissipations = [60, 120].map(|num_step_per_period| {
            let dt = period / num_step_per_period as f64;
            let history = simulate(
                &beam,
                |_| beam.tip_load(force, 0.),
                1.0e-7 * force,
                dt,
                num_step_per_period,
                Some(&format!(
                    "trimesh3_shell_dynamic_cantilever_{num_step_per_period}"
                )),
            )
            .unwrap();
            let kinetic_max = history.iter().map(|h| h.1).fold(0., f64::max);
            let step2tip: Vec<_> = history
                .iter()
                .map(|(pose, _)| beam.tip_displacement(pose))
                .collect();
            let step2energy: Vec<_> = history
                .iter()
                .map(|(pose, kinetic)| {
                    let work: f64 = beam
                        .vtx2unitforce
                        .iter()
                        .zip(pose.vtx2xyz.iter().zip(&beam.shell.vtx2xyz_ini))
                        .map(|(f, (p, q))| force * f.dot(&p.sub(q)))
                        .sum();
                    kinetic + beam.elastic_energy(pose) - work
                })
                .collect();
            // The largest deflection and its time are compared with the ones of an inextensible beam
            // computed by another method (40 rigid links connected by the torsional springs)
            let (i_step, [x, z]) = step2tip
                .iter()
                .enumerate()
                .min_by(|a, b| a.1[1].total_cmp(&b.1[1]))
                .unwrap();
            let time = i_step as f64 / num_step_per_period as f64;
            println!("largest deflection: {x} {z} at {time} period");
            assert!((z + 7.765).abs() < 0.01 * 7.765);
            assert!((x + 5.252).abs() < 0.05 * 5.252);
            assert!((time - 0.410).abs() < 0.02);
            // the beam swings back to almost the initial shape
            let z_back = step2tip[i_step..]
                .iter()
                .fold(f64::MIN, |m, tip| m.max(tip[1]));
            assert!(z_back < 0. && z_back > -0.05 * LEN, "{z_back}");
            // The total energy never exceeds the one at the initial state, which is zero.
            // BDF2 does not guarantee the decrease in each step, but the increase should be small
            let increase_max = step2energy
                .windows(2)
                .map(|e| e[1] - e[0])
                .fold(f64::MIN, f64::max);
            println!(
                "maximum energy increase in a step: {}",
                increase_max / kinetic_max
            );
            assert!(step2energy[1..].iter().all(|&e| e < 0.));
            assert!(increase_max < 0.01 * kinetic_max);
            -step2energy.last().unwrap() / kinetic_max
        });
        // the dissipation is numerical, so it decreases with the time step
        println!("dissipated energy / maximum kinetic energy: {dissipations:?}");
        assert!(dissipations[0] < 0.1);
        assert!(dissipations[1] < 0.6 * dissipations[0]);
        Ok(())
    }

    #[test]
    fn test_rotation_angle_around_axis() {
        let axis = [0.3, -0.8, 0.4].normalize();
        let d_ref = [0.5, 0.2, 0.7].normalize();
        let eps = 1.0e-4;
        for i in 0..12 {
            let angle = 0.5 * (i as f64 - 5.5);
            let rot = del_geo_core::vec3::to_mat3_from_axisangle_vec(&axis.scale(angle));
            let d = del_geo_core::mat3_col_major::mult_vec(&rot, &d_ref);
            let (phi, dphi, ddphi) = rotation_angle_around_axis(&axis, &d_ref, &d);
            assert!((phi - angle).abs() < 1.0e-12);
            assert!((dphi.dot(&axis) - 1.).abs() < 1.0e-12);
            let eval = |omega: [f64; 3]| {
                let rot = del_geo_core::vec3::to_mat3_from_axisangle_vec(&omega);
                let d = del_geo_core::mat3_col_major::mult_vec(&rot, &d);
                rotation_angle_around_axis(&axis, &d_ref, &d).0
            };
            let unit = |i: usize| del_geo_core::vec3::basis(i, eps);
            for i in 0..3 {
                let num = (eval(unit(i)) - eval(unit(i).scale(-1.))) / (2. * eps);
                assert!((num - dphi[i]).abs() < 1.0e-6);
                for (j, ddphi_j) in ddphi.iter().enumerate() {
                    let (p, m) = (unit(i).add(&unit(j)), unit(i).sub(&unit(j)));
                    let num = (eval(p) - eval(m) - eval(m.scale(-1.)) + eval(p.scale(-1.)))
                        / (4. * eps * eps);
                    assert!((num - ddphi_j[i]).abs() < 1.0e-5, "{num} {}", ddphi_j[i]);
                }
            }
        }
    }

    /// Roll up the cantilever by the moment at the tip.
    ///
    /// The exact shape is a circular arc of the angle `moment * LEN / bending`, which is the full
    /// circle for the final moment. The moment is smoothly increased and then kept constant.
    ///
    /// The edge at the tip is kept parallel to the y-axis. Otherwise, the cantilever buckles in the
    /// out-of-plane direction before the full circle. (The critical moment is 0.80 times of the
    /// final moment in the linear stability analysis of the rod with this cross section.)
    #[test]
    fn test_dynamic_rollup() {
        use std::f64::consts::TAU;
        let num_step_per_period = 30; // period of the small vibration
        let num_step_ramp = 4 * num_step_per_period;
        let num_step = num_step_ramp + num_step_per_period / 2;
        // ratio of the moment to the final one, whose 1st and 2nd derivatives are continuous
        let ratio = |i_step: usize| {
            let t = (i_step as f64 / num_step_ramp as f64).min(1.);
            t * t * t * (10. + t * (-15. + 6. * t))
        };
        let simulate_rollup = |nx: usize| {
            let ny = 1;
            let mut beam = Cantilever::new(0.1, [nx, ny]);
            for iy in 0..ny + 1 {
                beam.vtx2isfix[iy * (nx + 1) + nx] = [0, 0, 0, 1, 0, 1];
            }
            let moment = TAU * beam.bending / LEN;
            let history = simulate(
                &beam,
                |i_step| beam.tip_load(0., moment * ratio(i_step)),
                1.0e-7 * moment,
                period_beam(&beam) / num_step_per_period as f64,
                num_step,
                Some(&format!("trimesh3_shell_dynamic_rollup_{nx}")),
            )
            .unwrap();
            let (pose, kinetic) = history.last().unwrap();
            // the largest distance from the exact position on the circle
            let radius = LEN / TAU;
            let err_position = beam
                .shell
                .vtx2xyz_ini
                .iter()
                .zip(&pose.vtx2xyz)
                .map(|(p, q)| {
                    let (sin, cos) = (p[0] / radius).sin_cos();
                    q.sub(&[radius * sin, p[1], radius * (1. - cos)]).norm()
                })
                .fold(0., f64::max)
                / LEN;
            let energy = 0.5 * moment * TAU; // elastic energy of the full circle
            let err_energy = (beam.elastic_energy(pose) / energy - 1.).abs();
            println!(
                "nx: {nx}, relative error of position: {err_position}, elastic energy: {err_energy}, \
                 kinetic energy: {}, tip displacement: {:?}",
                kinetic / energy,
                beam.tip_displacement(pose)
            );
            assert!(kinetic / energy < 1.0e-3);
            (err_position, err_energy)
        };
        let errs = std::thread::scope(|scope| {
            [20, 40]
                .map(|nx| scope.spawn(move || simulate_rollup(nx)))
                .map(|handle| handle.join().unwrap())
        });
        assert!(errs[0].0 > 2.5 * errs[1].0);
        assert!(errs[1].0 < 0.01);
        assert!(errs[1].1 < 0.01);
    }
}
