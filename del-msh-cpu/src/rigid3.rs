//! dynamics of a 3D rigid body
//!
//! The angular velocity `omega`, the inertia tensor and the external force and torque are
//! expressed in the body-fixed frame whose origin is the center of mass.
//! The rotation matrix `rot` (column major) maps the body-fixed frame to the world frame.
//!
//! The equations of motion are
//! - `m dv/dt = R F`
//! - `I dω/dt = (I ω) × ω + T` (Euler's equation)
//! - `dx/dt = v`
//! - `dR/dt = R [ω]×`

use del_geo_core::mat3_col_major::Mat3ColMajor;
use del_geo_core::vec3::Vec3;

/// mass and inertia tensor of a rigid body
#[derive(Clone, Debug)]
pub struct RigidBodyInertia<Real> {
    pub mass: Real,
    /// inertia tensor around the center of mass in the body-fixed frame
    pub irot: [Real; 9],
    /// inverse of `irot`
    pub irot_inv: [Real; 9],
}

impl<Real> RigidBodyInertia<Real>
where
    Real: num_traits::Float,
{
    /// Returns `None` if the inertia tensor is not invertible
    pub fn new(mass: Real, irot: [Real; 9]) -> Option<Self> {
        let irot_inv = irot.try_inverse()?;
        Some(Self {
            mass,
            irot,
            irot_inv,
        })
    }

    /// solid ellipsoid with uniform density whose principal axes are the xyz-axes
    pub fn from_ellipsoid(mass: Real, radii: &[Real; 3]) -> Option<Self> {
        let [a2, b2, c2] = radii.map(|r| r * r);
        let s = mass / Real::from(5).unwrap();
        let irot = [s * (b2 + c2), s * (c2 + a2), s * (a2 + b2)];
        Self::new(mass, <[Real; 9]>::from_diagonal(&irot))
    }
}

/// position, rotation and velocity of a rigid body
#[derive(Clone, Debug)]
pub struct RigidBodyState<Real> {
    /// center of mass in the world frame
    pub pos: [Real; 3],
    /// rotation from the body-fixed frame to the world frame (column major)
    pub rot: [Real; 9],
    /// velocity of the center of mass in the world frame
    pub velo: [Real; 3],
    /// angular velocity in the body-fixed frame
    pub omega: [Real; 3],
}

/// time derivative of [`RigidBodyState`]
struct Rate<Real> {
    velo: [Real; 3],
    omega: [Real; 3],
    pos: [Real; 3],
    /// derivative of the rotation vector `θ` where `R(t) = R(0) exp([θ(t)]×)`
    theta: [Real; 3],
}

impl<Real> RigidBodyState<Real>
where
    Real: num_traits::Float + std::fmt::Debug,
{
    pub fn transform_position(&self, p: &[Real; 3]) -> [Real; 3] {
        self.rot.mult_vec(p).add(&self.pos)
    }

    /// angular momentum around the center of mass in the world frame
    pub fn angular_momentum(&self, inertia: &RigidBodyInertia<Real>) -> [Real; 3] {
        self.rot.mult_vec(&inertia.irot.mult_vec(&self.omega))
    }

    /// sum of the translational and rotational kinetic energy
    pub fn kinetic_energy(&self, inertia: &RigidBodyInertia<Real>) -> Real {
        let half = Real::from(0.5).unwrap();
        half * inertia.mass * self.velo.squared_norm()
            + half * self.omega.dot(&inertia.irot.mult_vec(&self.omega))
    }

    /// * `theta` - rotation vector from the beginning of the time step to this state
    fn rate<F>(&self, theta: &[Real; 3], inertia: &RigidBodyInertia<Real>, force: &F) -> Rate<Real>
    where
        F: Fn(&Self) -> ([Real; 3], [Real; 3]),
    {
        let (f, t) = force(self);
        let gyro = inertia.irot.mult_vec(&self.omega).cross(&self.omega);
        // Averaging `omega` over the stages is only second order because rotations do not commute.
        // The inverse of the differential of the exponential map recovers the fourth order.
        let c1 = theta.cross(&self.omega);
        let c2 = theta.cross(&c1);
        Rate {
            velo: self.rot.mult_vec(&f).scale(inertia.mass.recip()),
            omega: inertia.irot_inv.mult_vec(&gyro.add(&t)),
            pos: self.velo,
            theta: self
                .omega
                .add(&c1.scale(Real::from(0.5).unwrap()))
                .add(&c2.scale(Real::from(12).unwrap().recip())),
        }
    }

    /// advance the state with a constant rate. The rotation vector of the step is also returned
    fn advance(&self, dt: Real, rate: &Rate<Real>) -> (Self, [Real; 3]) {
        let theta = rate.theta.scale(dt);
        let rot = del_geo_core::mat3_col_major::from_axisangle_vec(&theta);
        let state = Self {
            pos: self.pos.add(&rate.pos.scale(dt)),
            rot: self.rot.mult_mat_col_major(&rot),
            velo: self.velo.add(&rate.velo.scale(dt)),
            omega: self.omega.add(&rate.omega.scale(dt)),
        };
        (state, theta)
    }

    /// time integration with the forward Euler method (first order)
    /// * `force` - returns the force and the torque in the body-fixed frame
    pub fn step_forward_euler<F>(
        &self,
        dt: Real,
        inertia: &RigidBodyInertia<Real>,
        force: F,
    ) -> Self
    where
        F: Fn(&Self) -> ([Real; 3], [Real; 3]),
    {
        let rate = self.rate(&[Real::zero(); 3], inertia, &force);
        self.advance(dt, &rate).0
    }

    /// time integration with the Runge-Kutta method (fourth order)
    /// * `force` - returns the force and the torque in the body-fixed frame
    pub fn step_runge_kutta4<F>(&self, dt: Real, inertia: &RigidBodyInertia<Real>, force: F) -> Self
    where
        F: Fn(&Self) -> ([Real; 3], [Real; 3]),
    {
        let two = Real::one() + Real::one();
        let r1 = self.rate(&[Real::zero(); 3], inertia, &force);
        let (s1, theta1) = self.advance(dt / two, &r1);
        let r2 = s1.rate(&theta1, inertia, &force);
        let (s2, theta2) = self.advance(dt / two, &r2);
        let r3 = s2.rate(&theta2, inertia, &force);
        let (s3, theta3) = self.advance(dt, &r3);
        let r4 = s3.rate(&theta3, inertia, &force);
        let sixth = Real::from(6).unwrap().recip();
        let average = |k1: &[Real; 3], k2: &[Real; 3], k3: &[Real; 3], k4: &[Real; 3]| {
            std::array::from_fn(|i| (k1[i] + two * (k2[i] + k3[i]) + k4[i]) * sixth)
        };
        let rate = Rate {
            velo: average(&r1.velo, &r2.velo, &r3.velo, &r4.velo),
            omega: average(&r1.omega, &r2.omega, &r3.omega, &r4.omega),
            pos: average(&r1.pos, &r2.pos, &r3.pos, &r4.pos),
            theta: average(&r1.theta, &r2.theta, &r3.theta, &r4.theta),
        };
        self.advance(dt, &rate).0
    }
}

#[cfg(test)]
mod tests {
    use super::{RigidBodyInertia, RigidBodyState};
    use del_geo_core::mat3_col_major::Mat3ColMajor;
    use del_geo_core::vec3::Vec3;

    const RADII: [f64; 3] = [1.0, 0.6, 0.3];

    fn no_force(_: &RigidBodyState<f64>) -> ([f64; 3], [f64; 3]) {
        ([0.; 3], [0.; 3])
    }

    /// tilted ellipsoid rotating around an axis which is not a principal axis
    fn ellipsoid() -> (RigidBodyInertia<f64>, RigidBodyState<f64>) {
        let inertia = RigidBodyInertia::from_ellipsoid(2.0, &RADII).unwrap();
        let state = RigidBodyState {
            pos: [0.; 3],
            rot: del_geo_core::mat3_col_major::from_bryant_angles(0.3, -0.5, 0.8),
            velo: [0.1, 0.2, -0.1],
            omega: [1.0, 2.0, 0.5],
        };
        (inertia, state)
    }

    /// maximum relative errors of the angular momentum and the energy during the free rotation
    fn conservation_error(dt: f64, time: f64) -> (f64, f64) {
        let (inertia, mut state) = ellipsoid();
        let momentum0 = state.angular_momentum(&inertia);
        let energy0 = state.kinetic_energy(&inertia);
        let (mut err_momentum, mut err_energy) = (0f64, 0f64);
        for _ in 0..(time / dt).round() as usize {
            state = state.step_runge_kutta4(dt, &inertia, no_force);
            let dl = state.angular_momentum(&inertia).sub(&momentum0).norm();
            let de = (state.kinetic_energy(&inertia) - energy0).abs();
            err_momentum = err_momentum.max(dl / momentum0.norm());
            err_energy = err_energy.max(de / energy0);
        }
        // the rotation matrix stays orthonormal
        let rtr = state.rot.transpose().mult_mat_col_major(&state.rot);
        assert!(rtr.sub(&<[f64; 9]>::from_identity()).norm() < 1.0e-10);
        (err_momentum, err_energy)
    }

    #[test]
    fn test_ellipsoid_conservation() {
        let (momentum0, energy0) = conservation_error(0.02, 20.0);
        let (momentum1, energy1) = conservation_error(0.01, 20.0);
        println!("dt=0.02: momentum {momentum0:e}, energy {energy0:e}");
        println!("dt=0.01: momentum {momentum1:e}, energy {energy1:e}");
        assert!(momentum1 < 1.0e-6 && energy1 < 1.0e-6);
        // the error is reduced by 2^4 for the fourth order method
        assert!(momentum0 / momentum1 > 12.0);
        assert!(energy0 / energy1 > 12.0);
    }

    /// The free rotation is not trivial: the rotation axis moves in both frames
    /// while the angular momentum is fixed in the world frame. The motion is saved for Blender.
    #[test]
    fn test_ellipsoid_free_rotation() -> anyhow::Result<()> {
        let path_dir = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir)?;
        let (inertia, mut state) = ellipsoid();
        let mut trimesh3 = crate::trimesh3_primitive::sphere_yup::<usize, f64>(1.0, 32, 32);
        for xyz in trimesh3.vtx2xyz.iter_mut() {
            *xyz = xyz.element_wise_mult(&RADII);
        }
        let deform = |state: &RigidBodyState<f64>| -> Vec<[f64; 3]> {
            let vtx2xyz = trimesh3.vtx2xyz.iter();
            vtx2xyz.map(|p| state.transform_position(p)).collect()
        };
        crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
            path_dir.join("rigid3__ellipsoid_free_rotation.obj"),
            &trimesh3.tri2vtx,
            &deform(&state),
        )?;
        let mut cache = crate::io::pc2::Writer::new(
            path_dir.join("rigid3__ellipsoid_free_rotation.pc2"),
            trimesh3.vtx2xyz.len(),
            1.0,
            1.0,
        )?;
        let pos0 = state.pos;
        let axis0 = state.rot.mult_vec(&state.omega).normalize();
        let momentum0 = state.angular_momentum(&inertia).normalize();
        let mut min_cos_axis = 1f64;
        let dt = 1.0 / 60.0;
        for _ in 0..300 {
            let vtx2xyz: Vec<f32> = deform(&state).iter().flatten().map(|&v| v as f32).collect();
            cache.write_frame(&vtx2xyz)?;
            state = state.step_runge_kutta4(dt, &inertia, no_force);
            let axis = state.rot.mult_vec(&state.omega).normalize();
            min_cos_axis = min_cos_axis.min(axis.dot(&axis0));
            let momentum = state.angular_momentum(&inertia).normalize();
            assert!(momentum.sub(&momentum0).norm() < 1.0e-5);
        }
        cache.finish()?;
        assert!(min_cos_axis < 0.95);
        // the center of mass moves with the constant velocity
        let pos1 = pos0.add(&state.velo.scale(300.0 * dt));
        assert!(state.pos.sub(&pos1).norm() < 1.0e-10);
        Ok(())
    }

    /// constant force and torque along a principal axis
    #[test]
    fn test_constant_force() {
        let (inertia, _) = ellipsoid();
        let state0 = RigidBodyState {
            pos: [0.; 3],
            rot: <[f64; 9]>::from_identity(),
            velo: [0.; 3],
            omega: [0.; 3],
        };
        let force = |_: &RigidBodyState<f64>| ([0., 0., 3.0], [0., 0., 0.2]);
        let (dt, num_step) = (0.01, 100);
        let (mut rk4, mut euler) = (state0.clone(), state0);
        for _ in 0..num_step {
            rk4 = rk4.step_runge_kutta4(dt, &inertia, force);
            euler = euler.step_forward_euler(dt, &inertia, force);
        }
        let (accel, alpha) = (3.0 / inertia.mass, 0.2 * inertia.irot_inv[8]);
        for state in [&rk4, &euler] {
            assert!((state.velo[2] - accel).abs() < 1.0e-10);
            assert!((state.omega[2] - alpha).abs() < 1.0e-10);
        }
        assert!((rk4.pos[2] - 0.5 * accel).abs() < 1.0e-10);
        let rot = del_geo_core::mat3_col_major::from_rotate_z(0.5 * alpha);
        assert!(rk4.rot.sub(&rot).norm() < 1.0e-8);
        // forward Euler is first order
        assert!((euler.pos[2] - 0.5 * accel).abs() < accel * dt);
    }
}
