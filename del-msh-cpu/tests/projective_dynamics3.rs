//! 3D cantilever beam (tetrahedral mesh) simulated by the Projective Dynamics [Bouaziz et al. 2014].
//!
//! This is the 3D version of `projective_dynamics2.rs`.
//! A backward Euler step minimizes the incremental potential
//!
//! `G(x) = sum_i m_i / (2 dt^2) |x_i - s_i|^2 + sum_t V_t * myu * min_{R_t in SO(3)} |F_t(x) - R_t|^2`
//!
//! where `s = x_start + dt * v + dt^2 * g`, and `F_t` is the deformation gradient of the tetrahedron
//! `t`. The minimization alternates
//! - local step: compute the rotation `R_t` closest to `F_t` for each tetrahedron in parallel
//! - global step: minimize the quadratic energy for `x` while fixing `R_t`. The system matrix
//!   `K = M / dt^2 + sum_t 2 * myu * V_t * grad(N)^t * grad(N)` is constant and common for the x-, y-
//!   and z-coordinates. It is factorized only once before the simulation
//!
//! The elastic potential is the as-rigid-as-possible energy. For a small strain, this is the same as
//! the linear elasticity with zero Poisson's ratio and Young's modulus `2 * myu`.

use del_geo_core::vec3::Vec3;
use del_msh_cpu::linear_solver::band::BlockBandedMatrix;
use del_msh_cpu::vtx2xn;
use rayon::prelude::*;

const GRAVITY: [f64; 3] = [0., 0., -9.8];

/// maximum number of the cells in the y- and z-directions
const MAX_CELL_YZ: usize = 4;

/// The vertices are numbered section by section along the x-axis, so the difference of the indices
/// in a cell is `(num_cell_yz + 1)^2 + (num_cell_yz + 1) + 1` at most
const BAND: usize = 2 * ((MAX_CELL_YZ + 1) * (MAX_CELL_YZ + 1) + (MAX_CELL_YZ + 1) + 1) + 1;

/// Beam with a square cross-section along the x-axis. The left end is clamped at `x = 0`
struct Beam {
    len: f64,
    /// number of the vertices in a cross-section
    num_vtx_section: usize,
    tet2vtx: Vec<[usize; 4]>,
    vtx2xyz_ini: Vec<[f64; 3]>,
    vtx2mass: Vec<f64>,
    /// gradient of the shape functions `[i_node][i_dim]`
    tet2dndx: Vec<[[f64; 3]; 4]>,
    tet2volume: Vec<f64>,
    myu: f64,
}

/// projective dynamics solver for a fixed time step
struct Solver<'a> {
    beam: &'a Beam,
    /// `1 / dt^2`. Zero for the static problem
    inv_dt2: f64,
    /// factorized system matrix
    mat: BlockBandedMatrix<f64, 1, 1, BAND>,
}

fn tet_volume(node2vtx: &[usize; 4], vtx2xyz: &[[f64; 3]]) -> f64 {
    let [p0, p1, p2, p3] = node2vtx.map(|i_vtx| vtx2xyz[i_vtx]);
    del_geo_core::tet::volume(&p0, &p1, &p2, &p3)
}

impl Beam {
    /// * `height` - edge length of the square cross-section
    /// * `num_cell_x` - number of the cells in the x-direction
    /// * `num_cell_yz` - number of the cells in the y- and z-directions. This needs to be even so that
    ///   the mesh is symmetric and there is a vertex at the center of the cross-section
    fn new(
        len: f64,
        height: f64,
        num_cell_x: usize,
        num_cell_yz: usize,
        young: f64,
        density: f64,
    ) -> Self {
        assert!(num_cell_yz <= MAX_CELL_YZ && num_cell_yz.is_multiple_of(2));
        let num = num_cell_yz + 1;
        let (tet2vtx, vtx2xyz_ini) = del_msh_cpu::trimesh3_primitive::cuboid(
            [len, height, height],
            [num_cell_x, num_cell_yz, num_cell_yz],
        );
        let tet2dndx = tet2vtx
            .iter()
            .map(|node2vtx| {
                del_geo_core::tet::dndx(&node2vtx.map(|i_vtx| vtx2xyz_ini[i_vtx])).unwrap()
            })
            .collect();
        let tet2volume: Vec<_> = tet2vtx
            .iter()
            .map(|node2vtx| tet_volume(node2vtx, &vtx2xyz_ini))
            .collect();
        let mut vtx2mass = vec![0.; vtx2xyz_ini.len()];
        for (node2vtx, volume) in std::iter::zip(&tet2vtx, &tet2volume) {
            for &i_vtx in node2vtx {
                vtx2mass[i_vtx] += 0.25 * density * volume;
            }
        }
        Self {
            len,
            num_vtx_section: num * num,
            tet2vtx,
            vtx2xyz_ini,
            vtx2mass,
            tet2dndx,
            tet2volume,
            myu: 0.5 * young,
        }
    }

    fn is_fixed(&self, i_vtx: usize) -> bool {
        i_vtx < self.num_vtx_section
    }

    /// vertices on the center line from the clamped end to the free end
    fn center_line(&self) -> impl Iterator<Item = usize> {
        (self.num_vtx_section / 2..self.vtx2xyz_ini.len()).step_by(self.num_vtx_section)
    }

    /// vertex at the center of the free end
    fn tip(&self) -> usize {
        self.center_line().last().unwrap()
    }

    fn weight(&self) -> f64 {
        self.vtx2mass.iter().sum::<f64>() * GRAVITY.norm()
    }

    /// Elastic energy, and its gradient that is added to `vtx2dw`.
    ///
    /// This includes the local step. The derivative of the rotation does not appear in the gradient
    /// because the rotation minimizes the energy.
    fn add_wdw_elastic(&self, vtx2xyz: &[[f64; 3]], vtx2dw: &mut [[f64; 3]]) -> f64 {
        use del_geo_core::mat3_col_major as mat3;
        let tet2wdw: Vec<(f64, [[f64; 3]; 4])> = (&self.tet2vtx, &self.tet2dndx, &self.tet2volume)
            .into_par_iter()
            .map(|(node2vtx, dndx, volume)| {
                let p_def = node2vtx.map(|i_vtx| vtx2xyz[i_vtx]);
                let f = del_geo_core::tet::deformation_gradient(dndx, &p_def);
                let diff = mat3::sub(&f, &mat3::rotational_component(&f));
                let stiff = 2. * self.myu * volume;
                let w = 0.5 * stiff * diff.iter().map(|v| v * v).sum::<f64>();
                (w, dndx.map(|dn| mat3::mult_vec(&diff, &dn).scale(stiff)))
            })
            .collect();
        let mut w = 0.;
        for (node2vtx, (w_e, dw_e)) in std::iter::zip(&self.tet2vtx, &tet2wdw) {
            w += w_e;
            for (&i_vtx, dw) in node2vtx.iter().zip(dw_e) {
                vtx2dw[i_vtx].add_in_place(dw);
            }
        }
        w
    }

    /// kinetic + elastic + gravitational energies
    fn total_energy(&self, vtx2xyz: &[[f64; 3]], vtx2velo: &[[f64; 3]]) -> f64 {
        let elastic = self.add_wdw_elastic(vtx2xyz, &mut vec![[0.; 3]; vtx2xyz.len()]);
        itertools::izip!(vtx2xyz, vtx2velo, &self.vtx2mass)
            .map(|(p, v, m)| m * (0.5 * v.squared_norm() - p.dot(&GRAVITY)))
            .sum::<f64>()
            + elastic
    }

    fn assert_not_inverted(&self, vtx2xyz: &[[f64; 3]]) {
        for (i_tet, node2vtx) in self.tet2vtx.iter().enumerate() {
            let volume = tet_volume(node2vtx, vtx2xyz);
            assert!(volume > 0., "tetrahedron {i_tet} is inverted");
        }
    }
}

impl<'a> Solver<'a> {
    /// * `dt` - time step. `None` for the static problem
    fn new(beam: &'a Beam, dt: Option<f64>) -> Self {
        let inv_dt2 = dt.map_or(0., |dt| 1. / (dt * dt));
        let mut mat = BlockBandedMatrix::<f64, 1, 1, BAND>::new(beam.vtx2xyz_ini.len());
        for (node2vtx, dndx, volume) in
            itertools::izip!(&beam.tet2vtx, &beam.tet2dndx, &beam.tet2volume)
        {
            let emat = dndx.map(|dn0| dndx.map(|dn1| [2. * beam.myu * volume * dn0.dot(&dn1)]));
            mat.merge(&emat, node2vtx);
        }
        for (i_vtx, mass) in beam.vtx2mass.iter().enumerate() {
            mat.add_value_to_diagonal(i_vtx, 0, mass * inv_dt2);
            if beam.is_fixed(i_vtx) {
                mat.set_fixed_dof(i_vtx, 0, 1.);
            }
        }
        mat.decompose().unwrap();
        Self { beam, inv_dt2, mat }
    }

    /// incremental potential `G(x)` and its gradient, which is zero for the fixed vertices
    ///
    /// * `vtx2ref` - positions after the step without any force
    fn wdw(&self, vtx2ref: &[[f64; 3]], vtx2xyz: &[[f64; 3]]) -> (f64, Vec<[f64; 3]>) {
        let mut vtx2dw = vec![[0.; 3]; vtx2xyz.len()];
        let mut w = self.beam.add_wdw_elastic(vtx2xyz, &mut vtx2dw);
        for (i_vtx, dw) in vtx2dw.iter_mut().enumerate() {
            let mass = self.beam.vtx2mass[i_vtx];
            let d = vtx2xyz[i_vtx].sub(&vtx2ref[i_vtx]);
            w += mass * (0.5 * self.inv_dt2 * d.squared_norm() - GRAVITY.dot(&vtx2xyz[i_vtx]));
            dw.add_in_place(&d.scale(self.inv_dt2).sub(&GRAVITY).scale(mass));
            if self.beam.is_fixed(i_vtx) {
                *dw = [0.; 3];
            }
        }
        (w, vtx2dw)
    }

    /// Repeat the local and global steps until the norm of the gradient is below `tol`.
    ///
    /// With the rotations fixed, `G` is quadratic and its hessian is `K`. Hence the solution of the
    /// global step is `x - K^-1 * dG(x)`, where `dG` is evaluated with the rotations of the local step.
    ///
    /// # Return
    /// number of the iterations
    fn minimize(
        &self,
        vtx2ref: &[[f64; 3]],
        vtx2xyz: &mut [[f64; 3]],
        tol: f64,
        max_iter: usize,
    ) -> usize {
        let (mut w, mut vtx2dw) = self.wdw(vtx2ref, vtx2xyz);
        for i_iter in 0..max_iter {
            if vtx2xn::dot(&vtx2dw, &vtx2dw).sqrt() < tol {
                return i_iter;
            }
            // the x-, y- and z-coordinates are independent in the global step
            let dim2vtx2diff: Vec<Vec<[f64; 1]>> = (0..3)
                .into_par_iter()
                .map(|i_dim| {
                    let mut vtx2diff: Vec<_> = vtx2dw.iter().map(|dw| [dw[i_dim]]).collect();
                    self.mat.solve(&mut vtx2diff);
                    vtx2diff
                })
                .collect();
            for (i_dim, vtx2diff) in dim2vtx2diff.iter().enumerate() {
                for (p, d) in vtx2xyz.iter_mut().zip(vtx2diff) {
                    p[i_dim] -= d[0];
                }
            }
            let w_old = w;
            (w, vtx2dw) = self.wdw(vtx2ref, vtx2xyz);
            // both of the steps never increase the energy, so the line search is not necessary
            assert!(w <= w_old + 1.0e-10 * w_old.abs().max(1.), "{w_old} {w}");
        }
        panic!("the projective dynamics did not converge in {max_iter} iterations");
    }
}

/// The deflection of a stiff beam under the gravity converges to that of the beam theory.
///
/// The linear tetrahedra are too stiff for bending in a coarse mesh. This error of the stiffness is
/// proportional to the square of the edge length, so it is removed by the Richardson extrapolation.
#[test]
fn test_static_deflection() {
    let (len, height, young, density) = (0.5f64, 0.1f64, 2.0e8, 1000.);
    // Timoshenko beam under a uniform load. Poisson's ratio is zero
    let load = density * height * height * GRAVITY.norm();
    let inertia = height.powi(4) / 12.;
    let bending = load * len.powi(4) / (8. * young * inertia);
    let shear = load * len * len / (2. * (5. / 6.) * (0.5 * young) * height * height);
    let theory = bending + shear;
    // inverse of the deflection
    let [stiff_coarse, stiff_fine] = [2, 4].map(|num_cell_yz| {
        let beam = Beam::new(len, height, 5 * num_cell_yz, num_cell_yz, young, density);
        let solver = Solver::new(&beam, None);
        let mut vtx2xyz = beam.vtx2xyz_ini.clone();
        let tol = 1.0e-4 * beam.weight();
        let num_iter = solver.minimize(&beam.vtx2xyz_ini, &mut vtx2xyz, tol, 100_000);
        let deflection = beam.vtx2xyz_ini[beam.tip()][2] - vtx2xyz[beam.tip()][2];
        println!("{num_cell_yz} cells in height: {deflection} after {num_iter} iterations");
        1. / deflection
    });
    let deflection = 3. / (4. * stiff_fine - stiff_coarse);
    println!("extrapolated: {deflection}, theory: {theory}");
    assert!((deflection - theory).abs() < 0.02 * theory);
}

/// A soft horizontal beam starts to swing under the gravity.
///
/// The surface of the initial shape is saved as an OBJ file, and the motion as a PC2 file.
#[test]
fn test_cantilever() -> anyhow::Result<()> {
    let beam = Beam::new(1., 0.1, 20, 2, 2.0e6, 1000.);
    let (dt, num_step) = (0.01, 200);
    let num_vtx = beam.vtx2xyz_ini.len();
    let solver = Solver::new(&beam, Some(dt));

    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out)?;
    let tet2tet = del_msh_cpu::elem2elem::from_uniform_mesh::<_, 4, 4>(
        &beam.tet2vtx,
        &del_geo_core::tet::FACE2IDX,
        &del_geo_core::tet::IDX2NODE,
        num_vtx,
    );
    let tri2vtx = del_msh_cpu::elem2elem::extract_boundary_mesh_for_uniform_mesh(
        &beam.tet2vtx,
        tet2tet.as_flattened(),
        &del_geo_core::tet::FACE2IDX,
        &del_geo_core::tet::IDX2NODE,
    );
    let tri2vtx = tri2vtx.as_chunks::<3>().0;
    del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join("projective_dynamics3__cantilever.obj"),
        tri2vtx,
        &beam.vtx2xyz_ini,
    )?;
    let mut cache = del_msh_cpu::io::pc2::Writer::new(
        path_dir_out.join("projective_dynamics3__cantilever.pc2"),
        num_vtx,
        1.0,
        1.0,
    )?;

    let tol = 1.0e-3 * beam.weight();
    let mut vtx2xyz = beam.vtx2xyz_ini.clone();
    let mut vtx2velo = vec![[0.; 3]; num_vtx];
    cache.write_frame(vtx2xyz.as_flattened())?;
    let energy_ini = beam.total_energy(&vtx2xyz, &vtx2velo);
    let mut energy = energy_ini;
    let (mut sum_iter, mut max_iter) = (0, 0);
    let mut step2tip = vec![];
    for _i_step in 0..num_step {
        let vtx2xyz_start = vtx2xyz.clone();
        // the gravity is added in `Solver::wdw`
        vtx2xn::add_scaled_vector(&mut vtx2xyz, dt, &vtx2velo);
        let vtx2ref = vtx2xyz.clone();
        let num_iter = solver.minimize(&vtx2ref, &mut vtx2xyz, tol, 10_000);
        sum_iter += num_iter;
        max_iter = max_iter.max(num_iter);
        vtx2velo = std::iter::zip(&vtx2xyz, &vtx2xyz_start)
            .map(|(p1, p0)| p1.sub(p0).scale(1. / dt))
            .collect();
        cache.write_frame(vtx2xyz.as_flattened())?;
        beam.assert_not_inverted(&vtx2xyz);
        // the energy does not increase because of the numerical damping of the backward Euler method
        let energy_new = beam.total_energy(&vtx2xyz, &vtx2velo);
        assert!(energy_new < energy + 1.0e-4 * beam.weight() * beam.len);
        energy = energy_new;
        step2tip.push(vtx2xyz[beam.tip()]);
    }
    cache.finish()?;
    println!(
        "iterations in a step: {} on average, {max_iter} at maximum",
        sum_iter as f64 / num_step as f64
    );
    println!("energy: {energy_ini} -> {energy}");

    // the clamped end does not move
    for i_vtx in (0..num_vtx).filter(|&i_vtx| beam.is_fixed(i_vtx)) {
        assert_eq!(vtx2xyz[i_vtx], beam.vtx2xyz_ini[i_vtx]);
    }
    // the mesh and the load are symmetric, so the beam stays in the xz-plane
    let max_y = step2tip.iter().fold(0f64, |m, p| m.max(p[1].abs()));
    println!("maximum lateral displacement of the tip: {max_y}");
    assert!(max_y < 1.0e-3 * beam.len);
    // the beam bends largely, and swings back
    let (step_low, z_low) = step2tip
        .iter()
        .map(|p| p[2])
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    let z_back = step2tip[step_low..]
        .iter()
        .map(|p| p[2])
        .fold(f64::MIN, f64::max);
    println!("lowest tip: {z_low} at step {step_low}, swings back to {z_back}");
    assert!(z_low < -0.5 * beam.len);
    assert!(z_back > z_low + 0.3 * beam.len);
    // the length of the center line hardly changes even under the large deformation
    let center_len: f64 = beam
        .center_line()
        .map(|i_vtx| vtx2xyz[i_vtx])
        .collect::<Vec<_>>()
        .windows(2)
        .map(|p| p[1].sub(&p[0]).norm())
        .sum();
    println!("length of the center line: {center_len}");
    assert!((center_len - beam.len).abs() < 0.01 * beam.len);
    Ok(())
}
