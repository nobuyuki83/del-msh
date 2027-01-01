//! 2D cantilever beam (triangle mesh) simulated by the Projective Dynamics [Bouaziz et al. 2014].
//!
//! A backward Euler step minimizes the incremental potential
//!
//! `G(x) = sum_i m_i / (2 dt^2) |x_i - s_i|^2 + sum_t A_t * myu * min_{R_t in SO(2)} |F_t(x) - R_t|^2`
//!
//! where `s = x_start + dt * v + dt^2 * g`, and `F_t` is the deformation gradient of the triangle
//! `t`. The minimization alternates
//! - local step: compute the rotation `R_t` closest to `F_t` for each triangle independently
//! - global step: minimize the quadratic energy for `x` while fixing `R_t`. The system matrix
//!   `K = M / dt^2 + sum_t 2 * myu * A_t * grad(N)^t * grad(N)` is constant and common for the x-
//!   and y-coordinates. It is factorized only once before the simulation
//!
//! The elastic potential is the as-rigid-as-possible energy. For a small strain, this is the same as
//! the linear elasticity with zero Poisson's ratio and Young's modulus `2 * myu`.

use del_geo_core::vec2::Vec2;
use del_msh_cpu::linear_solver::band::BlockBandedMatrix;
use del_msh_cpu::vtx2xn;

const GRAVITY: [f64; 2] = [0., -9.8];

/// maximum number of the cells in the height direction
const MAX_CELL_Y: usize = 4;

/// The vertices are numbered column by column, so the difference of the indices in a triangle is
/// `num_cell_y + 2` at most
const BAND: usize = 2 * (MAX_CELL_Y + 2) + 1;

/// Beam with unit thickness. The left end is clamped at `x = 0`
struct Beam {
    len: f64,
    /// number of the cells in the height direction
    num_cell_y: usize,
    tri2vtx: Vec<[usize; 3]>,
    vtx2xy_ini: Vec<[f64; 2]>,
    vtx2mass: Vec<f64>,
    /// gradient of the shape functions `[i_node][i_dim]`
    tri2dndx: Vec<[[f64; 2]; 3]>,
    tri2area: Vec<f64>,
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

impl Beam {
    /// * `num_cell` - number of the cells in the x- and y-directions
    fn new(len: f64, height: f64, num_cell: [usize; 2], young: f64, density: f64) -> Self {
        let num_cell_y = num_cell[1];
        assert!(num_cell_y <= MAX_CELL_Y);
        let (tri2vtx, vtx2xy_ini) = del_msh_cpu::trimesh2::rectangle(len, height, num_cell);
        let node2xy_from_node2vtx = |node2vtx: &[usize; 3]| node2vtx.map(|i_vtx| vtx2xy_ini[i_vtx]);
        let tri2dndx = tri2vtx
            .iter()
            .map(|node2vtx| {
                let [p0, p1, p2] = node2xy_from_node2vtx(node2vtx);
                let (dldx, _) = del_geo_core::tri2::dldx(&p0, &p1, &p2);
                std::array::from_fn(|i_node| [dldx[0][i_node], dldx[1][i_node]])
            })
            .collect();
        let tri2area = tri2vtx
            .iter()
            .map(|node2vtx| {
                let [p0, p1, p2] = node2xy_from_node2vtx(node2vtx);
                del_geo_core::tri2::area(&p0, &p1, &p2)
            })
            .collect();
        let vtx2mass = del_msh_cpu::trimesh2::vtx2area(&tri2vtx, &vtx2xy_ini)
            .iter()
            .map(|area| area * density)
            .collect();
        Self {
            len,
            num_cell_y,
            tri2vtx,
            vtx2xy_ini,
            vtx2mass,
            tri2dndx,
            tri2area,
            myu: 0.5 * young,
        }
    }

    fn is_fixed(&self, i_vtx: usize) -> bool {
        i_vtx <= self.num_cell_y
    }

    /// vertex at the center of the free end
    fn tip(&self) -> usize {
        self.vtx2xy_ini.len() - 1 - self.num_cell_y / 2
    }

    fn weight(&self) -> f64 {
        self.vtx2mass.iter().sum::<f64>() * GRAVITY.norm()
    }

    /// Elastic energy, and its gradient that is added to `vtx2dw`.
    ///
    /// This includes the local step. The derivative of the rotation does not appear in the gradient
    /// because the rotation minimizes the energy.
    fn add_wdw_elastic(&self, vtx2xy: &[[f64; 2]], vtx2dw: &mut [[f64; 2]]) -> f64 {
        let mut w = 0.;
        for (i_tri, node2vtx) in self.tri2vtx.iter().enumerate() {
            let dndx = &self.tri2dndx[i_tri];
            let mut f = [[0.; 2]; 2];
            for (&i_vtx, dn) in node2vtx.iter().zip(dndx) {
                for (i_dim, row) in f.iter_mut().enumerate() {
                    row.add_in_place(&dn.scale(vtx2xy[i_vtx][i_dim]));
                }
            }
            let f_col_major = [f[0][0], f[1][0], f[0][1], f[1][1]];
            let [c, s] = del_geo_core::mat2_col_major::closest_rotation(&f_col_major);
            let diff = [f[0].sub(&[c, -s]), f[1].sub(&[s, c])];
            let stiff = 2. * self.myu * self.tri2area[i_tri];
            w += 0.5 * stiff * (diff[0].squared_norm() + diff[1].squared_norm());
            for (&i_vtx, dn) in node2vtx.iter().zip(dndx) {
                vtx2dw[i_vtx].add_in_place(&diff.map(|row| stiff * row.dot(dn)));
            }
        }
        w
    }

    /// kinetic + elastic + gravitational energies
    fn total_energy(&self, vtx2xy: &[[f64; 2]], vtx2velo: &[[f64; 2]]) -> f64 {
        let elastic = self.add_wdw_elastic(vtx2xy, &mut vec![[0.; 2]; vtx2xy.len()]);
        itertools::izip!(vtx2xy, vtx2velo, &self.vtx2mass)
            .map(|(p, v, m)| m * (0.5 * v.squared_norm() - p.dot(&GRAVITY)))
            .sum::<f64>()
            + elastic
    }

    fn assert_not_inverted(&self, vtx2xy: &[[f64; 2]]) {
        for i_tri in 0..self.tri2vtx.len() {
            let area = del_msh_cpu::trimesh2::area_of_a_triangle(&self.tri2vtx, vtx2xy, i_tri);
            assert!(area > 0., "triangle {i_tri} is inverted");
        }
    }
}

impl<'a> Solver<'a> {
    /// * `dt` - time step. `None` for the static problem
    fn new(beam: &'a Beam, dt: Option<f64>) -> Self {
        let inv_dt2 = dt.map_or(0., |dt| 1. / (dt * dt));
        let mut mat = BlockBandedMatrix::<f64, 1, 1, BAND>::new(beam.vtx2xy_ini.len());
        for (node2vtx, dndx, area) in
            itertools::izip!(&beam.tri2vtx, &beam.tri2dndx, &beam.tri2area)
        {
            let emat = dndx.map(|dn0| dndx.map(|dn1| [2. * beam.myu * area * dn0.dot(&dn1)]));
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
    fn wdw(&self, vtx2ref: &[[f64; 2]], vtx2xy: &[[f64; 2]]) -> (f64, Vec<[f64; 2]>) {
        let mut vtx2dw = vec![[0.; 2]; vtx2xy.len()];
        let mut w = self.beam.add_wdw_elastic(vtx2xy, &mut vtx2dw);
        for (i_vtx, dw) in vtx2dw.iter_mut().enumerate() {
            let mass = self.beam.vtx2mass[i_vtx];
            let d = vtx2xy[i_vtx].sub(&vtx2ref[i_vtx]);
            w += mass * (0.5 * self.inv_dt2 * d.squared_norm() - GRAVITY.dot(&vtx2xy[i_vtx]));
            dw.add_in_place(&d.scale(self.inv_dt2).sub(&GRAVITY).scale(mass));
            if self.beam.is_fixed(i_vtx) {
                *dw = [0.; 2];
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
        vtx2ref: &[[f64; 2]],
        vtx2xy: &mut [[f64; 2]],
        tol: f64,
        max_iter: usize,
    ) -> usize {
        let (mut w, mut vtx2dw) = self.wdw(vtx2ref, vtx2xy);
        for i_iter in 0..max_iter {
            if vtx2xn::dot(&vtx2dw, &vtx2dw).sqrt() < tol {
                return i_iter;
            }
            for i_dim in 0..2 {
                // the x- and y-coordinates are independent in the global step
                let mut vtx2diff: Vec<_> = vtx2dw.iter().map(|dw| [dw[i_dim]]).collect();
                self.mat.solve(&mut vtx2diff);
                for (p, d) in vtx2xy.iter_mut().zip(&vtx2diff) {
                    p[i_dim] -= d[0];
                }
            }
            let w_old = w;
            (w, vtx2dw) = self.wdw(vtx2ref, vtx2xy);
            // both of the steps never increase the energy, so the line search is not necessary
            assert!(w <= w_old + 1.0e-10 * w_old.abs().max(1.), "{w_old} {w}");
        }
        panic!("the projective dynamics did not converge in {max_iter} iterations");
    }
}

/// The deflection of a stiff beam under the gravity converges to that of the beam theory.
///
/// The linear triangles are too stiff for bending in a coarse mesh. This error of the stiffness is
/// proportional to the square of the edge length, so it is removed by the Richardson extrapolation.
#[test]
fn test_static_deflection() {
    let (len, height, young, density) = (1f64, 0.1f64, 2.0e8, 1000.);
    // Timoshenko beam under a uniform load. Poisson's ratio is zero
    let load = density * height * GRAVITY.norm();
    let inertia = height.powi(3) / 12.;
    let bending = load * len.powi(4) / (8. * young * inertia);
    let shear = load * len * len / (2. * (5. / 6.) * (0.5 * young) * height);
    let theory = bending + shear;
    // inverse of the deflection
    let [stiff_coarse, stiff_fine] = [2, 4].map(|num_cell_y| {
        let beam = Beam::new(len, height, [10 * num_cell_y, num_cell_y], young, density);
        let solver = Solver::new(&beam, None);
        let mut vtx2xy = beam.vtx2xy_ini.clone();
        let tol = 1.0e-5 * beam.weight();
        let num_iter = solver.minimize(&beam.vtx2xy_ini, &mut vtx2xy, tol, 100_000);
        let deflection = beam.vtx2xy_ini[beam.tip()][1] - vtx2xy[beam.tip()][1];
        println!("{num_cell_y} cells in height: {deflection} after {num_iter} iterations");
        1. / deflection
    });
    let deflection = 3. / (4. * stiff_fine - stiff_coarse);
    println!("extrapolated: {deflection}, theory: {theory}");
    assert!((deflection - theory).abs() < 0.01 * theory);
}

/// A soft horizontal beam starts to swing under the gravity.
///
/// The initial shape is saved as an OBJ file, and the motion as a PC2 file.
#[test]
fn test_cantilever() -> anyhow::Result<()> {
    let beam = Beam::new(1., 0.1, [40, 4], 2.0e6, 1000.);
    let (dt, num_step) = (0.01, 300);
    let num_vtx = beam.vtx2xy_ini.len();
    let solver = Solver::new(&beam, Some(dt));

    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out)?;
    let to_xyz =
        |vtx2xy: &[[f64; 2]]| -> Vec<_> { vtx2xy.iter().map(|p| [p[0], p[1], 0.]).collect() };
    del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join("projective_dynamics2__cantilever.obj"),
        &beam.tri2vtx,
        &to_xyz(&beam.vtx2xy_ini),
    )?;
    let mut cache = del_msh_cpu::io::pc2::Writer::new(
        path_dir_out.join("projective_dynamics2__cantilever.pc2"),
        num_vtx,
        1.0,
        1.0,
    )?;

    let tol = 1.0e-3 * beam.weight();
    let mut vtx2xy = beam.vtx2xy_ini.clone();
    let mut vtx2velo = vec![[0.; 2]; num_vtx];
    cache.write_frame(to_xyz(&vtx2xy).as_flattened())?;
    let energy_ini = beam.total_energy(&vtx2xy, &vtx2velo);
    let mut energy = energy_ini;
    let (mut sum_iter, mut max_iter) = (0, 0);
    let mut step2tip = vec![];
    for _i_step in 0..num_step {
        let vtx2xy_start = vtx2xy.clone();
        // the gravity is added in `Solver::wdw`
        vtx2xn::add_scaled_vector(&mut vtx2xy, dt, &vtx2velo);
        let vtx2ref = vtx2xy.clone();
        let num_iter = solver.minimize(&vtx2ref, &mut vtx2xy, tol, 10_000);
        sum_iter += num_iter;
        max_iter = max_iter.max(num_iter);
        vtx2velo = std::iter::zip(&vtx2xy, &vtx2xy_start)
            .map(|(p1, p0)| p1.sub(p0).scale(1. / dt))
            .collect();
        cache.write_frame(to_xyz(&vtx2xy).as_flattened())?;
        beam.assert_not_inverted(&vtx2xy);
        // the energy does not increase because of the numerical damping of the backward Euler method
        let energy_new = beam.total_energy(&vtx2xy, &vtx2velo);
        assert!(energy_new < energy + 1.0e-4 * beam.weight() * beam.len);
        energy = energy_new;
        step2tip.push(vtx2xy[beam.tip()]);
    }
    cache.finish()?;
    println!(
        "iterations in a step: {} on average, {max_iter} at maximum",
        sum_iter as f64 / num_step as f64
    );
    println!("energy: {energy_ini} -> {energy}");

    // the clamped end does not move
    for i_vtx in (0..num_vtx).filter(|&i_vtx| beam.is_fixed(i_vtx)) {
        assert_eq!(vtx2xy[i_vtx], beam.vtx2xy_ini[i_vtx]);
    }
    // the beam bends largely, and swings back
    let (step_low, y_low) = step2tip
        .iter()
        .map(|p| p[1])
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    let y_back = step2tip[step_low..]
        .iter()
        .map(|p| p[1])
        .fold(f64::MIN, f64::max);
    println!("lowest tip: {y_low} at step {step_low}, swings back to {y_back}");
    assert!(y_low < -0.5 * beam.len);
    assert!(y_back > y_low + 0.3 * beam.len);
    // the length of the center line hardly changes even under the large deformation
    let center_len: f64 = (beam.num_cell_y / 2..num_vtx)
        .step_by(beam.num_cell_y + 1)
        .map(|i_vtx| vtx2xy[i_vtx])
        .collect::<Vec<_>>()
        .windows(2)
        .map(|p| p[1].sub(&p[0]).norm())
        .sum();
    println!("length of the center line: {center_len}");
    assert!((center_len - beam.len).abs() < 0.01 * beam.len);
    Ok(())
}
