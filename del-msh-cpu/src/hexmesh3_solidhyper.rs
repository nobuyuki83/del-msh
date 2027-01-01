//! nearly incompressible hyper-elastic solid on a 3D hexahedral mesh
//!
//! This is a port of `fem_solidhyper` in delfem2. The elastic energy is the sum of
//! * [`add_wdwddw_mooney_rivlin2_reduced`]: the energy of the distortion
//! * [`add_wdwddw_compression`]: the penalty for the volume change
//!
//! To avoid the volumetric locking, use `i_gauss_degree = 1` (2x2x2 points) for the former and
//! `i_gauss_degree = 0` (one point) for the latter (i.e., the selective reduced integration).
//!
//! For a small strain, the shear modulus is `2 * (c1 + c2)` and the bulk modulus is `4 * stiff_comp`.

use crate::linear_solver::sparse_square::MatrixOwned;
use del_geo_core::quadrature_line::{Quad, QuadratureLine};

/// energy, gradient, and hessian (column-major 3x3 blocks) of a hexahedral element
type ElemWdwddw<T> = (T, [[T; 3]; 8], [[[T; 9]; 8]; 8]);

/// add the gradients and hessians of the elements and return the sum of the energy
///
/// The elements are evaluated in parallel and merged sequentially.
///
/// * `elem_wdwddw` - energy and its derivatives for the undeformed and deformed node positions
fn add_wdwddw<T>(
    hex2vtx: &[[usize; 8]],
    vtx2xyz_ini: &[[T; 3]],
    vtx2xyz_def: &[[T; 3]],
    elem_wdwddw: impl Fn(&[[T; 3]; 8], &[[T; 3]; 8]) -> ElemWdwddw<T> + Sync,
    vtx2dw: &mut [[T; 3]],
    ddw: &mut MatrixOwned<[T; 9], usize>,
) -> T
where
    T: num_traits::Float + Send + Sync,
{
    use rayon::prelude::*;
    assert_eq!(vtx2xyz_ini.len(), vtx2xyz_def.len());
    assert_eq!(vtx2xyz_ini.len(), vtx2dw.len());
    let hex2wdwddw: Vec<_> = hex2vtx
        .par_iter()
        .map(|node2vtx| {
            let p_ini = node2vtx.map(|i_vtx| vtx2xyz_ini[i_vtx]);
            let p_def = node2vtx.map(|i_vtx| vtx2xyz_def[i_vtx]);
            elem_wdwddw(&p_ini, &p_def)
        })
        .collect();
    let mut w = T::zero();
    let mut col2idx = Vec::<usize>::new();
    for (node2vtx, (w_e, dw_e, ddw_e)) in hex2vtx.iter().zip(hex2wdwddw) {
        w = w + w_e;
        for (&i_vtx, dw) in node2vtx.iter().zip(&dw_e) {
            del_geo_core::vecn::add_in_place(&mut vtx2dw[i_vtx], dw);
        }
        ddw.merge(&ddw_e, node2vtx, &mut col2idx);
    }
    w
}

/// add the gradient and hessian of the elastic energy of the 2nd order Mooney-Rivlin material
/// with the reduced invariants, and return the energy
///
/// The energy does not change by the volume change. Combine this with [`add_wdwddw_compression`].
///
/// * `hex2vtx` - vertex indices of each hexahedron (see [`del_geo_core::hex`] for the order)
/// * `vtx2xyz_ini` - undeformed vertex positions
/// * `vtx2xyz_def` - deformed vertex positions (delfem2 takes the displacement instead)
/// * `c1`, `c2` - parameters of the material
/// * `i_gauss_degree` - index of the Gaussian quadrature (`i_gauss_degree + 1` points in each axis)
/// * `vtx2dw` - gradient w.r.t. `vtx2xyz_def`
/// * `ddw` - hessian w.r.t. `vtx2xyz_def`
#[allow(clippy::too_many_arguments)]
pub fn add_wdwddw_mooney_rivlin2_reduced<T>(
    hex2vtx: &[[usize; 8]],
    vtx2xyz_ini: &[[T; 3]],
    vtx2xyz_def: &[[T; 3]],
    c1: T,
    c2: T,
    i_gauss_degree: usize,
    vtx2dw: &mut [[T; 3]],
    ddw: &mut MatrixOwned<[T; 9], usize>,
) -> T
where
    T: num_traits::Float + Send + Sync + 'static,
    Quad<T>: QuadratureLine<T>,
{
    add_wdwddw(
        hex2vtx,
        vtx2xyz_ini,
        vtx2xyz_def,
        |p_ini, p_def| {
            del_geo_core::hex::wdwddw_mooney_rivlin2_reduced(p_ini, p_def, c1, c2, i_gauss_degree)
        },
        vtx2dw,
        ddw,
    )
}

/// add the gradient and hessian of the energy to penalize the volume change, and return the energy
///
/// The energy density is `stiff_comp * (det(F)^2 - 1)^2 / 2`, where `F` is the deformation gradient.
///
/// * `stiff_comp` - stiffness against the volume change
///
/// The other arguments are the same as [`add_wdwddw_mooney_rivlin2_reduced`].
pub fn add_wdwddw_compression<T>(
    hex2vtx: &[[usize; 8]],
    vtx2xyz_ini: &[[T; 3]],
    vtx2xyz_def: &[[T; 3]],
    stiff_comp: T,
    i_gauss_degree: usize,
    vtx2dw: &mut [[T; 3]],
    ddw: &mut MatrixOwned<[T; 9], usize>,
) -> T
where
    T: num_traits::Float + Send + Sync + 'static,
    Quad<T>: QuadratureLine<T>,
{
    add_wdwddw(
        hex2vtx,
        vtx2xyz_ini,
        vtx2xyz_def,
        |p_ini, p_def| {
            del_geo_core::hex::wdwddw_compression(p_ini, p_def, stiff_comp, i_gauss_degree)
        },
        vtx2dw,
        ddw,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_solver::sparse_ilu;
    use del_geo_core::vec3::Vec3;
    use rand::{RngExt, SeedableRng};

    type Matrix = MatrixOwned<[f64; 9], usize>;

    /// regular grid of the box `[0, len[0]] x [0, len[1]] x [0, len[2]]`
    fn grid(num: [usize; 3], len: [f64; 3]) -> (Vec<[usize; 8]>, Vec<[f64; 3]>) {
        // the index increases the slowest in the x-axis
        let vtx = |ix: usize, iy: usize, iz: usize| (ix * (num[1] + 1) + iy) * (num[2] + 1) + iz;
        let vtx2xyz = itertools::iproduct!(0..=num[0], 0..=num[1], 0..=num[2])
            .map(|(ix, iy, iz)| {
                let idx = [ix, iy, iz];
                std::array::from_fn(|i| len[i] * idx[i] as f64 / num[i] as f64)
            })
            .collect();
        let hex2vtx = itertools::iproduct!(0..num[0], 0..num[1], 0..num[2])
            .map(|(x, y, z)| {
                [
                    vtx(x, y, z),
                    vtx(x + 1, y, z),
                    vtx(x + 1, y + 1, z),
                    vtx(x, y + 1, z),
                    vtx(x, y, z + 1),
                    vtx(x + 1, y, z + 1),
                    vtx(x + 1, y + 1, z + 1),
                    vtx(x, y + 1, z + 1),
                ]
            })
            .collect();
        (hex2vtx, vtx2xyz)
    }

    fn new_matrix(hex2vtx: &[[usize; 8]], num_vtx: usize) -> Matrix {
        let (vtx2idx, idx2vtx) = crate::vtx2vtx::from_uniform_mesh(hex2vtx, num_vtx, false);
        MatrixOwned::from_vtx2vtx(&vtx2idx, &idx2vtx)
    }

    /// Check the gradient and the hessian with the central difference
    /// for a single element and for a mesh whose vertices are shared by the elements.
    ///
    /// The vertices are perturbed randomly as `MakeRandomHex` in the test of delfem2.
    ///
    /// * `eval(hex2vtx, vtx2xyz_ini, vtx2xyz_def, vtx2dw, ddw)` - returns the energy
    fn check_wdwddw(
        mag_ini: f64,
        mag_disp: f64,
        eval: impl Fn(&[[usize; 8]], &[[f64; 3]], &[[f64; 3]], &mut [[f64; 3]], &mut Matrix) -> f64,
    ) {
        let eps = 1.0e-5;
        let assert_close = |a: f64, b: f64| {
            assert!((a - b).abs() < 1.0e-6 * (1. + b.abs()), "{a} {b}");
        };
        for (seed, num) in itertools::iproduct!(0..3, [[1, 1, 1], [2, 2, 1]]) {
            let mut rng = rand_chacha::ChaChaRng::seed_from_u64(seed);
            let mut perturb = |vtx2xyz: &[[f64; 3]], mag: f64| -> Vec<[f64; 3]> {
                vtx2xyz
                    .iter()
                    .map(|p| p.map(|v| v + mag * rng.random_range(0f64..1f64)))
                    .collect()
            };
            // the edge length is two
            let (hex2vtx, vtx2xyz) = grid(num, num.map(|n| 2. * n as f64));
            let vtx2xyz_ini = perturb(&vtx2xyz, mag_ini);
            let vtx2xyz_def = perturb(&vtx2xyz_ini, mag_disp);
            let num_vtx = vtx2xyz.len();
            let eval = |vtx2xyz_def: &[[f64; 3]]| {
                let mut vtx2dw = vec![[0.; 3]; num_vtx];
                let mut ddw = new_matrix(&hex2vtx, num_vtx);
                let w = eval(&hex2vtx, &vtx2xyz_ini, vtx2xyz_def, &mut vtx2dw, &mut ddw);
                (w, vtx2dw, ddw)
            };
            let (_, vtx2dw, ddw) = eval(&vtx2xyz_def);
            for (j_vtx, j_dim) in itertools::iproduct!(0..num_vtx, 0..3) {
                let eval_moved = |eps: f64| {
                    let mut vtx2xyz_def = vtx2xyz_def.clone();
                    vtx2xyz_def[j_vtx][j_dim] += eps;
                    eval(&vtx2xyz_def)
                };
                let (wp, dwp, _) = eval_moved(eps);
                let (wm, dwm, _) = eval_moved(-eps);
                assert_close((wp - wm) / (2. * eps), vtx2dw[j_vtx][j_dim]);
                // column of the hessian
                let mut unit = vec![[0.; 3]; num_vtx];
                unit[j_vtx][j_dim] = 1.;
                let mut col = vec![[0.; 3]; num_vtx];
                ddw.mult_vec(&mut col, 0., 1., &unit);
                for (i_vtx, i_dim) in itertools::iproduct!(0..num_vtx, 0..3) {
                    let num = (dwp[i_vtx][i_dim] - dwm[i_vtx][i_dim]) / (2. * eps);
                    assert_close(num, col[i_vtx][i_dim]);
                }
            }
        }
    }

    /// port of `Check_WdWddW_Mooneyrivlin2reduced` in delfem2
    #[test]
    fn test_wdwddw_mooney_rivlin2_reduced() {
        check_wdwddw(0.1, 0.2, |hex2vtx, ini, def, vtx2dw, ddw| {
            add_wdwddw_mooney_rivlin2_reduced(hex2vtx, ini, def, 1., 1., 1, vtx2dw, ddw)
        });
    }

    /// port of `Check_WdWddW_Compression` in delfem2
    #[test]
    fn test_wdwddw_compression() {
        check_wdwddw(0.2, 0.4, |hex2vtx, ini, def, vtx2dw, ddw| {
            add_wdwddw_compression(hex2vtx, ini, def, 1., 1, vtx2dw, ddw)
        });
    }

    /// Tip position `[x, z]` of the inextensible cantilever beam (Euler's elastica) of unit length.
    /// The beam is clamped at the origin along the x-axis and the tip is pulled in the z-direction.
    ///
    /// * `load` - `P * L^2 / (E * I)`
    fn elastica_tip(load: f64) -> [f64; 2] {
        // integrate `theta'' = -load * cos(theta)` from the clamped end for the state
        // `[theta, theta', x, z]` with the classic Runge-Kutta method
        let shoot = |curvature: f64| {
            let n = 200;
            let h = 1. / n as f64;
            let rate = |s: [f64; 4]| [s[1], -load * s[0].cos(), s[0].cos(), s[0].sin()];
            let advance =
                |s: [f64; 4], k: [f64; 4], h: f64| std::array::from_fn(|i| s[i] + h * k[i]);
            let mut s = [0., curvature, 0., 0.];
            for _ in 0..n {
                let k1 = rate(s);
                let k2 = rate(advance(s, k1, 0.5 * h));
                let k3 = rate(advance(s, k2, 0.5 * h));
                let k4 = rate(advance(s, k3, h));
                s = std::array::from_fn(|i| {
                    s[i] + h / 6. * (k1[i] + 2. * k2[i] + 2. * k3[i] + k4[i])
                });
            }
            s
        };
        // The curvature is zero at the tip. The moment arm is shorter than the beam length
        let (mut lower, mut upper) = (0., load);
        for _ in 0..60 {
            let mid = 0.5 * (lower + upper);
            if shoot(mid)[1] < 0. {
                lower = mid;
            } else {
                upper = mid;
            }
        }
        let s = shoot(0.5 * (lower + upper));
        [s[2], s[3]]
    }

    /// solve `ddw * x = -dw`
    fn solve(
        ddw: &Matrix,
        ilu: &mut sparse_ilu::Preconditioner<[f64; 9]>,
        vtx2dw: &[[f64; 3]],
    ) -> Vec<[f64; 3]> {
        sparse_ilu::copy_value(ilu, ddw);
        sparse_ilu::decompose::<f64, 3, 9>(ilu).unwrap();
        // The right-hand side is normalized because the CG solver returns zero for a tiny one
        let norm = crate::vtx2xn::dot(vtx2dw, vtx2dw).sqrt();
        let mut rhs: Vec<_> = vtx2dw.iter().map(|r| r.scale(-1. / norm)).collect();
        let mut vtx2dir = vec![];
        let conv_ratio_tol = 1.0e-6;
        let hist = crate::linear_solver::cg::preconditioned_conjugate_gradient::<f64, 3, 9>(
            &mut rhs,
            &mut vtx2dir,
            &mut vec![],
            &mut vec![],
            conv_ratio_tol,
            2000,
            ddw,
            ilu,
        );
        assert!(*hist.last().unwrap() < conv_ratio_tol * hist[0]);
        vtx2dir.iter().map(|d| d.scale(norm)).collect()
    }

    /// Large static bending of a cantilever beam by the load at the tip.
    /// The deflection is compared with Euler's elastica.
    #[test]
    fn test_cantilever() -> anyhow::Result<()> {
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        let len = [10f64, 1., 1.];
        let num = [20, 2, 2]; // the error is about 1% for [40, 4, 4]
        let (c1, c2) = (60., 40.);
        let stiff_comp = 100. * (c1 + c2);
        // equivalent Young's modulus for a small strain
        let (shear, bulk) = (2. * (c1 + c2), 4. * stiff_comp);
        let young = 9. * bulk * shear / (3. * bulk + shear);
        let bending_stiff = young * len[1] * len[2].powi(3) / 12.;
        //
        let (hex2vtx, vtx2xyz_ini) = grid(num, len);
        let num_vtx = vtx2xyz_ini.len();
        let vtx2isfix: Vec<_> = vtx2xyz_ini
            .iter()
            .map(|p| [(p[0] == 0.) as i32; 3])
            .collect();
        // ratio of the uniform traction on the end face to each vertex
        let vtx2ratio: Vec<_> = vtx2xyz_ini
            .iter()
            .map(|p| {
                let ratio = |x: f64, len: f64, num: usize| {
                    (if x == 0. || x == len { 0.5 } else { 1. }) / num as f64
                };
                if p[0] == len[0] {
                    ratio(p[1], len[1], num[1]) * ratio(p[2], len[2], num[2])
                } else {
                    0.
                }
            })
            .collect();
        assert!((vtx2ratio.iter().sum::<f64>() - 1.).abs() < 1.0e-12);
        let mut ddw = new_matrix(&hex2vtx, num_vtx);
        let mut ilu = sparse_ilu::Preconditioner::<[f64; 9]>::new();
        // Practically the complete factorization. The CG solver does not converge with the small fill-in
        // level because the matrix is ill-conditioned by the nearly incompressible material
        ilu.initialize_iluk(&ddw, 100);
        // total potential energy. `ddw` is the hessian of the last evaluation
        let eval = |vtx2xyz: &[[f64; 3]], force: f64, ddw: &mut Matrix| {
            let mut vtx2dw = vec![[0.; 3]; num_vtx];
            ddw.set_zero();
            let mut w = add_wdwddw_mooney_rivlin2_reduced(
                &hex2vtx,
                &vtx2xyz_ini,
                vtx2xyz,
                c1,
                c2,
                1,
                &mut vtx2dw,
                ddw,
            );
            w += add_wdwddw_compression(
                &hex2vtx,
                &vtx2xyz_ini,
                vtx2xyz,
                stiff_comp,
                0,
                &mut vtx2dw,
                ddw,
            );
            for i_vtx in 0..num_vtx {
                let f = force * vtx2ratio[i_vtx];
                w -= f * (vtx2xyz[i_vtx][2] - vtx2xyz_ini[i_vtx][2]);
                vtx2dw[i_vtx][2] -= f;
                if vtx2isfix[i_vtx][0] != 0 {
                    vtx2dw[i_vtx] = [0.; 3];
                }
            }
            ddw.set_fixed(1., &vtx2isfix);
            (w, vtx2dw)
        };
        let mut vtx2xyz = vtx2xyz_ini.clone();
        for i_load in 1..=2 {
            let load = i_load as f64; // `P * L^2 / (E * I)`
            let force = load * bending_stiff / (len[0] * len[0]);
            let (mut w, mut vtx2dw) = eval(&vtx2xyz, force, &mut ddw);
            let mut is_converged = false;
            for _i_newton in 0..50 {
                if crate::vtx2xn::dot(&vtx2dw, &vtx2dw).sqrt() < 1.0e-6 * force {
                    is_converged = true;
                    break;
                }
                let vtx2dir = solve(&ddw, &mut ilu, &vtx2dw);
                let slope = crate::vtx2xn::dot(&vtx2dir, &vtx2dw);
                assert!(slope < 0.);
                let mut scale = 1.;
                loop {
                    let vtx2xyz_new: Vec<_> = vtx2xyz
                        .iter()
                        .zip(&vtx2dir)
                        .map(|(p, d)| p.add(&d.scale(scale)))
                        .collect();
                    let new = eval(&vtx2xyz_new, force, &mut ddw);
                    // the last term is for the rounding error near the convergence
                    if new.0 <= w + 1.0e-4 * scale * slope + 1.0e-12 * w.abs() {
                        vtx2xyz = vtx2xyz_new;
                        (w, vtx2dw) = new;
                        break;
                    }
                    scale *= 0.5;
                    assert!(scale > 1.0e-10, "the line search failed");
                }
            }
            assert!(is_converged, "the Newton's method did not converge");
            //
            let mut file = std::fs::File::create(
                path_dir_out.join(format!("hexmesh3_solidhyper__cantilever__{i_load}.vtk")),
            )?;
            crate::io::vtk::write_vtk_points(&mut file, "cantilever", &vtx2xyz)?;
            crate::io::vtk::write_vtk_cells(
                &mut file,
                crate::io::vtk::VtkElementType::HEXAHEDRON,
                hex2vtx.as_flattened(),
            )?;
            // average displacement of the end face
            let disp = vtx2xyz
                .iter()
                .zip(&vtx2xyz_ini)
                .zip(&vtx2ratio)
                .fold([0.; 3], |s, ((p, q), &r)| s.add(&p.sub(q).scale(r)));
            let [x, z] = elastica_tip(load);
            let (shorten, deflect) = ((1. - x) * len[0], z * len[0]);
            let err = disp.sub(&[-shorten, 0., deflect]).norm();
            assert!(
                err < 0.05 * deflect,
                "load:{load} {disp:?} {shorten} {deflect}"
            );
            // volume of the elements
            for node2vtx in &hex2vtx {
                let volume = |vtx2xyz: &[[f64; 3]]| {
                    let [p0, p1, p2, p3, p4, p5, p6, p7] = node2vtx.map(|i| vtx2xyz[i]);
                    del_geo_core::hex::volume(&p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7, 1)
                };
                let ratio = volume(&vtx2xyz) / volume(&vtx2xyz_ini);
                assert!((ratio - 1.).abs() < 1.0e-3, "load:{load} {ratio}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_elastica_tip() {
        // small load: `P * L^3 / (3 * E * I)`
        assert!((elastica_tip(1.0e-3)[1] - 1.0e-3 / 3.).abs() < 1.0e-9);
        // the values in the literature (e.g., Mattiasson 1981)
        let [x, z] = elastica_tip(1.);
        assert!((1. - x - 0.05643).abs() < 1.0e-5 && (z - 0.30172).abs() < 1.0e-5);
        let [x, z] = elastica_tip(2.);
        assert!((1. - x - 0.16064).abs() < 1.0e-5 && (z - 0.49346).abs() < 1.0e-5);
    }
}
