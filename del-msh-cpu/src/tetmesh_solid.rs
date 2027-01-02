//! elastic solids under large deformation on a tetrahedral mesh
//!
//! See [`crate::trimesh2_solid`] for the 2D version.

use crate::linear_solver::sparse_square::MatrixOwned;

/// Energy and gradient of the elastic energy of the St.Venant-Kirchhoff material
///
/// This is the same as [`add_wdwddw_stvk`] without the hessian. This is faster, so use this for the line search.
///
/// # return
/// `(w, vtx2dw)` where `vtx2dw` is the gradient w.r.t. `vtx2xyz_def` (i.e., the elastic force is `-vtx2dw`)
///
/// # Panics
/// if an undeformed tetrahedron is degenerate
pub fn wdw_stvk<T>(
    tet2vtx: &[[usize; 4]],
    vtx2xyz_ini: &[[T; 3]],
    vtx2xyz_def: &[[T; 3]],
    lambda: T,
    myu: T,
) -> (T, Vec<[T; 3]>)
where
    T: num_traits::Float + Send + Sync,
{
    wdw(tet2vtx, vtx2xyz_ini, vtx2xyz_def, |p_ini, p_def| {
        del_geo_core::tet::wdw_stvk(p_ini, p_def, lambda, myu)
    })
    .expect("the undeformed tetrahedron is degenerate")
}

/// Energy and gradient of the elastic energy of the compressible Neo-Hookean material
///
/// This is the same as [`add_wdwddw_neohookean`] without the hessian. This is faster, so use this for the line search.
///
/// # return
/// `(w, vtx2dw)` where `vtx2dw` is the gradient w.r.t. `vtx2xyz_def` (i.e., the elastic force is `-vtx2dw`).
/// `None` if a deformed tetrahedron is degenerate or inverted, or if an undeformed one is degenerate
pub fn wdw_neohookean<T>(
    tet2vtx: &[[usize; 4]],
    vtx2xyz_ini: &[[T; 3]],
    vtx2xyz_def: &[[T; 3]],
    lambda: T,
    myu: T,
) -> Option<(T, Vec<[T; 3]>)>
where
    T: num_traits::Float + Send + Sync,
{
    wdw(tet2vtx, vtx2xyz_ini, vtx2xyz_def, |p_ini, p_def| {
        del_geo_core::tet::wdw_neohookean(p_ini, p_def, lambda, myu)
    })
}

/// The elements are evaluated in parallel by `wdw_tet`, and merged sequentially
fn wdw<T>(
    tet2vtx: &[[usize; 4]],
    vtx2xyz_ini: &[[T; 3]],
    vtx2xyz_def: &[[T; 3]],
    wdw_tet: impl Fn(&[[T; 3]; 4], &[[T; 3]; 4]) -> Option<(T, [[T; 3]; 4])> + Sync,
) -> Option<(T, Vec<[T; 3]>)>
where
    T: num_traits::Float + Send + Sync,
{
    use rayon::prelude::*;
    assert_eq!(vtx2xyz_ini.len(), vtx2xyz_def.len());
    let tet2wdw = tet2vtx
        .par_iter()
        .map(|node2vtx| {
            let p_ini = node2vtx.map(|i_vtx| vtx2xyz_ini[i_vtx]);
            let p_def = node2vtx.map(|i_vtx| vtx2xyz_def[i_vtx]);
            wdw_tet(&p_ini, &p_def)
        })
        .collect::<Option<Vec<_>>>()?;
    let mut w = T::zero();
    let mut vtx2dw = vec![[T::zero(); 3]; vtx2xyz_def.len()];
    for (node2vtx, (w_e, dw_e)) in tet2vtx.iter().zip(&tet2wdw) {
        w = w + *w_e;
        for (&i_vtx, dw) in node2vtx.iter().zip(dw_e) {
            del_geo_core::vecn::add_in_place(&mut vtx2dw[i_vtx], dw);
        }
    }
    Some((w, vtx2dw))
}

/// add the gradient and hessian (i.e., the stiffness matrix) of the elastic energy of
/// the St.Venant-Kirchhoff material, and return the energy
///
/// The elements are evaluated in parallel and merged sequentially.
///
/// * `tet2vtx` - vertex indices of each tetrahedron. The undeformed volume needs to be positive
/// * `vtx2xyz_ini` - undeformed vertex positions
/// * `vtx2xyz_def` - deformed vertex positions
/// * `lambda`, `myu` - Lamé parameters
/// * `is_spd_projection` - make the element hessian positive semi-definite
/// * `vtx2dw` - gradient w.r.t. `vtx2xyz_def`
/// * `ddw` - hessian w.r.t. `vtx2xyz_def` (column-major 3x3 blocks)
///
/// # Panics
/// if an undeformed tetrahedron is degenerate
#[allow(clippy::too_many_arguments)]
pub fn add_wdwddw_stvk<T>(
    tet2vtx: &[[usize; 4]],
    vtx2xyz_ini: &[[T; 3]],
    vtx2xyz_def: &[[T; 3]],
    lambda: T,
    myu: T,
    is_spd_projection: bool,
    vtx2dw: &mut [[T; 3]],
    ddw: &mut MatrixOwned<[T; 9], usize>,
) -> T
where
    T: num_traits::Float + Send + Sync,
{
    use rayon::prelude::*;
    assert_eq!(vtx2xyz_ini.len(), vtx2xyz_def.len());
    assert_eq!(vtx2xyz_ini.len(), vtx2dw.len());
    let tet2wdwddw: Vec<_> = tet2vtx
        .par_iter()
        .map(|node2vtx| {
            let p_ini = node2vtx.map(|i_vtx| vtx2xyz_ini[i_vtx]);
            let p_def = node2vtx.map(|i_vtx| vtx2xyz_def[i_vtx]);
            del_geo_core::tet::wdwddw_stvk(&p_ini, &p_def, lambda, myu, is_spd_projection)
                .expect("the undeformed tetrahedron is degenerate")
        })
        .collect();
    merge_wdwddw(tet2vtx, &tet2wdwddw, vtx2dw, ddw)
}

/// add the gradient and hessian (i.e., the stiffness matrix) of the elastic energy of
/// the compressible Neo-Hookean material, and return the energy
///
/// The arguments are the same as [`add_wdwddw_stvk`]. This returns `None` without changing `vtx2dw` and `ddw`
/// if a deformed tetrahedron is degenerate or inverted, or if an undeformed one is degenerate.
/// Reject such a deformation in the line search.
#[allow(clippy::too_many_arguments)]
pub fn add_wdwddw_neohookean<T>(
    tet2vtx: &[[usize; 4]],
    vtx2xyz_ini: &[[T; 3]],
    vtx2xyz_def: &[[T; 3]],
    lambda: T,
    myu: T,
    is_spd_projection: bool,
    vtx2dw: &mut [[T; 3]],
    ddw: &mut MatrixOwned<[T; 9], usize>,
) -> Option<T>
where
    T: num_traits::Float + num_traits::FloatConst + Send + Sync,
{
    use rayon::prelude::*;
    assert_eq!(vtx2xyz_ini.len(), vtx2xyz_def.len());
    assert_eq!(vtx2xyz_ini.len(), vtx2dw.len());
    let tet2wdwddw: Vec<_> = tet2vtx
        .par_iter()
        .map(|node2vtx| {
            let p_ini = node2vtx.map(|i_vtx| vtx2xyz_ini[i_vtx]);
            let p_def = node2vtx.map(|i_vtx| vtx2xyz_def[i_vtx]);
            del_geo_core::tet::wdwddw_neohookean(&p_ini, &p_def, lambda, myu, is_spd_projection)
        })
        .collect::<Option<_>>()?;
    Some(merge_wdwddw(tet2vtx, &tet2wdwddw, vtx2dw, ddw))
}

/// energy, gradient, and hessian of a tetrahedron
type Wdwddw<T> = (T, [[T; 3]; 4], [[[T; 9]; 4]; 4]);

fn merge_wdwddw<T>(
    tet2vtx: &[[usize; 4]],
    tet2wdwddw: &[Wdwddw<T>],
    vtx2dw: &mut [[T; 3]],
    ddw: &mut MatrixOwned<[T; 9], usize>,
) -> T
where
    T: num_traits::Float,
{
    let mut w = T::zero();
    let mut col2idx = Vec::<usize>::new();
    for (node2vtx, (w_e, dw_e, ddw_e)) in tet2vtx.iter().zip(tet2wdwddw) {
        w = w + *w_e;
        for (&i_vtx, dw) in node2vtx.iter().zip(dw_e) {
            del_geo_core::vecn::add_in_place(&mut vtx2dw[i_vtx], dw);
        }
        ddw.merge(ddw_e, node2vtx, &mut col2idx);
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_solver::{cg, sparse_ilu};
    use crate::vtx2xn;

    type Matrix = MatrixOwned<[f64; 9], usize>;

    const GRAVITY: f64 = 9.8;

    /// Divide a box into cubic cells and each cell into six tetrahedra.
    /// The vertices are numbered in the order of z, y, and x
    fn tetmesh_box(size: [f64; 3], num_cell: [usize; 3]) -> (Vec<[usize; 4]>, Vec<[f64; 3]>) {
        let [nx, ny, nz] = num_cell;
        let vtx2xyz = itertools::iproduct!(0..=nx, 0..=ny, 0..=nz)
            .map(|(ix, iy, iz)| {
                let i = [ix, iy, iz];
                std::array::from_fn(|k| size[k] * i[k] as f64 / num_cell[k] as f64)
            })
            .collect();
        let stride = [(ny + 1) * (nz + 1), nz + 1, 1];
        let mut tet2vtx = vec![];
        for (ix, iy, iz) in itertools::iproduct!(0..nx, 0..ny, 0..nz) {
            let i0 = ix * stride[0] + iy * stride[1] + iz;
            // the tetrahedra share the diagonal of the cell. The last flag is the parity of the axes
            for ([a, b, c], is_even) in [
                ([0, 1, 2], true),
                ([1, 2, 0], true),
                ([2, 0, 1], true),
                ([0, 2, 1], false),
                ([2, 1, 0], false),
                ([1, 0, 2], false),
            ] {
                let i1 = i0 + stride[a];
                let i2 = i1 + stride[b];
                let i3 = i2 + stride[c];
                tet2vtx.push(if is_even {
                    [i0, i1, i2, i3]
                } else {
                    [i0, i2, i1, i3]
                });
            }
        }
        (tet2vtx, vtx2xyz)
    }

    fn volume(tet2vtx: &[[usize; 4]], vtx2xyz: &[[f64; 3]], i_tet: usize) -> f64 {
        let [p0, p1, p2, p3] = tet2vtx[i_tet].map(|i_vtx| vtx2xyz[i_vtx]);
        del_geo_core::tet::volume(&p0, &p1, &p2, &p3)
    }

    fn new_matrix(tet2vtx: &[[usize; 4]], num_vtx: usize) -> Matrix {
        let (vtx2idx_offset, idx2vtx) = crate::vtx2vtx::from_uniform_mesh(tet2vtx, num_vtx, false);
        Matrix::from_vtx2vtx(&vtx2idx_offset, &idx2vtx)
    }

    /// The gradient and the hessian agree with the finite difference
    #[test]
    fn test_wdwddw() {
        check_wdwddw(add_wdwddw_stvk);
        check_wdwddw(|tet2vtx, ini, def, lambda, myu, is_spd, dw, ddw| {
            add_wdwddw_neohookean(tet2vtx, ini, def, lambda, myu, is_spd, dw, ddw).unwrap()
        });
    }

    #[allow(clippy::type_complexity)]
    fn check_wdwddw(
        add_wdwddw: impl Fn(
            &[[usize; 4]],
            &[[f64; 3]],
            &[[f64; 3]],
            f64,
            f64,
            bool,
            &mut [[f64; 3]],
            &mut Matrix,
        ) -> f64,
    ) {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        let (tet2vtx, vtx2xyz_ini) = tetmesh_box([1., 0.8, 0.6], [3, 2, 2]);
        let num_vtx = vtx2xyz_ini.len();
        let vol: f64 = (0..tet2vtx.len())
            .map(|i_tet| volume(&tet2vtx, &vtx2xyz_ini, i_tet))
            .inspect(|&v| assert!(v > 0.))
            .sum();
        assert!((vol - 1. * 0.8 * 0.6).abs() < 1.0e-12);
        let mut random = |mag: f64| -> Vec<[f64; 3]> {
            (0..num_vtx)
                .map(|_| std::array::from_fn(|_| rng.random_range(-mag..mag)))
                .collect()
        };
        let mut vtx2xyz_def = vtx2xyz_ini.clone();
        vtx2xn::add_scaled_vector(&mut vtx2xyz_def, 1., &random(0.05));
        let dir = random(1.);
        let eval = |eps: f64| {
            let mut vtx2xyz = vtx2xyz_def.clone();
            vtx2xn::add_scaled_vector(&mut vtx2xyz, eps, &dir);
            let mut dw = vec![[0.; 3]; num_vtx];
            let mut ddw = new_matrix(&tet2vtx, num_vtx);
            let w = add_wdwddw(
                &tet2vtx,
                &vtx2xyz_ini,
                &vtx2xyz,
                1.3,
                0.8,
                false,
                &mut dw,
                &mut ddw,
            );
            (w, dw, ddw)
        };
        let eps = 1.0e-5;
        let (_, dw, ddw) = eval(0.);
        let ((wp, dwp, _), (wm, dwm, _)) = (eval(eps), eval(-eps));
        let (num, ana) = ((wp - wm) / (2. * eps), vtx2xn::dot(&dw, &dir));
        assert!((num - ana).abs() < 1.0e-7 * (1. + ana.abs()), "{num} {ana}");
        let mut ddw_dir = vec![[0.; 3]; num_vtx];
        ddw.mult_vec(&mut ddw_dir, 0., 1., &dir);
        for i_vtx in 0..num_vtx {
            for i_dim in 0..3 {
                let num = (dwp[i_vtx][i_dim] - dwm[i_vtx][i_dim]) / (2. * eps);
                let ana = ddw_dir[i_vtx][i_dim];
                assert!((num - ana).abs() < 1.0e-6 * (1. + ana.abs()), "{num} {ana}");
            }
        }
    }

    /// The energy and the gradient are the same as the ones computed with the hessian
    #[test]
    fn test_wdw() {
        let (tet2vtx, vtx2xyz_ini) = tetmesh_box([1., 0.8, 0.6], [3, 2, 2]);
        let num_vtx = vtx2xyz_ini.len();
        let (lambda, myu) = (1.3, 0.8);
        let (tets, ini) = (&tet2vtx, &vtx2xyz_ini);
        // bending and non-uniform stretch without the inversion
        let def: Vec<_> = vtx2xyz_ini
            .iter()
            .map(|p| {
                [
                    p[0] * 0.8,
                    p[1] * 1.3 + 0.2 * p[0] * p[0],
                    p[2] + 0.1 * p[1],
                ]
            })
            .collect();
        let new = || (vec![[0.; 3]; num_vtx], new_matrix(tets, num_vtx));
        let (mut dw, mut ddw) = new();
        let w = add_wdwddw_stvk(tets, ini, &def, lambda, myu, true, &mut dw, &mut ddw);
        assert!(w > 0.);
        assert_eq!(wdw_stvk(tets, ini, &def, lambda, myu), (w, dw));
        let (mut dw, mut ddw) = new();
        let w = add_wdwddw_neohookean(tets, ini, &def, lambda, myu, true, &mut dw, &mut ddw);
        assert!(w.unwrap() > 0.);
        let wdw = wdw_neohookean(tets, ini, &def, lambda, myu).unwrap();
        assert_eq!(wdw, (w.unwrap(), dw));
    }

    /// nothing is added if a tetrahedron is inverted
    #[test]
    fn test_inverted_neohookean() {
        let (tet2vtx, vtx2xyz_ini) = tetmesh_box([1., 0.8, 0.6], [3, 2, 2]);
        let num_vtx = vtx2xyz_ini.len();
        let mut vtx2xyz_def = vtx2xyz_ini.clone();
        vtx2xyz_def[0][0] += 2.;
        let mut dw = vec![[0.; 3]; num_vtx];
        let mut ddw = new_matrix(&tet2vtx, num_vtx);
        let (ini, def) = (&vtx2xyz_ini, &vtx2xyz_def);
        let w = add_wdwddw_neohookean(&tet2vtx, ini, def, 1.3, 0.8, true, &mut dw, &mut ddw);
        assert!(w.is_none());
        assert!(wdw_neohookean(&tet2vtx, ini, def, 1.3, 0.8).is_none());
        assert!(dw.iter().flatten().all(|&v| v == 0.));
        assert!(ddw.row2val.iter().flatten().all(|&v| v == 0.));
    }

    /// Horizontal beam with a square section. The end at `x = 0` is clamped. The gravity is in the -z direction
    struct Beam {
        len: f64,
        height: f64,
        young: f64,
        density: f64,
        num_cell_z: usize,
        tet2vtx: Vec<[usize; 4]>,
        vtx2xyz_ini: Vec<[f64; 3]>,
        vtx2mass: Vec<f64>,
        vtx2isfix: Vec<[i32; 3]>,
        lambda: f64,
        myu: f64,
    }

    impl Beam {
        /// * `num_cell_z` - even number of the cells in the height direction
        fn new(young: f64, num_cell_z: usize) -> Self {
            let (len, height, poisson, density) = (1f64, 0.1, 0.3, 1000.);
            let num_cell_x = (len / height).round() as usize * num_cell_z;
            let (tet2vtx, vtx2xyz_ini) =
                tetmesh_box([len, height, height], [num_cell_x, num_cell_z, num_cell_z]);
            let mut vtx2mass = vec![0.; vtx2xyz_ini.len()];
            for (i_tet, node2vtx) in tet2vtx.iter().enumerate() {
                let mass = volume(&tet2vtx, &vtx2xyz_ini, i_tet) * density;
                node2vtx
                    .iter()
                    .for_each(|&i_vtx| vtx2mass[i_vtx] += 0.25 * mass);
            }
            let vtx2isfix = vtx2xyz_ini.iter().map(|p| [(p[0] == 0.) as i32; 3]);
            Self {
                len,
                height,
                young,
                density,
                num_cell_z,
                vtx2isfix: vtx2isfix.collect(),
                tet2vtx,
                vtx2xyz_ini,
                vtx2mass,
                lambda: young * poisson / ((1. + poisson) * (1. - 2. * poisson)),
                myu: young / (2. * (1. + poisson)),
            }
        }

        /// displacement of the center of the free end
        fn tip_displacement(&self, vtx2xyz: &[[f64; 3]]) -> [f64; 3] {
            let n = self.num_cell_z;
            let i_vtx = vtx2xyz.len() - 1 - (n / 2) * (n + 1) - n / 2;
            std::array::from_fn(|k| vtx2xyz[i_vtx][k] - self.vtx2xyz_ini[i_vtx][k])
        }

        /// potential energy, its gradient, and the positive definite approximation of its hessian
        fn wdwddw(&self, vtx2xyz: &[[f64; 3]]) -> (f64, Vec<[f64; 3]>, Matrix) {
            let mut ddw = new_matrix(&self.tet2vtx, vtx2xyz.len());
            let mut vtx2dw = vec![[0.; 3]; vtx2xyz.len()];
            let mut w = add_wdwddw_stvk(
                &self.tet2vtx,
                &self.vtx2xyz_ini,
                vtx2xyz,
                self.lambda,
                self.myu,
                true,
                &mut vtx2dw,
                &mut ddw,
            );
            for (i_vtx, mass) in self.vtx2mass.iter().enumerate() {
                w += mass * GRAVITY * vtx2xyz[i_vtx][2];
                vtx2dw[i_vtx][2] += mass * GRAVITY;
            }
            // the magnitude is similar to the other diagonal components
            ddw.set_fixed(self.myu * self.height, &self.vtx2isfix);
            vtx2xn::set_fixed(&mut vtx2dw, &self.vtx2isfix);
            (w, vtx2dw, ddw)
        }

        /// static equilibrium under the gravity by the Newton's method
        fn solve_static(&self) -> Vec<[f64; 3]> {
            let weight = self.vtx2mass.iter().sum::<f64>() * GRAVITY;
            let mut vtx2xyz = self.vtx2xyz_ini.clone();
            let (mut w, mut vtx2dw, mut ddw) = self.wdwddw(&vtx2xyz);
            for _i_newton in 0..100 {
                let residual = vtx2xn::dot(&vtx2dw, &vtx2dw).sqrt();
                if residual < 1.0e-4 * weight {
                    return vtx2xyz;
                }
                let vtx2dir = solve(&ddw, &vtx2dw);
                let slope = vtx2xn::dot(&vtx2dir, &vtx2dw);
                assert!(slope < 0.);
                let mut scale = 1.;
                loop {
                    let mut vtx2xyz_new = vtx2xyz.clone();
                    vtx2xn::add_scaled_vector(&mut vtx2xyz_new, scale, &vtx2dir);
                    let new = self.wdwddw(&vtx2xyz_new);
                    // the last term is for the rounding error near the convergence
                    if new.0 <= w + 1.0e-4 * scale * slope + 1.0e-12 * w.abs() {
                        vtx2xyz = vtx2xyz_new;
                        (w, vtx2dw, ddw) = new;
                        break;
                    }
                    scale *= 0.5;
                    assert!(scale > 1.0e-10, "the line search failed");
                }
            }
            panic!("the Newton's method did not converge");
        }

        /// Displacement of the free end `[x, z]` by the theory of the inextensible beam under large deflection
        /// without the shear deformation: `EI * theta'' = q * (len - s) * cos(theta)`, where `theta` is
        /// the downward angle, `theta(0) = 0`, and `theta'(len) = 0`
        fn tip_displacement_theory(&self, young: f64) -> [f64; 2] {
            let bending = young * self.height.powi(4) / 12.;
            let load = self.density * self.height.powi(2) * GRAVITY;
            let num_step = 2000;
            let ds = self.len / num_step as f64;
            // integrate from the clamped end for the curvature there, and return the one at the free end
            let shoot = |curvature: f64| {
                let (mut theta, mut kappa, mut tip) = (0f64, curvature, [0.; 2]);
                for i_step in 0..num_step {
                    let s = (i_step as f64 + 0.5) * ds;
                    let theta_mid = theta + 0.5 * ds * kappa;
                    let dkappa = -load * (self.len - s) * theta_mid.cos() / bending;
                    theta += ds * (kappa + 0.5 * ds * dkappa);
                    kappa += ds * dkappa;
                    tip[0] += ds * (theta_mid.cos() - 1.);
                    tip[1] -= ds * theta_mid.sin();
                }
                (kappa, tip)
            };
            // The curvature at the clamped end is the largest without the deflection
            let (mut lower, mut upper) = (0., load * self.len.powi(2) / (2. * bending));
            for _ in 0..60 {
                let mid = 0.5 * (lower + upper);
                if shoot(mid).0 < 0. {
                    lower = mid;
                } else {
                    upper = mid;
                }
            }
            shoot(upper).1
        }
    }

    /// solve `ddw * x = -dw`
    fn solve(ddw: &Matrix, vtx2dw: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let ilu = sparse_ilu::factorize_ilu0::<_, 3, 9>(ddw);
        let mut rhs: Vec<_> = vtx2dw.iter().map(|v| v.map(|v| -v)).collect();
        let mut vtx2dir = vec![];
        let tol = 1.0e-4;
        let hist = cg::preconditioned_conjugate_gradient(
            &mut rhs,
            &mut vtx2dir,
            &mut vec![],
            &mut vec![],
            tol,
            2000,
            ddw,
            &ilu,
        );
        assert!(*hist.last().unwrap() < tol * hist[0]);
        vtx2dir
    }

    /// A horizontal beam bends by its own weight
    #[test]
    fn test_cantilever() -> anyhow::Result<()> {
        // small deflection: the solution converges to the theory as the mesh is refined
        let small: Vec<_> = [2, 4]
            .into_iter()
            .map(|num_cell_z| {
                let beam = Beam::new(2.0e9, num_cell_z);
                let z = beam.tip_displacement(&beam.solve_static())[2];
                let z_theory = beam.tip_displacement_theory(beam.young)[1];
                // `q * len^4 / (8 * EI)`
                assert!((z_theory + 7.35e-4).abs() < 1.0e-6, "{z_theory}");
                println!("{num_cell_z} cells, tip: {z}, theory: {z_theory}");
                z / z_theory
            })
            .collect();
        // linear tetrahedra are too stiff in the bending, especially for a coarse mesh
        assert!(0.4 < small[0] && small[1] < 1.);
        assert!(1. - small[1] < 0.5 * (1. - small[0]));

        // large deflection
        let beam = Beam::new(2.0e6, 4);
        let vtx2xyz = beam.solve_static();
        let tip = beam.tip_displacement(&vtx2xyz);
        // The stiffness including the error of the mesh is known from the small deflection
        let theory = beam.tip_displacement_theory(beam.young / small[1]);
        println!("large deflection, tip: {tip:?}, theory: {theory:?}");
        assert!(tip[2] < -0.4 * beam.len);
        assert!((tip[0] - theory[0]).abs() < 0.02 * beam.len);
        assert!((tip[2] - theory[1]).abs() < 0.02 * beam.len);
        for (i_vtx, isfix) in beam.vtx2isfix.iter().enumerate() {
            assert!(isfix[0] == 0 || vtx2xyz[i_vtx] == beam.vtx2xyz_ini[i_vtx]);
        }
        for i_tet in 0..beam.tet2vtx.len() {
            assert!(volume(&beam.tet2vtx, &vtx2xyz, i_tet) > 0.);
        }
        //
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        for (name, vtx2xyz) in [("ini", &beam.vtx2xyz_ini), ("def", &vtx2xyz)] {
            let path = path_dir_out.join(format!("tetmesh_solid__cantilever__{name}.vtk"));
            let mut file = std::fs::File::create(path)?;
            crate::io::vtk::write_vtk_points(&mut file, "cantilever", vtx2xyz)?;
            crate::io::vtk::write_vtk_cells(
                &mut file,
                crate::io::vtk::VtkElementType::TETRA,
                beam.tet2vtx.as_flattened(),
            )?;
        }
        Ok(())
    }
}
