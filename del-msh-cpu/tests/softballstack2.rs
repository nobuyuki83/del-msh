//! Elastic balls (2D triangle meshes) are dropped in a circular container and stack with friction.
//!
//! The elastic potential is the St.Venant-Kirchhoff material
//! ([`del_msh_cpu::trimesh2_solid::add_wdwddw_stvk`]). The contact is handled by the Incremental
//! Potential Contact [Li et al. 2020]
//! - ball vs container: the barrier for the vertices ([`del_geo_core::circle2::wdwddw_barrier_inside`])
//! - ball vs ball: the barrier for the pairs of a boundary vertex and a boundary edge
//!   ([`del_geo_core::edge2::wdwddw_barrier_point`])
//! - friction: the lagged friction potential ([`del_geo_core::point2_contact::wdwddw_friction`])
//!
//! The collision inside a ball is not considered.

use del_geo_core::vec2::Vec2;
use del_geo_core::{ccd2, circle2, edge2, point2_contact};
use del_msh_cpu::sparse_solver::sparse_ilu;
use del_msh_cpu::sparse_solver::sparse_square::MatrixOwned;
use del_msh_cpu::vtx2xn;

const GRAVITY: f64 = 9.8;

/// fixed rigid circle. The balls are inside
struct Container {
    center: [f64; 2],
    rad: f64,
}

/// parameters of the contact
struct Contact {
    /// distance where the contact force starts
    dhat: f64,
    /// stiffness of the barrier
    stiff: f64,
    /// Coulomb friction coefficient
    friction: f64,
    /// sliding speed where the friction reaches the Coulomb limit
    eps_velocity: f64,
}

/// elastic balls (plane strain, unit thickness), which are put together in a single mesh
struct Balls {
    tri2vtx: Vec<[usize; 3]>,
    vtx2xy_ini: Vec<[f64; 2]>,
    vtx2mass: Vec<f64>,
    /// the vertices of `i_ball` are in `ball2vtx[i_ball]..ball2vtx[i_ball + 1]`
    ball2vtx: Vec<usize>,
    /// number of the boundary vertices. They are at the beginning of the vertices of a ball
    ball2num_vtxl: Vec<usize>,
    lambda: f64,
    myu: f64,
}

/// friction where the contact force, the normal and the contact point are fixed (i.e., lagged)
struct Friction {
    /// the vertex and the two ends of the edge. All the same for the contact with the container
    node2vtx: [usize; 3],
    /// coefficients to compute the relative displacement at the contact point
    node2coeff: [f64; 3],
    normal: [f64; 2],
    force: f64,
}

struct State {
    vtx2xy: Vec<[f64; 2]>,
    vtx2velo: Vec<[f64; 2]>,
}

/// bounding box `[x_min, y_min, x_max, y_max]` of the points
fn aabb<'a>(points: impl Iterator<Item = &'a [f64; 2]>) -> [f64; 4] {
    points.fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| {
        [
            b[0].min(p[0]),
            b[1].min(p[1]),
            b[2].max(p[0]),
            b[3].max(p[1]),
        ]
    })
}

/// whether the distance between the bounding boxes is smaller than `margin` for both of the axes
fn is_close(a: &[f64; 4], b: &[f64; 4], margin: f64) -> bool {
    (0..2).all(|i| a[i] < b[i + 2] + margin && b[i] < a[i + 2] + margin)
}

impl Balls {
    /// * `ball2circle` - center and radius of each ball
    /// * `elen` - edge length of the mesh
    fn new(
        ball2circle: &[([f64; 2], f64)],
        elen: f64,
        young: f64,
        poisson: f64,
        density: f64,
    ) -> Self {
        let mut balls = Self {
            tri2vtx: vec![],
            vtx2xy_ini: vec![],
            vtx2mass: vec![],
            ball2vtx: vec![0],
            ball2num_vtxl: vec![],
            lambda: young * poisson / ((1. + poisson) * (1. - 2. * poisson)),
            myu: young / (2. * (1. + poisson)),
        };
        for (center, rad) in ball2circle {
            let num_vtxl = (std::f64::consts::TAU * rad / elen).ceil() as usize;
            let vtxl2xy: Vec<_> = (0..num_vtxl)
                .map(|i| std::f64::consts::TAU * i as f64 / num_vtxl as f64)
                .map(|t| center.add(&[rad * t.cos(), rad * t.sin()]))
                .collect();
            // the vertices of the input polyloop come first in the mesh
            let (tri2vtx, vtx2xy) = del_msh_cpu::trimesh2_dynamic::meshing_from_polyloop2::<
                usize,
                f64,
            >(&vtxl2xy, -1., elen);
            let offset = balls.vtx2xy_ini.len();
            let vtx2area = del_msh_cpu::trimesh2::vtx2area(&tri2vtx, &vtx2xy);
            balls
                .vtx2mass
                .extend(vtx2area.iter().map(|area| area * density));
            balls
                .tri2vtx
                .extend(tri2vtx.iter().map(|t| t.map(|i_vtx| i_vtx + offset)));
            balls.vtx2xy_ini.extend(vtx2xy);
            balls.ball2vtx.push(balls.vtx2xy_ini.len());
            balls.ball2num_vtxl.push(num_vtxl);
        }
        balls
    }

    fn num_ball(&self) -> usize {
        self.ball2num_vtxl.len()
    }

    /// boundary vertices of a ball in the counterclockwise order
    fn boundary_vtxs(&self, i_ball: usize) -> std::ops::Range<usize> {
        let i0_vtx = self.ball2vtx[i_ball];
        i0_vtx..i0_vtx + self.ball2num_vtxl[i_ball]
    }

    /// boundary edges of a ball in the counterclockwise order
    fn boundary_edges(&self, i_ball: usize) -> impl Iterator<Item = [usize; 2]> {
        let vtxs = self.boundary_vtxs(i_ball);
        vtxs.clone().map(move |i_vtx| {
            [
                i_vtx,
                if i_vtx + 1 < vtxs.end {
                    i_vtx + 1
                } else {
                    vtxs.start
                },
            ]
        })
    }

    fn weight(&self) -> f64 {
        self.vtx2mass.iter().sum::<f64>() * GRAVITY
    }

    fn center_of_mass(&self, vtx2xy: &[[f64; 2]]) -> [f64; 2] {
        let sum = std::iter::zip(vtx2xy, &self.vtx2mass)
            .fold([0.; 2], |sum, (p, &m)| sum.add(&p.scale(m)));
        sum.scale(GRAVITY / self.weight())
    }

    /// Pairs of a boundary vertex and a boundary edge `[i_vtx, i0_vtx, i1_vtx]` of different balls
    /// that can be closer than `margin` while the vertices move from `vtx2xy0` to `vtx2xy1`
    fn vtx_edge_pairs(
        &self,
        vtx2xy0: &[[f64; 2]],
        vtx2xy1: &[[f64; 2]],
        margin: f64,
    ) -> Vec<[usize; 3]> {
        let swept = |vtxs: &[usize]| {
            aabb(
                vtxs.iter()
                    .flat_map(|&i_vtx| [&vtx2xy0[i_vtx], &vtx2xy1[i_vtx]]),
            )
        };
        let ball2aabb: Vec<_> = (0..self.num_ball())
            .map(|i_ball| swept(&self.boundary_vtxs(i_ball).collect::<Vec<_>>()))
            .collect();
        let mut pairs = vec![];
        for (i_ball, j_ball) in itertools::iproduct!(0..self.num_ball(), 0..self.num_ball()) {
            if i_ball == j_ball || !is_close(&ball2aabb[i_ball], &ball2aabb[j_ball], margin) {
                continue;
            }
            let edges: Vec<_> = self
                .boundary_edges(j_ball)
                .map(|edge| (edge, swept(&edge)))
                .filter(|(_, aabb)| is_close(aabb, &ball2aabb[i_ball], margin))
                .collect();
            for i_vtx in self.boundary_vtxs(i_ball) {
                let aabb_vtx = swept(&[i_vtx]);
                pairs.extend(
                    edges
                        .iter()
                        .filter(|(_, aabb)| is_close(aabb, &aabb_vtx, margin))
                        .map(|([i0_vtx, i1_vtx], _)| [i_vtx, *i0_vtx, *i1_vtx]),
                );
            }
        }
        pairs
    }

    /// largest ratio of the motion (up to one) where the balls do not collide with each other
    fn max_step(&self, vtx2xy0: &[[f64; 2]], vtx2xy1: &[[f64; 2]]) -> f64 {
        let pick = |vtx2xy: &[[f64; 2]], node2vtx: &[usize; 3]| node2vtx.map(|i| vtx2xy[i]);
        self.vtx_edge_pairs(vtx2xy0, vtx2xy1, 0.)
            .iter()
            .map(|node2vtx| {
                let [s, e] = [pick(vtx2xy0, node2vtx), pick(vtx2xy1, node2vtx)];
                let [s, e] = [&s, &e].map(|[v, e0, e1]| ccd2::EdgeVertex { e0, e1, v });
                ccd2::conservative_time_ev(s, e, 0.1)
            })
            .fold(1., f64::min)
    }

    /// contact forces used for the friction
    fn frictions(
        &self,
        container: &Container,
        contact: &Contact,
        vtx2xy: &[[f64; 2]],
    ) -> Vec<Friction> {
        let mut frictions = vec![];
        for i_vtx in (0..self.num_ball()).flat_map(|i_ball| self.boundary_vtxs(i_ball)) {
            let force = container.force(contact, &vtx2xy[i_vtx]);
            if force.norm() > 0. {
                frictions.push(Friction {
                    node2vtx: [i_vtx; 3],
                    node2coeff: [1., 0., 0.],
                    normal: force.normalize(),
                    force: force.norm(),
                });
            }
        }
        for node2vtx in self.vtx_edge_pairs(vtx2xy, vtx2xy, contact.dhat) {
            let [p, p0, p1] = node2vtx.map(|i_vtx| vtx2xy[i_vtx]);
            let Some((_, dw, _)) =
                edge2::wdwddw_barrier_point(&p, &p0, &p1, contact.dhat, contact.stiff)
            else {
                continue;
            };
            let (ratio, _) = edge2::nearest_to_point(&p0, &p1, &p);
            frictions.push(Friction {
                node2vtx,
                node2coeff: [1., ratio - 1., -ratio],
                normal: dw[0].scale(-1.).normalize(),
                force: dw[0].norm(),
            });
        }
        frictions
    }

    /// Energy, its gradient, and the positive semi-definite approximation of its hessian for
    /// elasticity + gravity + contact + friction + inertia.
    /// `None` if a vertex is outside the container.
    #[allow(clippy::type_complexity)]
    fn wdwddw(
        &self,
        container: &Container,
        contact: &Contact,
        vtx2xy: &[[f64; 2]],
        lagged: Option<&Lagged>,
    ) -> Option<(f64, Vec<[f64; 2]>, MatrixOwned<[f64; 4], usize>)> {
        use del_geo_core::matn_col_major::add_in_place;
        // the barriers and their derivatives for the pairs in contact
        let barriers: Vec<_> = self
            .vtx_edge_pairs(vtx2xy, vtx2xy, contact.dhat)
            .into_iter()
            .filter_map(|node2vtx| {
                let [p, p0, p1] = node2vtx.map(|i_vtx| vtx2xy[i_vtx]);
                edge2::wdwddw_barrier_point(&p, &p0, &p1, contact.dhat, contact.stiff)
                    .map(|wdwddw| (node2vtx, wdwddw))
            })
            .collect();
        let frictions = lagged.map_or(&[][..], |lagged| &lagged.frictions);
        // the sparsity pattern changes with the contact
        let mut mat = {
            let mut elem2vtx = self.tri2vtx.clone();
            elem2vtx.extend(barriers.iter().map(|(node2vtx, _)| node2vtx));
            elem2vtx.extend(
                frictions
                    .iter()
                    .map(|f| f.node2vtx)
                    .filter(|[i_vtx, i0_vtx, _]| i_vtx != i0_vtx),
            );
            let (vtx2idx, idx2vtx) =
                del_msh_cpu::vtx2vtx::from_uniform_mesh(&elem2vtx, vtx2xy.len(), false);
            MatrixOwned::<[f64; 4], usize>::from_vtx2vtx(&vtx2idx, &idx2vtx)
        };
        let mut col2idx = vec![];
        let mut vtx2dw = vec![[0.; 2]; vtx2xy.len()];
        let mut w = del_msh_cpu::trimesh2_solid::add_wdwddw_stvk(
            &self.tri2vtx,
            &self.vtx2xy_ini,
            vtx2xy,
            self.lambda,
            self.myu,
            true,
            &mut vtx2dw,
            &mut mat,
        );
        for (i_vtx, p) in vtx2xy.iter().enumerate() {
            let weight = self.vtx2mass[i_vtx] * GRAVITY;
            let (w_c, dw_c, ddw_c) = container.wdwddw_barrier(contact, p)?;
            w += w_c + weight * p[1];
            vtx2dw[i_vtx].add_in_place(&[dw_c[0], dw_c[1] + weight]);
            add_in_place(&mut mat.row2val[i_vtx], &ddw_c);
        }
        for (node2vtx, (w_b, dw_b, ddw_b)) in &barriers {
            w += w_b;
            for (&i_vtx, dw) in node2vtx.iter().zip(dw_b) {
                vtx2dw[i_vtx].add_in_place(dw);
            }
            mat.merge(ddw_b, node2vtx, &mut col2idx);
        }
        let Some(lagged) = lagged else {
            return Some((w, vtx2dw, mat));
        };
        let dt = lagged.dt;
        for f in frictions {
            let (w_f, dw_f, ddw_f) = point2_contact::wdwddw_friction(
                &f.relative_displacement(lagged.vtx2xy_start, vtx2xy),
                &f.normal,
                f.force,
                contact.friction,
                contact.eps_velocity * dt,
            );
            w += w_f;
            for (&i_vtx, &c) in f.node2vtx.iter().zip(&f.node2coeff) {
                vtx2dw[i_vtx].add_in_place(&dw_f.scale(c));
            }
            if f.node2vtx[0] == f.node2vtx[1] {
                add_in_place(&mut mat.row2val[f.node2vtx[0]], &ddw_f);
            } else {
                let ddw_f = f
                    .node2coeff
                    .map(|ci| f.node2coeff.map(|cj| ddw_f.map(|v| ci * cj * v)));
                mat.merge(&ddw_f, &f.node2vtx, &mut col2idx);
            }
        }
        for (i_vtx, p) in vtx2xy.iter().enumerate() {
            let coeff = self.vtx2mass[i_vtx] / (dt * dt);
            let d = p.sub(&lagged.vtx2trg[i_vtx]);
            w += 0.5 * coeff * d.squared_norm();
            vtx2dw[i_vtx].add_in_place(&d.scale(coeff));
            mat.row2val[i_vtx][0] += coeff;
            mat.row2val[i_vtx][3] += coeff;
        }
        Some((w, vtx2dw, mat))
    }

    /// Backward Euler step by minimizing the incremental potential with the Newton's method.
    ///
    /// The minimization is repeated while updating the lagged friction until it is consistent with
    /// the contact force.
    ///
    /// # Return
    /// number of the Newton iterations, and the norm of the residual with the consistent friction
    fn step(
        &self,
        container: &Container,
        contact: &Contact,
        state: &mut State,
        dt: f64,
        tol_residual: f64,
    ) -> (usize, f64) {
        const MAX_LAG: usize = 30;
        let norm = |v: &[[f64; 2]]| vtx2xn::dot(v, v).sqrt();
        let vtx2xy_start = state.vtx2xy.clone();
        let vtx2trg: Vec<_> = std::iter::zip(&vtx2xy_start, &state.vtx2velo)
            .map(|(p, v)| p.add(&v.scale(dt)))
            .collect();
        let mut num_iter = 0;
        let mut residual = f64::MAX;
        for _i_lag in 0..MAX_LAG {
            let lagged = Lagged {
                dt,
                vtx2xy_start: &vtx2xy_start,
                vtx2trg: &vtx2trg,
                frictions: self.frictions(container, contact, &state.vtx2xy),
            };
            let eval = |vtx2xy: &[[f64; 2]]| self.wdwddw(container, contact, vtx2xy, Some(&lagged));
            let (mut w, mut vtx2dw, mut mat) = eval(&state.vtx2xy).unwrap();
            residual = norm(&vtx2dw);
            if residual < tol_residual {
                break;
            }
            let mut is_converged = false;
            for _i_newton in 0..200 {
                num_iter += 1;
                let vtx2dir = solve(&mat, &vtx2dw);
                let slope = vtx2xn::dot(&vtx2dir, &vtx2dw);
                assert!(slope < 0.);
                let advance = |scale: f64| {
                    let mut vtx2xy = state.vtx2xy.clone();
                    vtx2xn::add_scaled_vector(&mut vtx2xy, scale, &vtx2dir);
                    vtx2xy
                };
                let mut scale = self.max_step(&state.vtx2xy, &advance(1.));
                let (vtx2xy_new, new) = loop {
                    let vtx2xy_new = advance(scale);
                    // The inside of the container is convex, so it is enough to check the end
                    if let Some(new) = eval(&vtx2xy_new) {
                        // the last term is for the rounding error near the convergence
                        if new.0 <= w + 1.0e-4 * scale * slope + 1.0e-12 * w.abs() {
                            break (vtx2xy_new, new);
                        }
                    }
                    scale *= 0.5;
                    assert!(scale > 1.0e-10, "the line search failed");
                };
                state.vtx2xy = vtx2xy_new;
                (w, vtx2dw, mat) = new;
                if norm(&vtx2dw) < 0.1 * tol_residual {
                    is_converged = true;
                    break;
                }
            }
            assert!(is_converged, "the Newton's method did not converge");
        }
        state.vtx2velo = std::iter::zip(&state.vtx2xy, &vtx2xy_start)
            .map(|(p1, p0)| p1.sub(p0).scale(1. / dt))
            .collect();
        (num_iter, residual)
    }

    /// kinetic + elastic + gravitational + contact energies
    fn total_energy(&self, container: &Container, contact: &Contact, state: &State) -> f64 {
        let (potential, _, _) = self
            .wdwddw(container, contact, &state.vtx2xy, None)
            .unwrap();
        let kinetic: f64 = std::iter::zip(&state.vtx2velo, &self.vtx2mass)
            .map(|(v, m)| 0.5 * m * v.squared_norm())
            .sum();
        potential + kinetic
    }

    /// check that no triangle is inverted, and that the balls neither overlap nor leave the container
    fn assert_valid(&self, container: &Container, vtx2xy: &[[f64; 2]]) {
        for i_tri in 0..self.tri2vtx.len() {
            let area = del_msh_cpu::trimesh2::area_of_a_triangle(&self.tri2vtx, vtx2xy, i_tri);
            assert!(area > 0., "triangle {i_tri} is inverted");
        }
        for p in vtx2xy {
            assert!(p.sub(&container.center).norm() < container.rad);
        }
        for (i_ball, j_ball) in itertools::iproduct!(0..self.num_ball(), 0..self.num_ball()) {
            if i_ball == j_ball {
                continue;
            }
            // a ball is not included in another
            let vtxl2xy = &vtx2xy[self.boundary_vtxs(j_ball)];
            let p = &vtx2xy[self.ball2vtx[i_ball]];
            assert!(!del_msh_cpu::polyloop2::is_include_a_point(vtxl2xy, p));
            if i_ball > j_ball {
                continue;
            }
            for [i0, i1] in self.boundary_edges(i_ball) {
                for [j0, j1] in self.boundary_edges(j_ball) {
                    let [p0, p1, q0, q1] = [i0, i1, j0, j1].map(|i_vtx| &vtx2xy[i_vtx]);
                    assert!(
                        edge2::intersection_edge2(p0, p1, q0, q1).is_none(),
                        "the balls {i_ball} and {j_ball} intersect"
                    );
                }
            }
        }
    }
}

impl Container {
    fn wdwddw_barrier(&self, contact: &Contact, p: &[f64; 2]) -> Option<(f64, [f64; 2], [f64; 4])> {
        circle2::wdwddw_barrier_inside(p, &self.center, self.rad, contact.dhat, contact.stiff)
    }

    /// contact force acting on a vertex
    fn force(&self, contact: &Contact, p: &[f64; 2]) -> [f64; 2] {
        let (_, dw, _) = self.wdwddw_barrier(contact, p).unwrap();
        dw.scale(-1.)
    }
}

/// values fixed during the minimization of the incremental potential
struct Lagged<'a> {
    dt: f64,
    vtx2xy_start: &'a [[f64; 2]],
    /// positions after the step without any force
    vtx2trg: &'a [[f64; 2]],
    frictions: Vec<Friction>,
}

impl Friction {
    /// displacement of the vertex relative to the edge (or the container) at the contact point
    fn relative_displacement(&self, vtx2xy0: &[[f64; 2]], vtx2xy1: &[[f64; 2]]) -> [f64; 2] {
        std::iter::zip(&self.node2vtx, &self.node2coeff).fold([0.; 2], |sum, (&i_vtx, &c)| {
            sum.add(&vtx2xy1[i_vtx].sub(&vtx2xy0[i_vtx]).scale(c))
        })
    }
}

/// solve `ddw * x = -dw`
fn solve(ddw: &MatrixOwned<[f64; 4], usize>, vtx2dw: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut ilu = sparse_ilu::Preconditioner::<[f64; 4]>::new();
    ilu.initialize_iluk(ddw, 1);
    sparse_ilu::copy_value(&mut ilu, ddw);
    sparse_ilu::decompose::<f64, 2, 4>(&mut ilu).unwrap();
    // The right-hand side is normalized because the CG solver returns zero for a tiny one
    let norm = vtx2xn::dot(vtx2dw, vtx2dw).sqrt();
    let mut rhs: Vec<_> = vtx2dw.iter().map(|r| r.scale(-1. / norm)).collect();
    let mut vtx2dir = vec![];
    let conv_ratio_tol = 1.0e-4;
    let hist = del_msh_cpu::sparse_solver::cg::preconditioned_conjugate_gradient(
        &mut rhs,
        &mut vtx2dir,
        &mut vec![],
        &mut vec![],
        conv_ratio_tol,
        1000,
        ddw,
        &ilu,
    );
    assert!(*hist.last().unwrap() < conv_ratio_tol * hist[0]);
    vtx2dir.iter().map(|d| d.scale(norm)).collect()
}

/// Drop ten balls of various sizes in a circular container until they come to rest.
///
/// The initial shape is saved as an OBJ file, the motion as a PC2 file, and the container as a
/// polyline in an OBJ file.
#[test]
fn test_stack() -> anyhow::Result<()> {
    let ball2circle = [
        // bottom row
        ([-0.42, -0.45], 0.19),
        ([0.03, -0.50], 0.21),
        ([0.45, -0.42], 0.17),
        // middle row
        ([-0.70, 0.02], 0.18),
        ([-0.24, 0.00], 0.21),
        ([0.22, 0.03], 0.18),
        ([0.68, 0.05], 0.20),
        // top row
        ([-0.45, 0.47], 0.20),
        ([0.02, 0.50], 0.19),
        ([0.45, 0.48], 0.21),
    ];
    let balls = Balls::new(&ball2circle, 0.07, 4.0e5, 0.3, 1000.);
    let container = Container {
        center: [0., 0.],
        rad: 1.,
    };
    let contact = Contact {
        dhat: 0.01,
        stiff: 1.0e6,
        friction: 0.3,
        eps_velocity: 1.0e-2,
    };
    let (dt, num_step) = (0.01, 300);
    let num_vtx = balls.vtx2xy_ini.len();
    println!("{num_vtx} vertices, {} triangles", balls.tri2vtx.len());

    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out)?;
    let to_xyz =
        |vtx2xy: &[[f64; 2]]| -> Vec<_> { vtx2xy.iter().map(|p| [p[0], p[1], 0.]).collect() };
    del_msh_cpu::io_wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join("softballstack2__stack.obj"),
        &balls.tri2vtx,
        &to_xyz(&balls.vtx2xy_ini),
    )?;
    let vtx2xy_container: Vec<_> = (0..=128)
        .map(|i| std::f64::consts::TAU * i as f64 / 128.)
        .map(|t| {
            container
                .center
                .add(&[container.rad * t.cos(), container.rad * t.sin()])
        })
        .collect();
    del_msh_cpu::io_wavefront_obj::save_vtx2xyz_as_polyline(
        path_dir_out.join("softballstack2__stack__container.obj"),
        &to_xyz(&vtx2xy_container),
    )?;
    let mut cache = del_msh_cpu::io_pc2::Writer::new(
        path_dir_out.join("softballstack2__stack.pc2"),
        num_vtx,
        1.0,
        1.0,
    )?;

    let weight = balls.weight();
    let tol_residual = 1.0e-4 * weight;
    let mut state = State {
        vtx2xy: balls.vtx2xy_ini.clone(),
        vtx2velo: vec![[0.; 2]; num_vtx],
    };
    balls.assert_valid(&container, &state.vtx2xy);
    cache.write_frame(to_xyz(&state.vtx2xy).as_flattened())?;
    let mut energy = balls.total_energy(&container, &contact, &state);
    let mut max_iter = 0;
    for i_step in 0..num_step {
        let (num_iter, residual) = balls.step(&container, &contact, &mut state, dt, tol_residual);
        assert!(residual < tol_residual, "step:{i_step} {residual}");
        max_iter = max_iter.max(num_iter);
        cache.write_frame(to_xyz(&state.vtx2xy).as_flattened())?;
        balls.assert_valid(&container, &state.vtx2xy);
        // the energy does not increase
        let energy_new = balls.total_energy(&container, &contact, &state);
        assert!(energy_new < energy + 1.0e-3 * weight * container.rad);
        energy = energy_new;
    }
    cache.finish()?;
    println!("maximum Newton iterations in a step: {max_iter}");

    // The balls come to rest. Without the friction, they are still sliding at this time
    let speed_max = state.vtx2velo.iter().map(|v| v.norm()).fold(0., f64::max);
    println!("maximum speed: {speed_max}");
    assert!(speed_max < 0.05);

    // force and torque (around the center) from the container
    let (mut force, mut force_friction, mut torque) = ([0.; 2], 0., 0.);
    let frictions = balls.frictions(&container, &contact, &state.vtx2xy);
    for f in frictions.iter().filter(|f| f.node2vtx[0] == f.node2vtx[1]) {
        let i_vtx = f.node2vtx[0];
        let (_, dw, _) = point2_contact::wdwddw_friction(
            &state.vtx2velo[i_vtx].scale(dt),
            &f.normal,
            f.force,
            contact.friction,
            contact.eps_velocity * dt,
        );
        let force_vtx = f.normal.scale(f.force).sub(&dw);
        force.add_in_place(&force_vtx);
        force_friction += dw.norm();
        torque += state.vtx2xy[i_vtx].sub(&container.center).cross(&force_vtx);
    }
    let com = balls.center_of_mass(&state.vtx2xy).sub(&container.center);
    println!("weight: {weight}, force: {force:?}, friction: {force_friction}");
    println!("center of mass: {com:?}, torque: {torque}");
    // the container supports the weight, and a part of the support is the friction
    assert!(force.sub(&[0., weight]).norm() < 1.0e-2 * weight);
    assert!(force_friction > 1.0e-2 * weight);
    // the torque of the friction balances with that of the gravity
    assert!((torque - weight * com[0]).abs() < 1.0e-2 * weight * container.rad);
    // the balls are stacked, i.e., some balls are supported only by other balls
    let num_stacked = (0..balls.num_ball())
        .filter(|&i_ball| {
            balls
                .boundary_vtxs(i_ball)
                .all(|i_vtx| container.force(&contact, &state.vtx2xy[i_vtx]).norm() == 0.)
        })
        .count();
    println!("balls not touching the container: {num_stacked}");
    assert!(num_stacked >= 2);
    Ok(())
}
