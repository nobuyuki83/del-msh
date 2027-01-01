//! Yarn-level static simulation of a knitted fabric.
//!
//! The yarns are closed loops ([`del_msh_cpu::polyloop3s`]) and the elastic potential is the sum of
//! - stretching: a spring for each edge, whose rest length is the length in the initial shape
//! - bending: the penalty of the angle at each vertex ([`del_geo_core::edgehinge3`]).
//!   The rest shape of the yarn is **straight**
//!
//! The twisting and the friction are not considered.
//!
//! The contact is handled by the barrier for the pairs of the edges
//! ([`del_geo_core::point3_contact::wdwddw_barrier`]). The barrier starts when the distance between
//! the center lines is the diameter of the yarn, and it is infinite when the center lines touch.
//! Hence, the yarn is compressible, but the yarns never pass through each other. In other words,
//! the topology of the knit is given by the initial shape and is preserved.

use del_geo_core::vec3::Vec3;
use del_geo_core::{aabb3, ccd3, edge3, edgehinge3, point3_contact};
use del_msh_cpu::linear_solver::sparse_ilu;
use del_msh_cpu::linear_solver::sparse_square::MatrixOwned;
use del_msh_cpu::polyloop3s::tube_mesh;
use del_msh_cpu::vtx2xn;
use rayon::prelude::*;

type Hessian = MatrixOwned<[f64; 9], usize>;

/// parameters of the yarn. The unit of the force is defined by `stiff_bend = 1`
struct Material {
    /// the contact force starts when the distance between the center lines is `2 * radius`
    radius: f64,
    /// force per strain (i.e., `EA`)
    stiff_stretch: f64,
    /// moment per curvature (i.e., `EI`)
    stiff_bend: f64,
    /// stiffness of the barrier per length of the two yarns
    stiff_contact: f64,
}

/// breakdown of the potential energy
#[derive(Clone, Copy, Debug)]
struct Energy {
    stretch: f64,
    bend: f64,
    contact: f64,
}

impl Energy {
    fn total(&self) -> f64 {
        self.stretch + self.bend + self.contact
    }
}

struct Yarns {
    material: Material,
    edge2vtx: Vec<[usize; 2]>,
    /// three consecutive vertices centered at each vertex
    hinge2vtx: Vec<[usize; 3]>,
    /// rest length of the edges
    edge2length: Vec<f64>,
    edge2loop: Vec<usize>,
    /// length of the yarn from the first vertex of the loop to the start of the edge
    edge2arclength: Vec<f64>,
    loop2length: Vec<f64>,
}

impl Yarns {
    /// The rest length of the edges is taken from `vtx2xyz_ini`
    fn new(polyloop2vtx: &[usize], vtx2xyz_ini: &[[f64; 3]], material: Material) -> Self {
        let edge2vtx = del_msh_cpu::polyloop3s::edge2vtx(polyloop2vtx);
        let edge2length: Vec<_> = edge2vtx
            .iter()
            .map(|&[i0, i1]| edge3::length(&vtx2xyz_ini[i0], &vtx2xyz_ini[i1]))
            .collect();
        let mut hinge2vtx = vec![];
        let mut edge2loop = vec![];
        let mut edge2arclength = vec![];
        let mut loop2length = vec![];
        for (i_loop, w) in polyloop2vtx.windows(2).enumerate() {
            // the `i`-th edge starts from the `i`-th vertex
            let mut arclength = 0.;
            for i_vtx in w[0]..w[1] {
                let i_vtx_prev = if i_vtx == w[0] { w[1] - 1 } else { i_vtx - 1 };
                hinge2vtx.push([i_vtx_prev, i_vtx, edge2vtx[i_vtx][1]]);
                edge2loop.push(i_loop);
                edge2arclength.push(arclength);
                arclength += edge2length[i_vtx];
            }
            loop2length.push(arclength);
        }
        Self {
            material,
            edge2vtx,
            hinge2vtx,
            edge2length,
            edge2loop,
            edge2arclength,
            loop2length,
        }
    }

    /// distance between the center lines where the contact force starts
    fn dhat(&self) -> f64 {
        2. * self.material.radius
    }

    /// Whether two edges are too close along the yarn to consider the contact.
    ///
    /// If a yarn is bent with the curvature radius same as the yarn radius, the distance of two
    /// points is the diameter when they are separated by the half circle along the yarn.
    /// The edges closer than this are not in contact even though the distance is small.
    fn is_neighbor(&self, i_edge: usize, j_edge: usize) -> bool {
        let i_loop = self.edge2loop[i_edge];
        if i_loop != self.edge2loop[j_edge] {
            return false;
        }
        let (i, j) = (i_edge.min(j_edge), i_edge.max(j_edge));
        let gap0 = self.edge2arclength[j] - self.edge2arclength[i] - self.edge2length[i];
        let gap1 = self.loop2length[i_loop]
            - (self.edge2arclength[j] + self.edge2length[j] - self.edge2arclength[i]);
        gap0.min(gap1) < std::f64::consts::PI * self.material.radius
    }

    /// Pairs of the edges that can be closer than `margin` while the vertices move from `vtx2xyz0`
    /// to `vtx2xyz1`. All the pairs of the bounding boxes are tested
    fn pairs(&self, vtx2xyz0: &[[f64; 3]], vtx2xyz1: &[[f64; 3]], margin: f64) -> Vec<[usize; 2]> {
        let edge2aabb: Vec<[f64; 6]> = self
            .edge2vtx
            .iter()
            .map(|&[i0, i1]| {
                let ps = [vtx2xyz0[i0], vtx2xyz0[i1], vtx2xyz1[i0], vtx2xyz1[i1]];
                std::array::from_fn(|i| {
                    if i < 3 {
                        ps.iter().fold(f64::MAX, |m, p| m.min(p[i])) - 0.5 * margin
                    } else {
                        ps.iter().fold(f64::MIN, |m, p| m.max(p[i - 3])) + 0.5 * margin
                    }
                })
            })
            .collect();
        let num_edge = self.edge2vtx.len();
        (0..num_edge)
            .into_par_iter()
            .flat_map_iter(|i| {
                let edge2aabb = &edge2aabb;
                (i + 1..num_edge)
                    .filter(move |&j| {
                        aabb3::is_intersect(&edge2aabb[i], &edge2aabb[j]) && !self.is_neighbor(i, j)
                    })
                    .map(move |j| [i, j])
            })
            .collect()
    }

    fn pair2vtx(&self, &[i_edge, j_edge]: &[usize; 2]) -> [usize; 4] {
        let ([i0, i1], [j0, j1]) = (self.edge2vtx[i_edge], self.edge2vtx[j_edge]);
        [i0, i1, j0, j1]
    }

    /// largest ratio of the motion (up to one) where the yarns do not pass through each other
    fn max_step(&self, vtx2xyz0: &[[f64; 3]], vtx2xyz1: &[[f64; 3]]) -> f64 {
        self.pairs(vtx2xyz0, vtx2xyz1, 0.)
            .par_iter()
            .map(|pair| {
                let node2vtx = self.pair2vtx(pair);
                ccd3::conservative_time::<f64, 2>(
                    &node2vtx.map(|i_vtx| vtx2xyz0[i_vtx]),
                    &node2vtx.map(|i_vtx| vtx2xyz1[i_vtx]),
                    point3_contact::node2coeff_edge_edge,
                    0.1,
                )
            })
            .reduce(|| 1., f64::min)
    }

    /// smallest distance between the center lines of the yarns. `f64::MAX` if it is larger than
    /// `margin`
    fn min_distance(&self, vtx2xyz: &[[f64; 3]], margin: f64) -> f64 {
        self.pairs(vtx2xyz, vtx2xyz, margin)
            .iter()
            .map(|pair| {
                let [p0, p1, q0, q1] = self.pair2vtx(pair).map(|i_vtx| vtx2xyz[i_vtx]);
                edge3::nearest_to_edge3_accurate(&p0, &p1, &q0, &q1)[0].sqrt()
            })
            .filter(|&dist| dist < margin)
            .fold(f64::MAX, f64::min)
    }

    /// largest absolute strain of the edges
    fn max_strain(&self, vtx2xyz: &[[f64; 3]]) -> f64 {
        std::iter::zip(&self.edge2vtx, &self.edge2length)
            .map(|(&[i0, i1], len)| (edge3::length(&vtx2xyz[i0], &vtx2xyz[i1]) / len - 1.).abs())
            .fold(0., f64::max)
    }

    /// potential energy, its gradient, and the positive semi-definite approximation of its hessian
    fn wdwddw(&self, vtx2xyz: &[[f64; 3]]) -> (Energy, Vec<[f64; 3]>, Hessian) {
        let contacts: Vec<_> = self
            .pairs(vtx2xyz, vtx2xyz, self.dhat())
            .into_par_iter()
            .filter_map(|pair| {
                let node2vtx = self.pair2vtx(&pair);
                let node2xyz = node2vtx.map(|i_vtx| vtx2xyz[i_vtx]);
                // The energy is integrated along the two yarns
                let area = self.edge2length[pair[0]] * self.edge2length[pair[1]];
                point3_contact::wdwddw_barrier::<f64, 2>(
                    &node2xyz,
                    &point3_contact::node2coeff_edge_edge(&node2xyz),
                    self.dhat(),
                    self.material.stiff_contact * area,
                    true,
                )
                .map(|wdwddw| (node2vtx, wdwddw))
            })
            .collect();
        // the sparsity pattern changes with the contact
        let mut ddw = {
            let num_vtx = vtx2xyz.len();
            let hinge = del_msh_cpu::vtx2vtx::from_uniform_mesh(&self.hinge2vtx, num_vtx, false);
            let pair2vtx: Vec<_> = contacts.iter().map(|(node2vtx, _)| *node2vtx).collect();
            let pair = del_msh_cpu::vtx2vtx::from_uniform_mesh(&pair2vtx, num_vtx, false);
            let (vtx2idx, idx2vtx) =
                del_msh_cpu::vtx2vtx::merge(&hinge.0, &hinge.1, &pair.0, &pair.1, num_vtx);
            Hessian::from_vtx2vtx(&vtx2idx, &idx2vtx)
        };
        ddw.set_zero();
        let mut col2idx = vec![];
        let mut vtx2dw = vec![[0.; 3]; vtx2xyz.len()];
        let mut energy = Energy {
            stretch: 0.,
            bend: 0.,
            contact: 0.,
        };
        for (node2vtx, &len) in self.edge2vtx.iter().zip(&self.edge2length) {
            let (w_e, dw_e, ddw_e) = edge3::wdwddw_squared_length_difference(
                &node2vtx.map(|i_vtx| vtx2xyz[i_vtx]),
                self.material.stiff_stretch / len,
                len,
                true,
            );
            energy.stretch += w_e;
            for (&i_vtx, dw) in node2vtx.iter().zip(&dw_e) {
                vtx2dw[i_vtx].add_in_place(dw);
            }
            ddw.merge(&ddw_e, node2vtx, &mut col2idx);
        }
        for node2vtx in &self.hinge2vtx {
            // The energy is `0.5 * stiff_bend * angle^2 / len`, where `len` is the length of the
            // yarn for the vertex and `c` is the bending vector with the norm `tan(angle / 2)`
            let len = 0.5 * (self.edge2length[node2vtx[0]] + self.edge2length[node2vtx[1]]);
            let stiff = 4. * self.material.stiff_bend / len;
            let (c, dc) = edgehinge3::cdc_straight_bending(&node2vtx.map(|i_vtx| vtx2xyz[i_vtx]));
            energy.bend += 0.5 * stiff * c.squared_norm();
            for (i_node, &i_vtx) in node2vtx.iter().enumerate() {
                for i_dim in 0..3 {
                    vtx2dw[i_vtx].add_in_place(&dc[i_dim][i_node].scale(stiff * c[i_dim]));
                }
            }
            // Gauss-Newton approximation
            let ddw_e: [[[f64; 9]; 3]; 3] = std::array::from_fn(|i_node| {
                std::array::from_fn(|j_node| {
                    std::array::from_fn(|ij| {
                        let (i_dim, j_dim) = (ij % 3, ij / 3);
                        (0..3)
                            .map(|k| stiff * dc[k][i_node][i_dim] * dc[k][j_node][j_dim])
                            .sum()
                    })
                })
            });
            ddw.merge(&ddw_e, node2vtx, &mut col2idx);
        }
        for (node2vtx, (w_e, dw_e, ddw_e)) in &contacts {
            energy.contact += w_e;
            for (&i_vtx, dw) in node2vtx.iter().zip(dw_e) {
                vtx2dw[i_vtx].add_in_place(dw);
            }
            ddw.merge(ddw_e, node2vtx, &mut col2idx);
        }
        (energy, vtx2dw, ddw)
    }

    /// Find the static equilibrium by minimizing the potential energy with the Newton's method.
    ///
    /// * `vtx2xyz` - initial guess, which is overwritten by the solution
    /// * `tol_force` - the iteration stops if the net force on every free vertex is smaller
    /// * `callback` - called with the positions at the end of every iteration
    ///
    /// Return the number of the iterations
    fn relax(
        &self,
        vtx2xyz: &mut Vec<[f64; 3]>,
        vtx2isfix: &[[i32; 3]],
        tol_force: f64,
        mut callback: impl FnMut(usize, &[[f64; 3]], &Energy, f64) -> anyhow::Result<()>,
    ) -> anyhow::Result<usize> {
        const MAX_ITER: usize = 2000;
        // The hessian can be singular because the yarns separated from the others move freely
        let regularization = 1.0e-3 * self.material.stiff_bend / self.material.radius.powi(3);
        let eval = |vtx2xyz: &[[f64; 3]]| {
            let (energy, mut vtx2dw, mut ddw) = self.wdwddw(vtx2xyz);
            vtx2xn::set_fixed(&mut vtx2dw, vtx2isfix);
            for val in &mut ddw.row2val {
                (0..3).for_each(|i_dim| val[i_dim * 4] += regularization);
            }
            ddw.set_fixed(1., vtx2isfix);
            (energy, vtx2dw, ddw)
        };
        let max_norm = |v: &[[f64; 3]]| v.iter().map(|v| v.norm()).fold(0., f64::max);
        let (mut energy, mut vtx2dw, mut ddw) = eval(vtx2xyz);
        for i_iter in 0..MAX_ITER {
            let force = max_norm(&vtx2dw);
            if force < tol_force {
                return Ok(i_iter);
            }
            let vtx2dir = solve(&ddw, &vtx2dw)?;
            let slope = vtx2xn::dot(&vtx2dir, &vtx2dw);
            anyhow::ensure!(slope < 0., "not a descent direction: {slope}");
            let advance = |scale: f64| {
                let mut vtx2xyz = vtx2xyz.clone();
                vtx2xn::add_scaled_vector(&mut vtx2xyz, scale, &vtx2dir);
                vtx2xyz
            };
            // the linearization is not valid for a motion much larger than the yarn
            let mut scale = (self.material.radius / max_norm(&vtx2dir)).min(1.);
            scale *= self.max_step(vtx2xyz, &advance(scale));
            loop {
                let vtx2xyz_new = advance(scale);
                let new = eval(&vtx2xyz_new);
                // the last term is for the rounding error near the convergence
                let w = energy.total();
                if new.0.total() <= w + 1.0e-4 * scale * slope + 1.0e-12 * w {
                    *vtx2xyz = vtx2xyz_new;
                    (energy, vtx2dw, ddw) = new;
                    break;
                }
                scale *= 0.5;
                anyhow::ensure!(
                    scale > 1.0e-10,
                    "the line search failed: iter={i_iter} force={force}"
                );
            }
            callback(i_iter, vtx2xyz, &energy, max_norm(&vtx2dw))?;
        }
        anyhow::bail!(
            "the Newton's method did not converge: force={}",
            max_norm(&vtx2dw)
        )
    }
}

/// solve `ddw * x = -dw`
fn solve(ddw: &Hessian, vtx2dw: &[[f64; 3]]) -> anyhow::Result<Vec<[f64; 3]>> {
    let mut ilu = sparse_ilu::Preconditioner::<[f64; 9]>::new();
    ilu.initialize_iluk(ddw, 1);
    sparse_ilu::copy_value(&mut ilu, ddw);
    sparse_ilu::decompose::<f64, 3, 9>(&mut ilu).map_err(anyhow::Error::msg)?;
    // The right-hand side is normalized because the CG solver returns zero for a tiny one
    let norm = vtx2xn::dot(vtx2dw, vtx2dw).sqrt();
    let mut rhs: Vec<_> = vtx2dw.iter().map(|r| r.scale(-1. / norm)).collect();
    let mut vtx2dir = vec![];
    del_msh_cpu::linear_solver::cg::preconditioned_conjugate_gradient(
        &mut rhs,
        &mut vtx2dir,
        &mut vec![],
        &mut vec![],
        1.0e-4,
        1000,
        ddw,
        &ilu,
    );
    Ok(vtx2dir.iter().map(|v| v.scale(norm)).collect())
}

/// largest distance between the vertices of the cylindrical knit and those rotated by one loop
fn asymmetry(polyloop2vtx: &[usize], num_loop: usize, vtx2xyz: &[[f64; 3]]) -> f64 {
    let (s, c) = (std::f64::consts::TAU / num_loop as f64).sin_cos();
    let mut res = 0f64;
    for w in polyloop2vtx.windows(2) {
        let vtx2xyz = &vtx2xyz[w[0]..w[1]];
        let num_vtx = vtx2xyz.len();
        for (i_vtx, &[x, y, z]) in vtx2xyz.iter().enumerate() {
            let p = [c * x + s * z, y, c * z - s * x];
            let q = vtx2xyz[(i_vtx + num_vtx / num_loop) % num_vtx];
            res = res.max(p.sub(&q).norm());
        }
    }
    res
}

fn material() -> Material {
    Material {
        radius: 0.5,
        stiff_stretch: 1000.,
        stiff_bend: 1.,
        stiff_contact: 10.,
    }
}

/// compare the gradient with the finite difference of the energy
#[test]
fn test_gradient() {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let (polyloop2vtx, vtx2xyz_ini) =
        del_msh_cpu::polyloop3s::plain_knit_cylinder(3, 6, 24, 4.5, 1.5, 4.0, 1.0);
    // the yarn is thick such that the yarns are in contact
    let material = Material {
        radius: 0.8,
        ..material()
    };
    let yarns = Yarns::new(&polyloop2vtx, &vtx2xyz_ini, material);
    let mut random = |scale: f64| -> Vec<[f64; 3]> {
        (0..vtx2xyz_ini.len())
            .map(|_| std::array::from_fn(|_| scale * (rng.random::<f64>() - 0.5)))
            .collect()
    };
    let mut vtx2xyz = vtx2xyz_ini.clone();
    vtx2xn::add_scaled_vector(&mut vtx2xyz, 1., &random(0.05));
    let vtx2dir = random(1.);
    let (energy, vtx2dw, _) = yarns.wdwddw(&vtx2xyz);
    assert!(energy.stretch > 0. && energy.bend > 0. && energy.contact > 0.);
    let eps = 1.0e-6;
    let [w0, w1] = [-eps, eps].map(|eps| {
        let mut vtx2xyz = vtx2xyz.clone();
        vtx2xn::add_scaled_vector(&mut vtx2xyz, eps, &vtx2dir);
        yarns.wdwddw(&vtx2xyz).0.total()
    });
    let dw_num = (w1 - w0) / (2. * eps);
    let dw_ana = vtx2xn::dot(&vtx2dw, &vtx2dir);
    assert!(
        (dw_num - dw_ana).abs() < 1.0e-5 * dw_ana.abs(),
        "{dw_num} {dw_ana}"
    );
}

/// Relax a cylindrical plain-knit fabric, where the first and the last rows are fixed
///
/// Run with `cargo test --release -p del-msh-cpu --test yarn -- --nocapture`
#[test]
fn test_relax_cylinder() -> anyhow::Result<()> {
    const NAME: &str = "yarn__relax_cylinder";
    let path_dir = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir)?;
    //
    let (num_row, num_loop, num_seg) = (6, 12, 32);
    let (polyloop2vtx, vtx2xyz_ini) = del_msh_cpu::polyloop3s::plain_knit_cylinder(
        num_row, num_loop, num_seg, 4.5, 1.5, 4.0, 1.0,
    );
    let yarns = Yarns::new(&polyloop2vtx, &vtx2xyz_ini, material());
    let vtx2isfix: Vec<_> = (0..vtx2xyz_ini.len())
        .map(|i| [i32::from(i < polyloop2vtx[1] || i >= polyloop2vtx[num_row - 1]); 3])
        .collect();
    let (energy_ini, _, _) = yarns.wdwddw(&vtx2xyz_ini);
    println!("initial: {energy_ini:?}");
    //
    let tube = |vtx2xyz: &[[f64; 3]]| tube_mesh(&polyloop2vtx, vtx2xyz, yarns.material.radius);
    let (tri2node, node2xyz) = tube(&vtx2xyz_ini);
    del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir.join(format!("{NAME}.obj")),
        &tri2node,
        &node2xyz,
    )?;
    let mut cache = del_msh_cpu::io::pc2::Writer::new(
        path_dir.join(format!("{NAME}.pc2")),
        node2xyz.len(),
        0.,
        1.,
    )?;
    cache.write_frame(node2xyz.as_flattened())?;
    //
    let mut vtx2xyz = vtx2xyz_ini.clone();
    let num_iter = yarns.relax(
        &mut vtx2xyz,
        &vtx2isfix,
        1.0e-4,
        |i_iter, vtx2xyz, energy, force| {
            if i_iter % 10 == 0 {
                println!("{i_iter}: energy={:.6} force={force:.3e}", energy.total());
            }
            cache.write_frame(tube(vtx2xyz).1.as_flattened())
        },
    )?;
    cache.finish()?;
    del_msh_cpu::io::wavefront_obj::save_edge2vtx_vtx2xyz(
        path_dir.join(format!("{NAME}__centerline.obj")),
        &yarns.edge2vtx,
        &vtx2xyz,
    )?;
    //
    let (energy, _, _) = yarns.wdwddw(&vtx2xyz);
    let strain = yarns.max_strain(&vtx2xyz);
    let dist = yarns.min_distance(&vtx2xyz, yarns.dhat());
    println!("relaxed: {energy:?} num_iter={num_iter} strain={strain:.3e} distance={dist:.3}");
    // the yarn is straightened while the length is preserved
    assert!(energy.total() < 0.9 * energy_ini.total());
    assert!(strain < 1.0e-3);
    // the rows are supported by the contact, where the yarn is only slightly compressed
    assert!(energy.contact > 0.);
    assert!(dist > 0.9 * yarns.dhat());
    // the solution has the same rotational symmetry as the initial shape
    assert!(asymmetry(&polyloop2vtx, num_loop, &vtx2xyz) < 1.0e-2);
    for (i_vtx, isfix) in vtx2isfix.iter().enumerate() {
        assert!(isfix[0] == 0 || vtx2xyz[i_vtx] == vtx2xyz_ini[i_vtx]);
    }
    Ok(())
}

/// Pull the cylindrical plain-knit fabric in the axial direction (i.e., tensile test).
///
/// The first row is fixed, and the last row is moved up without the deformation. The static
/// equilibrium is computed for each displacement, so the result does not depend on the speed.
///
/// Run with `cargo test --release -p del-msh-cpu --test yarn -- --nocapture`
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "it takes several minutes without optimization"
)]
fn test_stretch_cylinder() -> anyhow::Result<()> {
    use std::io::Write;
    const NAME: &str = "yarn__stretch_cylinder";
    const NUM_STEP: usize = 24;
    const DISP_STEP: f64 = 0.5;
    const TOL_FORCE: f64 = 1.0e-4;
    let path_dir = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir)?;
    //
    let (num_row, num_loop, num_seg, row_offset) = (6, 12, 32, 4.5);
    let (polyloop2vtx, vtx2xyz_ini) = del_msh_cpu::polyloop3s::plain_knit_cylinder(
        num_row, num_loop, num_seg, row_offset, 1.5, 4.0, 1.0,
    );
    let yarns = Yarns::new(&polyloop2vtx, &vtx2xyz_ini, material());
    let vtxs_bottom = 0..polyloop2vtx[1];
    let vtxs_top = polyloop2vtx[num_row - 1]..polyloop2vtx[num_row];
    let vtx2isfix: Vec<_> = (0..vtx2xyz_ini.len())
        .map(|i| [i32::from(vtxs_bottom.contains(&i) || vtxs_top.contains(&i)); 3])
        .collect();
    let mut vtx2xyz = vtx2xyz_ini;
    yarns.relax(&mut vtx2xyz, &vtx2isfix, TOL_FORCE, |_, _, _, _| Ok(()))?;
    //
    let tube = |vtx2xyz: &[[f64; 3]]| tube_mesh(&polyloop2vtx, vtx2xyz, yarns.material.radius);
    let (tri2node, node2xyz) = tube(&vtx2xyz);
    del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir.join(format!("{NAME}.obj")),
        &tri2node,
        &node2xyz,
    )?;
    let mut cache = del_msh_cpu::io::pc2::Writer::new(
        path_dir.join(format!("{NAME}.pc2")),
        node2xyz.len(),
        0.,
        1.,
    )?;
    let mut csv = std::fs::File::create(path_dir.join(format!("{NAME}.csv")))?;
    writeln!(
        csv,
        "displacement,strain,force,energy,radius,yarn_strain,distance"
    )?;
    // axial distance between the first and the last rows
    let height = row_offset * (num_row - 1) as f64;
    let mut history: Vec<[f64; 3]> = vec![]; // displacement, force, energy
    for i_step in 0..=NUM_STEP {
        let mut num_iter = 0;
        if i_step > 0 {
            // Initial guess: the space between the two rows is stretched uniformly.
            // This map is one-to-one, hence the yarns do not pass through each other
            let ys = |vtxs: &std::ops::Range<usize>| vtx2xyz[vtxs.clone()].iter().map(|p| p[1]);
            let y0 = ys(&vtxs_bottom).fold(f64::MIN, f64::max);
            let y1 = ys(&vtxs_top).fold(f64::MAX, f64::min);
            let vtx2xyz_new: Vec<_> = vtx2xyz
                .iter()
                .map(|&[x, y, z]| {
                    let ratio = ((y - y0) / (y1 - y0)).clamp(0., 1.);
                    [x, y + DISP_STEP * ratio, z]
                })
                .collect();
            assert_eq!(yarns.max_step(&vtx2xyz, &vtx2xyz_new), 1.);
            vtx2xyz = vtx2xyz_new;
            num_iter = yarns.relax(&mut vtx2xyz, &vtx2isfix, TOL_FORCE, |_, _, _, _| Ok(()))?;
        }
        let (energy, vtx2dw, _) = yarns.wdwddw(&vtx2xyz);
        // axial forces from the grips to the fabric
        let [force_bottom, force] = [&vtxs_bottom, &vtxs_top]
            .map(|vtxs| vtx2dw[vtxs.clone()].iter().map(|dw| dw[1]).sum::<f64>());
        // the forces from the two grips are balanced
        assert!((force_bottom + force).abs() < 1.0e-2);
        // average radius of the rows in the middle
        let radius = {
            let vtxs = polyloop2vtx[num_row / 2 - 1]..polyloop2vtx[num_row / 2 + 1];
            let num_vtx = vtxs.len() as f64;
            vtx2xyz[vtxs].iter().map(|p| p[0].hypot(p[2])).sum::<f64>() / num_vtx
        };
        let disp = DISP_STEP * i_step as f64;
        let yarn_strain = yarns.max_strain(&vtx2xyz);
        let dist = yarns.min_distance(&vtx2xyz, yarns.dhat());
        println!(
            "strain={:.3} force={force:.4} energy={:.4} radius={radius:.3} \
             yarn_strain={yarn_strain:.2e} distance={dist:.3} asymmetry={:.2e} num_iter={num_iter}",
            disp / height,
            energy.total(),
            asymmetry(&polyloop2vtx, num_loop, &vtx2xyz),
        );
        // the fabric is stretched by deforming the loops, not by stretching the yarn
        assert!(yarn_strain < 2.0e-3);
        assert!(dist > 0.8 * yarns.dhat());
        writeln!(
            csv,
            "{disp},{},{force},{},{radius},{yarn_strain},{dist}",
            disp / height,
            energy.total()
        )?;
        cache.write_frame(tube(&vtx2xyz).1.as_flattened())?;
        history.push([disp, force, energy.total()]);
    }
    cache.finish()?;
    del_msh_cpu::io::wavefront_obj::save_edge2vtx_vtx2xyz(
        path_dir.join(format!("{NAME}__centerline.obj")),
        &yarns.edge2vtx,
        &vtx2xyz,
    )?;
    let work: f64 = history
        .windows(2)
        .map(|h| 0.5 * (h[0][1] + h[1][1]) * (h[1][0] - h[0][0]))
        .sum();
    // the work by the grips is stored as the potential energy
    let energy_diff = history[NUM_STEP][2] - history[0][2];
    assert!((work - energy_diff).abs() < 0.02 * energy_diff);
    // The force increases monotonically. The fabric is soft while the loops are deformed, and gets
    // much stiffer when the yarn becomes taut
    assert!(history.windows(2).all(|h| h[1][1] > h[0][1]));
    let stiffness = |i: usize| (history[i + 1][1] - history[i][1]) / DISP_STEP;
    assert!(stiffness(NUM_STEP - 1) > 20. * stiffness(NUM_STEP / 4));
    Ok(())
}
