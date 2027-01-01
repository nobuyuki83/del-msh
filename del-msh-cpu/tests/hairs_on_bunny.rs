//! Curly hairs on the Stanford bunny fall by gravity and collide with the bunny.
//!
//! - The roots are placed on the bunny by the Poisson disk sampling
//!   ([`del_msh_cpu::trimesh3_sampling`]), and a helix grows from each root in the normal direction
//! - The hairs are the elastic rods in [`del_msh_cpu::polyline3s`]
//! - The collision is detected with the adaptive distance field of the bunny
//!   ([`del_msh_cpu::adaptive_distance_field3`])
//!
//! A backward Euler step minimizes the incremental potential
//!
//! `sum_i m_i / (2 dt^2) |x_i - s_i|^2 + W_rod(x, theta) + sum_i k / 2 * max(0, thickness - d(x_i))^2`
//!
//! where `s = x_start + dt * v + dt^2 * g`, and `d` is the distance to the bunny (positive outside).
//! The rotation `theta` around the edge has no inertia.
//!
//! The gradient of the interpolated distance jumps between the cells, and a line search gets stuck
//! there. Hence, `d` is replaced by its tangent plane at the current solution ([`ContactPlane`]),
//! which makes the potential smooth in each iteration. The planes are not updated in the last
//! iterations so that the solution converges.
//!
//! The collision between the hairs and the friction are not considered. Hence, the hairs are
//! independent of each other and are solved in parallel.

use del_geo_core::mat3_col_major::Mat3ColMajor;
use del_geo_core::vec3::Vec3;
use del_msh_cpu::adaptive_distance_field3 as adf3;
use del_msh_cpu::polyline3s;
use del_msh_cpu::trimesh3_proximity::{signed_distance_with_bvh, PseudoNormals};
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

const GRAVITY: [f64; 3] = [0., 0., -9.8];

/// linear approximation of the distance to the body around `pos`
struct ContactPlane {
    pos: [f64; 3],
    /// distance at `pos` (positive outside)
    dist: f64,
    /// gradient of the distance
    grad: [f64; 3],
}

impl ContactPlane {
    /// penalty energy for a point closer than `thickness`, its gradient and hessian
    fn wdwddw(
        &self,
        p: &[f64; 3],
        thickness: f64,
        stiff: f64,
    ) -> Option<(f64, [f64; 3], [f64; 9])> {
        let depth = thickness - self.dist - self.grad.dot(&p.sub(&self.pos));
        (depth > 0.).then(|| {
            (
                0.5 * stiff * depth * depth,
                self.grad.scale(-stiff * depth),
                del_geo_core::mat3_col_major::from_scaled_outer_product(
                    stiff, &self.grad, &self.grad,
                ),
            )
        })
    }
}

/// fixed rigid body. The unit is meter and the z-axis is upward
struct Body {
    tri2vtx: Vec<[usize; 3]>,
    vtx2xyz: Vec<[f64; 3]>,
    pseudo: PseudoNormals<f64>,
    node2tri_btree: Vec<[usize; 3]>,
    node2aabb: Vec<[f64; 6]>,
    adf: Vec<adf3::Node<f64>>,
}

impl Body {
    /// * `cell_hw` - minimum half-width of the cells of the adaptive distance field
    fn new(tri2vtx: Vec<[usize; 3]>, vtx2xyz: Vec<[f64; 3]>, cell_hw: f64) -> Self {
        let pseudo = PseudoNormals::new(&tri2vtx, &vtx2xyz);
        let node2tri_btree =
            del_msh_cpu::bvhnodes_topdown_trimesh3::from_triangle_mesh(&tri2vtx, &vtx2xyz);
        let node2aabb = del_msh_cpu::bvhnode2aabb3::from_uniform_mesh_with_bvh::<usize, f64, 3>(
            0,
            &node2tri_btree,
            &tri2vtx,
            &vtx2xyz,
            None,
        );
        let mut body = Self {
            tri2vtx,
            vtx2xyz,
            pseudo,
            node2tri_btree,
            node2aabb,
            adf: vec![],
        };
        let aabb = body.node2aabb[0];
        let cent = std::array::from_fn(|d| 0.5 * (aabb[d] + aabb[d + 3]));
        // the field covers the region slightly larger than the bounding box
        let hw = (0..3).fold(0f64, |a, d| a.max(0.5 * (aabb[d + 3] - aabb[d]))) * 1.1;
        body.adf = adf3::make_tree_level_by_level(cent, hw, cell_hw, hw * 0.25, |xyz| {
            body.signed_distance_exact(xyz)
        });
        body
    }

    /// signed distance to the triangle mesh (positive inside)
    fn signed_distance_exact(&self, wtx2xyz: &[[f64; 3]]) -> Vec<f64> {
        signed_distance_with_bvh(
            &self.tri2vtx,
            &self.vtx2xyz,
            &self.pseudo,
            &self.node2tri_btree,
            &self.node2aabb,
            wtx2xyz,
        )
    }

    /// unit normal of the triangle nearest to a point
    fn normal(&self, p: &[f64; 3]) -> [f64; 3] {
        let sqdist = |t: &[usize; 3]| {
            let [p0, p1, p2] = t.map(|i_vtx| self.vtx2xyz[i_vtx]);
            let (q, _, _) = del_geo_core::tri3::nearest_to_point3(&p0, &p1, &p2, p);
            q.sub(p).squared_norm()
        };
        let i_tri = (0..self.tri2vtx.len())
            .min_by(|&i, &j| sqdist(&self.tri2vtx[i]).total_cmp(&sqdist(&self.tri2vtx[j])))
            .unwrap();
        self.pseudo.tri2nrm[i_tri]
    }

    /// `None` if the point is outside the region of the distance field
    fn contact_plane(&self, p: &[f64; 3]) -> Option<ContactPlane> {
        // the distance field is positive inside
        let (dist, grad) = adf3::distance_and_gradient(&self.adf, p)?;
        Some(ContactPlane {
            pos: *p,
            dist: -dist,
            grad: grad.scale(-1.),
        })
    }
}

struct Params {
    dt: f64,
    /// mass per length [kg/m]
    density: f64,
    /// stiffness of an edge against stretching [N/m]
    stiff_length: f64,
    /// bending (the first two) and twisting (the last) stiffness between two edges [N m]
    stiff_bendtwist: [f64; 3],
    /// distance where the contact force starts [m]
    thickness: f64,
    /// stiffness of the contact [N/m]
    stiff_contact: f64,
    /// drag force per mass and velocity [1/s]
    drag: f64,
    max_iter: usize,
    /// the contact planes are updated only in the first `num_iter_contact` iterations
    num_iter_contact: usize,
    /// convergence criterion on the displacement in an iteration [m]
    tol: f64,
}

struct Hair {
    vtx2xyz_ini: Vec<[f64; 3]>,
    vtx2framex_ini: Vec<[f64; 3]>,
    vtx2xyz: Vec<[f64; 3]>,
    vtx2framex: Vec<[f64; 3]>,
    vtx2velo: Vec<[f64; 3]>,
    ls: polyline3s::LinearSystem<f64>,
}

impl Hair {
    /// the undeformed shape is `vtx2xyz_ini`. The first edge is fixed
    fn new(vtx2xyz_ini: Vec<[f64; 3]>) -> Self {
        let num_vtx = vtx2xyz_ini.len();
        let vtx2framex_ini = del_msh_cpu::polyline3::vtx2framex(&vtx2xyz_ini);
        let mut ls = polyline3s::LinearSystem::new(num_vtx);
        ls.blk2isfix[0] = [1; 4];
        ls.blk2isfix[1] = [1, 1, 1, 0];
        Self {
            vtx2xyz: vtx2xyz_ini.clone(),
            vtx2framex: vtx2framex_ini.clone(),
            vtx2velo: vec![[0.; 3]; num_vtx],
            vtx2xyz_ini,
            vtx2framex_ini,
            ls,
        }
    }

    /// incremental potential without the contact.
    /// Its gradient and hessian are set to the linear system
    fn wdwddw_elastic_inertia(
        &mut self,
        vtx2xyz: &[[f64; 3]],
        vtx2framex: &[[f64; 3]],
        vtx2target: &[[f64; 3]],
        prm: &Params,
    ) -> f64 {
        let num_vtx = vtx2xyz.len();
        let mut w = polyline3s::wdwddw_hair_system(
            &mut self.ls,
            &[0, num_vtx],
            &self.vtx2xyz_ini,
            &self.vtx2framex_ini,
            vtx2xyz,
            vtx2framex,
            prm.stiff_length,
            &prm.stiff_bendtwist,
            &[0.; 4],
        );
        // the first two vertices are fixed
        for i_vtx in 2..num_vtx {
            let len0 = self.vtx2xyz_ini[i_vtx]
                .sub(&self.vtx2xyz_ini[i_vtx - 1])
                .norm();
            let inertia = prm.density * len0 / (prm.dt * prm.dt);
            let d = vtx2xyz[i_vtx].sub(&vtx2target[i_vtx]);
            w += 0.5 * inertia * d.squared_norm();
            let dw = d.scale(inertia);
            let ddw = del_geo_core::mat3_col_major::from_diagonal(&[inertia; 3]);
            del_geo_core::vecn::add_in_place(&mut self.ls.r_vec[i_vtx], &[dw[0], dw[1], dw[2], 0.]);
            let ddw = ddw.to_mat3_array_of_array();
            self.ls.mat.merge_top_left(&[[ddw]], &[i_vtx], &[i_vtx]);
        }
        w
    }

    /// energy of the contact. Its gradient and hessian are added to the linear system
    fn add_wdwddw_contact(
        &mut self,
        vtx2xyz: &[[f64; 3]],
        vtx2plane: &[Option<ContactPlane>],
        prm: &Params,
    ) -> f64 {
        let mut w = 0.;
        for (i_vtx, (p, plane)) in vtx2xyz.iter().zip(vtx2plane).enumerate().skip(2) {
            let Some((w_c, dw, ddw)) = plane
                .as_ref()
                .and_then(|c| c.wdwddw(p, prm.thickness, prm.stiff_contact))
            else {
                continue;
            };
            w += w_c;
            del_geo_core::vecn::add_in_place(&mut self.ls.r_vec[i_vtx], &[dw[0], dw[1], dw[2], 0.]);
            let ddw = ddw.to_mat3_array_of_array();
            self.ls.mat.merge_top_left(&[[ddw]], &[i_vtx], &[i_vtx]);
        }
        w
    }

    /// backward Euler step solved by the Gauss-Newton method with the backtracking line search
    ///
    /// # return
    /// `true` if converged
    fn step(&mut self, body: &Body, prm: &Params) -> anyhow::Result<bool> {
        let num_vtx = self.vtx2xyz.len();
        let vtx2xyz_start = self.vtx2xyz.clone();
        let decay = (-prm.drag * prm.dt).exp();
        let vtx2target: Vec<[f64; 3]> = vtx2xyz_start
            .iter()
            .zip(&self.vtx2velo)
            .map(|(x, v)| {
                x.add(&v.scale(decay * prm.dt))
                    .add(&GRAVITY.scale(prm.dt * prm.dt))
            })
            .collect();
        let (mut xyz, mut framex) = (self.vtx2xyz.clone(), self.vtx2framex.clone());
        let mut vtx2plane = vec![];
        // The elastic term is expensive, so it is evaluated only once for each configuration.
        // At the beginning of an iteration, the linear system has the elastic and the inertia terms
        // of the current solution. The contact is added after the planes are updated.
        let mut w_elastic_inertia = self.wdwddw_elastic_inertia(&xyz, &framex, &vtx2target, prm);
        let mut is_converged = false;
        for i_iter in 0..prm.max_iter {
            if i_iter < prm.num_iter_contact {
                vtx2plane = xyz.iter().map(|p| body.contact_plane(p)).collect();
            }
            let w = w_elastic_inertia + self.add_wdwddw_contact(&xyz, &vtx2plane, prm);
            self.ls.solve().map_err(anyhow::Error::msg)?;
            let dir = self.ls.x_vec.clone();
            let max_disp = dir
                .iter()
                .map(|d| [d[0], d[1], d[2]].norm())
                .fold(0., f64::max);
            if max_disp < prm.tol {
                is_converged = true;
                break;
            }
            let mut step = 1f64;
            let mut is_accepted = false;
            for _ in 0..20 {
                let (mut xyz1, mut framex1) = (xyz.clone(), framex.clone());
                polyline3s::update_solution(&[0, num_vtx], &mut xyz1, &mut framex1, &dir, -step);
                polyline3s::orthonormalize_framex(&[0, num_vtx], &mut framex1, &xyz1);
                let w1_elastic_inertia =
                    self.wdwddw_elastic_inertia(&xyz1, &framex1, &vtx2target, prm);
                if w1_elastic_inertia + energy_contact(&xyz1, &vtx2plane, prm) < w {
                    (xyz, framex, w_elastic_inertia) = (xyz1, framex1, w1_elastic_inertia);
                    is_accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !is_accepted {
                break;
            }
        }
        for ((v, x), x0) in self.vtx2velo.iter_mut().zip(&xyz).zip(&vtx2xyz_start) {
            *v = x.sub(x0).scale(1. / prm.dt);
        }
        (self.vtx2xyz, self.vtx2framex) = (xyz, framex);
        Ok(is_converged)
    }

    /// ribbon for visualization
    fn ribbon(&self) -> (Vec<[usize; 3]>, Vec<[f64; 3]>) {
        let mut framex = self.vtx2framex.clone();
        let n = framex.len();
        framex[n - 1] = framex[n - 2]; // the last one is not simulated
        del_msh_cpu::polyline3::to_trimesh3_ribbon(&self.vtx2xyz, &framex, 0.0015)
    }
}

/// energy of the contact, the same value as [`Hair::add_wdwddw_contact`]
fn energy_contact(vtx2xyz: &[[f64; 3]], vtx2plane: &[Option<ContactPlane>], prm: &Params) -> f64 {
    vtx2xyz
        .iter()
        .zip(vtx2plane)
        .skip(2) // the first two vertices are fixed
        .filter_map(|(p, plane)| {
            let (w, _, _) = plane
                .as_ref()?
                .wdwddw(p, prm.thickness, prm.stiff_contact)?;
            Some(w)
        })
        .sum()
}

/// helix growing from the root in the normal direction after a short straight stem
/// * `elen` - length of the edges
/// * `phase` - rotation around the normal
fn helix_hair(
    root: &[f64; 3],
    nrm: &[f64; 3],
    phase: f64,
    elen: f64,
    num_vtx: usize,
) -> Vec<[f64; 3]> {
    const NUM_STEM: usize = 2;
    const RAD: f64 = 0.005;
    const PITCH: f64 = 0.012;
    let (ex, ey) = del_geo_core::vec3::basis_xy_from_basis_z(nrm);
    let (s, c) = phase.sin_cos();
    let (ex, ey) = (ex.scale(c).add(&ey.scale(s)), ey.scale(c).sub(&ex.scale(s)));
    let stem = (0..NUM_STEM).map(|i| root.add(&nrm.scale(elen * i as f64)));
    // the axis of the helix is the x-axis
    let helix = del_msh_cpu::polyline3::helix(num_vtx - NUM_STEM, elen, RAD, PITCH);
    let helix = helix.into_iter().map(|p| {
        root.add(&nrm.scale(elen * NUM_STEM as f64 + p[0]))
            .add(&ex.scale(p[1] - RAD))
            .add(&ey.scale(p[2]))
    });
    stem.chain(helix).collect()
}

/// concatenated ribbons of all the hairs
fn ribbons(hairs: &[Hair]) -> (Vec<[usize; 3]>, Vec<[f64; 3]>) {
    let (mut tri2vtx, mut vtx2xyz) = (vec![], vec![]);
    for hair in hairs {
        let (t, x) = hair.ribbon();
        let offset = vtx2xyz.len();
        tri2vtx.extend(t.iter().map(|t| t.map(|i_vtx| i_vtx + offset)));
        vtx2xyz.extend(x);
    }
    (tri2vtx, vtx2xyz)
}

/// signed distance (positive outside) of the point closest to the body among the vertices and
/// the edge midpoints that are not fixed. This uses the triangle mesh instead of the distance field
fn min_clearance(hairs: &[Hair], body: &Body) -> f64 {
    let points: Vec<[f64; 3]> = hairs
        .iter()
        .flat_map(|hair| hair.vtx2xyz[1..].windows(2))
        .flat_map(|e| [e[1], e[0].add(&e[1]).scale(0.5)])
        .collect();
    body.signed_distance_exact(&points)
        .iter()
        .fold(f64::INFINITY, |a, &d| a.min(-d))
}

fn max_speed(hairs: &[Hair]) -> f64 {
    hairs
        .iter()
        .flat_map(|hair| &hair.vtx2velo)
        .map(|v| v.norm())
        .fold(0., f64::max)
}

/// The hairs fall on the bunny from the undeformed shape
///
/// Run with `cargo test --release -p del-msh-cpu --test hairs_on_bunny`
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "it takes about a minute without optimization"
)]
fn test_fall() -> anyhow::Result<()> {
    const NAME: &str = "hairs_on_bunny__fall";
    const ELEN: f64 = 0.004;
    const NUM_VTX: usize = 80;
    const NUM_FRAME: usize = 180; // 60 fps
    const NUM_SUBSTEP: usize = 2;
    let bend = 4.0 * 1.0e-6 / ELEN; // the Darboux vector is about the half of the angle
    let prm = Params {
        dt: 1. / (60 * NUM_SUBSTEP) as f64,
        density: 2.0e-3,
        stiff_length: 300.,
        stiff_bendtwist: [bend, bend, 0.8 * bend],
        thickness: 0.003,
        stiff_contact: 50.,
        drag: 1.0,
        max_iter: 50,
        num_iter_contact: 20,
        tol: 1.0e-5,
    };
    // the bunny is about 0.2 m tall
    let (tri2vtx, vtx2xyz) = del_msh_cpu::io::wavefront_obj::load_tri_mesh::<_, usize, f32>(
        "../asset/bunny_1k.obj",
        None,
    )?;
    let vtx2xyz: Vec<[f32; 3]> = vtx2xyz.iter().map(|p| p.map(|v| v * 0.004)).collect();
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let root2xyz =
        del_msh_cpu::trimesh3_sampling::sample_poisson_disk_dart_throwing_euclidean_distance(
            &tri2vtx, &vtx2xyz, 0.0235, 20000, &mut rng,
        );
    let body = Body::new(
        tri2vtx,
        vtx2xyz.iter().map(|p| p.map(f64::from)).collect(),
        0.0005,
    );
    println!("{} roots, {} ADF nodes", root2xyz.len(), body.adf.len());
    assert!((80..=120).contains(&root2xyz.len()));
    let mut hairs: Vec<Hair> = root2xyz
        .iter()
        .map(|p| {
            let p = p.map(f64::from);
            let nrm = body.normal(&p);
            // rotate the helix around the normal until it does not intersect the bunny
            (0..100)
                .map(|_| {
                    let phase = rng.random_range(0.0..std::f64::consts::TAU);
                    Hair::new(helix_hair(&p, &nrm, phase, ELEN, NUM_VTX))
                })
                .find(|hair| min_clearance(std::slice::from_ref(hair), &body) > 0.)
                .expect("the hair always intersects the bunny")
        })
        .collect();
    // output
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out)?;
    del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join(format!("{NAME}__bunny.obj")),
        &body.tri2vtx,
        &body.vtx2xyz,
    )?;
    let (tri2vtx, vtx2xyz) = ribbons(&hairs);
    del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join(format!("{NAME}.obj")),
        &tri2vtx,
        &vtx2xyz,
    )?;
    let mut cache = del_msh_cpu::io::pc2::Writer::new(
        path_dir_out.join(format!("{NAME}.pc2")),
        vtx2xyz.len(),
        1.0,
        1.0,
    )?;
    cache.write_frame(vtx2xyz.as_flattened())?;
    for i_frame in 0..NUM_FRAME {
        for _ in 0..NUM_SUBSTEP {
            let is_converged = hairs
                .par_iter_mut()
                .map(|hair| hair.step(&body, &prm))
                .collect::<anyhow::Result<Vec<bool>>>()?;
            assert!(is_converged.iter().all(|&b| b));
        }
        cache.write_frame(ribbons(&hairs).1.as_flattened())?;
        // the hairs do not penetrate the bunny
        let clearance = min_clearance(&hairs, &body);
        if i_frame % 10 == 0 {
            println!(
                "frame {i_frame}: clearance {clearance:.5}, speed {:.3}",
                max_speed(&hairs)
            );
        }
        assert!(clearance > 0.3 * prm.thickness, "{clearance}");
    }
    cache.finish()?;
    // some hairs are lying on the bunny and are almost at rest
    assert!(min_clearance(&hairs, &body) < prm.thickness);
    assert!(max_speed(&hairs) < 0.2);
    for hair in &hairs {
        // the roots are fixed
        assert_eq!(hair.vtx2xyz[..2], hair.vtx2xyz_ini[..2]);
        // the hairs are almost inextensible
        let len = del_msh_cpu::polyline3::length(&hair.vtx2xyz);
        let len_ini = del_msh_cpu::polyline3::length(&hair.vtx2xyz_ini);
        assert!((len / len_ini - 1.).abs() < 0.01, "{len} {len_ini}");
    }
    // the hairs fall
    let mean_z = |f: fn(&Hair) -> &Vec<[f64; 3]>| {
        hairs.iter().flat_map(f).map(|p| p[2]).sum::<f64>() / (hairs.len() * NUM_VTX) as f64
    };
    assert!(mean_z(|h| &h.vtx2xyz) < mean_z(|h| &h.vtx2xyz_ini) - 0.02);
    Ok(())
}
