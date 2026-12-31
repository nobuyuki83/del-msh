//! Elastic bodies (tetrahedral meshes) with contact and friction simulated by Position Based
//! Dynamics (PBD) with the parallel Gauss-Seidel method using vertex coloring
//! [Fratarcangeli et al. 2016].
//!
//! The constraints have compliance (i.e., the inverse of the stiffness), so the solution converges
//! to that of the backward Euler method
//! - elasticity: `F = R` and `det(F) = 1` for each tetrahedron, where `F` is the deformation gradient
//!   and `R` is the closest rotation ([`del_geo_core::tet::wdwddw_corotated_wrt_node`])
//! - contact: the vertex-triangle and the edge-edge pairs of different bodies are separated at least
//!   by the thickness along the normal at the beginning of the time step
//! - container: the vertices on the surface are inside a sphere
//! - friction: the tangential displacement at the contact is zero up to the Coulomb limit
//!
//! In an iteration, a vertex collects all the constraints around it, and moves only itself to the
//! minimizer of their quadratic approximation. The vertices of the same color
//! ([`crate::vtx2color_pbd`]) are not shared by any constraint, so they are updated in parallel.
//! The coloring is updated in every time step because the contact changes the connectivity.
//!
//! The collision inside a body is not considered. There is no guarantee that the bodies do not
//! intersect if the time step is large.

use del_geo_core::mat3_col_major::{self, Mat3ColMajor};
use del_geo_core::vec3::Vec3;
use del_geo_core::{point3_contact, tet};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Params {
    /// time step
    pub dt: f64,
    pub gravity: [f64; 3],
    /// Lamé parameters
    pub lambda: f64,
    pub myu: f64,
    /// distance where the contact force starts
    pub thickness: f64,
    /// stiffness of the contact. A stiffer contact makes the convergence slow
    pub stiff_contact: f64,
    /// Coulomb friction coefficient
    pub friction: f64,
    /// sliding speed where the friction reaches the Coulomb limit
    pub eps_velocity: f64,
    /// fixed rigid sphere. The bodies are inside
    pub container_center: [f64; 3],
    pub container_rad: f64,
    /// number of the iterations in a time step
    pub num_iter: usize,
    /// factor of the successive over-relaxation. It is between zero and two
    pub omega: f64,
}

impl Params {
    /// how much a vertex violates the constraint of the container, and the outward normal
    pub fn container_depth(&self, p: &[f64; 3]) -> (f64, [f64; 3]) {
        let v = p.sub(&self.container_center);
        let r = v.norm();
        let normal = if r > 0. { v.scale(1. / r) } else { [0.; 3] };
        (r - (self.container_rad - self.thickness), normal)
    }

    /// Stiffness of the friction for the tangential displacement `disp` in a time step.
    /// The force is `force_normal * friction` if the displacement is larger than the threshold.
    fn friction_stiff(&self, force_normal: f64, disp: &[f64; 3]) -> f64 {
        self.friction * force_normal / disp.norm().max(self.eps_velocity * self.dt)
    }
}

/// Elastic bodies, which are put together in a single tetrahedral mesh.
/// A body is a set of the tetrahedra connected by the faces.
pub struct Mesh {
    pub vtx2body: Vec<usize>,
    pub vtx2mass: Vec<f64>,
    pub vtx2issurf: Vec<bool>,
    pub tet2vtx: Vec<[usize; 4]>,
    /// gradient of the shape functions in the undeformed configuration
    pub tet2dndx: Vec<[[f64; 3]; 4]>,
    pub tet2volume: Vec<f64>,
    /// triangles on the surface
    pub tri2vtx: Vec<[usize; 3]>,
    /// edges on the surface
    pub edge2vtx: Vec<[usize; 2]>,
    /// vertices on the surface in the ascending order
    pub vtxsurf2vtx: Vec<[usize; 1]>,
}

/// Contacts between two bodies, where the contact points and the normals are fixed in a time step
#[derive(Default)]
pub struct Pairs {
    /// a vertex and a triangle, or two edges
    pub pair2vtx: Vec<[usize; 4]>,
    /// coefficients to compute the relative position at the contact point
    pub pair2coeff: Vec<[f64; 4]>,
    pub pair2normal: Vec<[f64; 3]>,
}

/// values fixed during the iterations of a time step
pub struct Step<'a> {
    pub mesh: &'a Mesh,
    pub params: &'a Params,
    pub vtx2xyz_start: &'a [[f64; 3]],
    /// positions after the time step without the constraints
    pub vtx2trg: &'a [[f64; 3]],
    pub pairs: &'a Pairs,
    /// Constraints around a vertex. The tetrahedra are followed by the pairs
    pub vtx2idx: Vec<usize>,
    pub idx2elem: Vec<usize>,
    /// vertices of each color
    pub color2jdx: Vec<u32>,
    pub jdx2vtx: Vec<u32>,
}

/// values fixed during an iteration
struct Lagged {
    tet2rot: Vec<[f64; 9]>,
    /// stiffness of the friction
    pair2stiff: Vec<f64>,
    vtx2stiff: Vec<f64>,
}

/// remove the component along the unit vector `n`
fn tangent(v: &[f64; 3], n: &[f64; 3]) -> [f64; 3] {
    v.sub(&n.scale(v.dot(n)))
}

/// `m += a * I + b * n * n^T`
fn add_isotropic_and_normal(m: &mut [f64; 9], a: f64, b: f64, n: &[f64; 3]) {
    (0..3).for_each(|i| m[i * 4] += a);
    mat3_col_major::add_in_place_scaled_outer_product(m, b, n, n);
}

impl Mesh {
    /// * `vtx2xyz` - undeformed positions
    ///
    /// It is an error if there is a degenerate tetrahedron
    pub fn new(
        tet2vtx: Vec<[usize; 4]>,
        vtx2xyz: &[[f64; 3]],
        density: f64,
    ) -> anyhow::Result<Self> {
        use anyhow::Context;
        let num_vtx = vtx2xyz.len();
        let tet2tet = crate::elem2elem::from_uniform_mesh::<_, 4, 4>(
            &tet2vtx,
            &tet::FACE2IDX,
            &tet::IDX2NODE,
            num_vtx,
        );
        let tri2vtx = crate::elem2elem::extract_boundary_mesh_for_uniform_mesh(
            &tet2vtx,
            tet2tet.as_flattened(),
            &tet::FACE2IDX,
            &tet::IDX2NODE,
        );
        let tri2vtx = tri2vtx.as_chunks::<3>().0.to_vec();
        let (_, tet2body) = crate::elem2group::from_uniform_mesh_with_elem2elem(&tet2vtx, &tet2tet);
        let mut vtx2body = vec![usize::MAX; num_vtx];
        let mut vtx2mass = vec![0.; num_vtx];
        let mut tet2dndx = Vec::with_capacity(tet2vtx.len());
        let mut tet2volume = Vec::with_capacity(tet2vtx.len());
        for (i_tet, node2vtx) in tet2vtx.iter().enumerate() {
            let node2xyz = node2vtx.map(|i_vtx| vtx2xyz[i_vtx]);
            let [p0, p1, p2, p3] = &node2xyz;
            let volume = tet::volume(p0, p1, p2, p3);
            tet2dndx.push(
                tet::dndx(&node2xyz)
                    .with_context(|| format!("the tetrahedron {i_tet} is degenerate"))?,
            );
            tet2volume.push(volume);
            for &i_vtx in node2vtx {
                vtx2mass[i_vtx] += 0.25 * density * volume;
                vtx2body[i_vtx] = tet2body[i_tet];
            }
        }
        let mut vtxsurf2vtx: Vec<_> = tri2vtx.as_flattened().iter().map(|&i| [i]).collect();
        vtxsurf2vtx.sort_unstable();
        vtxsurf2vtx.dedup();
        let mut vtx2issurf = vec![false; num_vtx];
        vtxsurf2vtx.iter().for_each(|&[i]| vtx2issurf[i] = true);
        Ok(Self {
            vtx2body,
            vtx2mass,
            vtx2issurf,
            tet2vtx,
            tet2dndx,
            tet2volume,
            edge2vtx: crate::edge2vtx::from_triangle_mesh(&tri2vtx, num_vtx),
            tri2vtx,
            vtxsurf2vtx,
        })
    }

    pub fn deformation_gradient(&self, i_tet: usize, vtx2xyz: &[[f64; 3]]) -> [f64; 9] {
        let node2xyz = self.tet2vtx[i_tet].map(|i_vtx| vtx2xyz[i_vtx]);
        tet::deformation_gradient(&self.tet2dndx[i_tet], &node2xyz)
    }

    /// Vertex-triangle and edge-edge pairs of different bodies that can be in contact while the
    /// vertices move from `vtx2xyz0` to `vtx2xyz1`. The contact point and the normal are at `vtx2xyz0`.
    ///
    /// * `margin` - the pairs are found if they can be closer than this distance
    pub fn find_pairs(&self, vtx2xyz0: &[[f64; 3]], vtx2xyz1: &[[f64; 3]], margin: f64) -> Pairs {
        let new_pair = |node2vtx: [usize; 4], node2coeff: fn(&[[f64; 3]; 4]) -> [f64; 4]| {
            let node2xyz = node2vtx.map(|i_vtx| vtx2xyz0[i_vtx]);
            let node2coeff = node2coeff(&node2xyz);
            let v0 = point3_contact::relative_vector(&node2xyz, &node2coeff);
            let node2xyz = node2vtx.map(|i_vtx| vtx2xyz1[i_vtx]);
            let v1 = point3_contact::relative_vector(&node2xyz, &node2coeff);
            let is_near = v0.norm() < margin + v1.sub(&v0).norm();
            is_near.then(|| (node2vtx, (node2coeff, v0.normalize())))
        };
        let positions = (vtx2xyz0, vtx2xyz1);
        let mut pairs = self.near_elements(&self.vtxsurf2vtx, &self.tri2vtx, positions, margin);
        let edges = self.near_elements(&self.edge2vtx, &self.edge2vtx, positions, margin);
        let mut pairs: Vec<_> = pairs
            .par_drain(..)
            .filter_map(|(i, j)| {
                let ([i0], [j0, j1, j2]) = (self.vtxsurf2vtx[i], self.tri2vtx[j]);
                new_pair([i0, j0, j1, j2], point3_contact::node2coeff_point_tri)
            })
            .collect();
        pairs.par_extend(edges.into_par_iter().filter_map(|(i, j)| {
            let ([i0, i1], [j0, j1]) = (self.edge2vtx[i], self.edge2vtx[j]);
            (self.vtx2body[i0] < self.vtx2body[j0])
                .then(|| new_pair([i0, i1, j0, j1], point3_contact::node2coeff_edge_edge))
                .flatten()
        }));
        let (pair2vtx, (pair2coeff, pair2normal)) = pairs.into_iter().unzip();
        Pairs {
            pair2vtx,
            pair2coeff,
            pair2normal,
        }
    }

    /// pairs of the elements of different bodies whose bounding boxes of the motion are close
    fn near_elements<const N: usize, const M: usize>(
        &self,
        elem2vtx_a: &[[usize; N]],
        elem2vtx_b: &[[usize; M]],
        (vtx2xyz0, vtx2xyz1): (&[[f64; 3]], &[[f64; 3]]),
        margin: f64,
    ) -> Vec<(usize, usize)> {
        let vtx2xyz_f32: Vec<[f32; 3]> = vtx2xyz0.iter().map(|p| p.map(|v| v as f32)).collect();
        let elem2center = crate::elem2center::from_uniform_mesh_as_points(elem2vtx_b, &vtx2xyz_f32);
        let node2elem_btree = crate::bvhnodes_morton::from_vtx2xyz::<usize, 3>(&elem2center);
        let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
            0,
            &node2elem_btree,
            elem2vtx_b,
            vtx2xyz0,
            Some(vtx2xyz1),
        );
        elem2vtx_a
            .par_iter()
            .enumerate()
            .flat_map_iter(|(i_elem, node2vtx)| {
                let i_body = self.vtx2body[node2vtx[0]];
                let mut min = [f64::MAX; 3];
                let mut max = [f64::MIN; 3];
                for p in node2vtx.iter().flat_map(|&i| [&vtx2xyz0[i], &vtx2xyz1[i]]) {
                    min = std::array::from_fn(|i| min[i].min(p[i] - margin));
                    max = std::array::from_fn(|i| max[i].max(p[i] + margin));
                }
                let mut pairs = vec![];
                let mut stack = vec![0];
                while let Some(i_node) = stack.pop() {
                    let aabb = &node2aabb[i_node];
                    if !(0..3).all(|i| min[i] < aabb[i + 3] && aabb[i] < max[i]) {
                        continue;
                    }
                    let [_, i0, i1] = node2elem_btree[i_node];
                    if i1 != usize::MAX {
                        stack.extend([i1, i0]);
                    } else if self.vtx2body[elem2vtx_b[i0][0]] != i_body {
                        pairs.push((i_elem, i0));
                    }
                }
                pairs
            })
            .collect()
    }

    /// Advance the time by `params.dt`
    ///
    /// # Return
    /// the number of the contact pairs and the number of the colors
    pub fn step(
        &self,
        params: &Params,
        vtx2xyz: &mut [[f64; 3]],
        vtx2velo: &mut [[f64; 3]],
    ) -> anyhow::Result<(usize, usize)> {
        let dt = params.dt;
        let vtx2xyz_start = vtx2xyz.to_vec();
        for (p, v) in vtx2xyz.iter_mut().zip(vtx2velo.iter()) {
            *p = p.add(&v.scale(dt)).add(&params.gravity.scale(dt * dt));
        }
        let vtx2trg = vtx2xyz.to_vec();
        // additional margin because the motion is changed by the constraints
        let pairs = self.find_pairs(&vtx2xyz_start, &vtx2trg, 2. * params.thickness);
        let step = Step::new(self, params, &vtx2xyz_start, &vtx2trg, &pairs)?;
        for _iter in 0..params.num_iter {
            step.iterate(vtx2xyz);
        }
        for ((v, p1), p0) in vtx2velo.iter_mut().zip(vtx2xyz.iter()).zip(&vtx2xyz_start) {
            *v = p1.sub(p0).scale(1. / dt);
        }
        Ok((pairs.pair2vtx.len(), step.color2jdx.len() - 1))
    }
}

impl<'a> Step<'a> {
    /// Color the vertices such that the vertices sharing a tetrahedron or a pair have different colors.
    /// It is an error if too many colors are necessary.
    pub fn new(
        mesh: &'a Mesh,
        params: &'a Params,
        vtx2xyz_start: &'a [[f64; 3]],
        vtx2trg: &'a [[f64; 3]],
        pairs: &'a Pairs,
    ) -> anyhow::Result<Self> {
        let num_vtx = vtx2trg.len();
        let elem2vtx = [&mesh.tet2vtx[..], &pairs.pair2vtx[..]].concat();
        let (vtx2idx, idx2elem) = crate::vtx2elem::from_uniform_mesh(&elem2vtx, num_vtx);
        let (num_color, vtx2color) = crate::vtx2color_pbd::from_uniform_mesh_with_vtx2elem(
            &elem2vtx, num_vtx, &vtx2idx, &idx2elem, 0,
        )?;
        let (color2jdx, jdx2vtx) = crate::vtx2color_pbd::color2vtx(&vtx2color, num_color);
        Ok(Self {
            mesh,
            params,
            vtx2xyz_start,
            vtx2trg,
            pairs,
            vtx2idx,
            idx2elem,
            color2jdx,
            jdx2vtx,
        })
    }

    /// How much the constraint is violated and the displacement in the time step at the contact point
    fn pair_depth_and_disp(&self, i_pair: usize, vtx2xyz: &[[f64; 3]]) -> (f64, [f64; 3]) {
        let (node2vtx, coeff) = (self.pairs.pair2vtx[i_pair], &self.pairs.pair2coeff[i_pair]);
        let normal = &self.pairs.pair2normal[i_pair];
        let v1 = point3_contact::relative_vector(&node2vtx.map(|i| vtx2xyz[i]), coeff);
        let v0 = point3_contact::relative_vector(&node2vtx.map(|i| self.vtx2xyz_start[i]), coeff);
        let disp = tangent(&v1.sub(&v0), normal);
        (self.params.thickness - v1.dot(normal), disp)
    }

    fn lagged(&self, vtx2xyz: &[[f64; 3]]) -> Lagged {
        let (mesh, params) = (self.mesh, self.params);
        Lagged {
            tet2rot: (0..mesh.tet2vtx.len())
                .into_par_iter()
                .map(|i_tet| {
                    mat3_col_major::closest_rotation(&mesh.deformation_gradient(i_tet, vtx2xyz))
                })
                .collect(),
            pair2stiff: (0..self.pairs.pair2vtx.len())
                .into_par_iter()
                .map(|i_pair| {
                    let (depth, disp) = self.pair_depth_and_disp(i_pair, vtx2xyz);
                    params.friction_stiff(params.stiff_contact * depth.max(0.), &disp)
                })
                .collect(),
            vtx2stiff: (0..vtx2xyz.len())
                .into_par_iter()
                .map(|i_vtx| {
                    let p = &vtx2xyz[i_vtx];
                    let (depth, normal) = params.container_depth(p);
                    if depth <= 0. || !mesh.vtx2issurf[i_vtx] {
                        return 0.;
                    }
                    let disp = tangent(&p.sub(&self.vtx2xyz_start[i_vtx]), &normal);
                    params.friction_stiff(params.stiff_contact * depth, &disp)
                })
                .collect(),
        }
    }

    /// Gradient of the energy w.r.t. the position of a vertex, and the hessian of a quadratic function
    /// that is not smaller than the energy except for the contact. The last value is whether the vertex can be in contact.
    fn dwddw(
        &self,
        i_vtx: usize,
        vtx2xyz: &[[f64; 3]],
        lagged: &Lagged,
    ) -> ([f64; 3], [f64; 9], bool) {
        let (mesh, params) = (self.mesh, self.params);
        let p = &vtx2xyz[i_vtx];
        let inertia = mesh.vtx2mass[i_vtx] / (params.dt * params.dt);
        let mut dw = p.sub(&self.vtx2trg[i_vtx]).scale(inertia);
        let mut ddw = <[f64; 9]>::from_diagonal(&[inertia; 3]);
        let (depth, normal) = params.container_depth(p);
        let mut is_near = depth > -params.thickness;
        if mesh.vtx2issurf[i_vtx] {
            let stiff = if depth > 0. { params.stiff_contact } else { 0. };
            let stiff_friction = lagged.vtx2stiff[i_vtx];
            let disp = tangent(&p.sub(&self.vtx2xyz_start[i_vtx]), &normal);
            dw.add_in_place(&normal.scale(stiff * depth));
            dw.add_in_place(&disp.scale(stiff_friction));
            add_isotropic_and_normal(&mut ddw, stiff_friction, stiff - stiff_friction, &normal);
        }
        for &i_elem in &self.idx2elem[self.vtx2idx[i_vtx]..self.vtx2idx[i_vtx + 1]] {
            let Some(i_pair) = i_elem.checked_sub(mesh.tet2vtx.len()) else {
                let i_tet = i_elem;
                let node2vtx = &mesh.tet2vtx[i_tet];
                let i_node = node2vtx.iter().position(|&j_vtx| j_vtx == i_vtx).unwrap();
                let (_, dw_tet, ddw_tet) = tet::wdwddw_corotated_wrt_node(
                    &mesh.deformation_gradient(i_tet, vtx2xyz),
                    &lagged.tet2rot[i_tet],
                    &mesh.tet2dndx[i_tet][i_node],
                    params.lambda,
                    params.myu,
                );
                dw.add_in_place(&dw_tet.scale(mesh.tet2volume[i_tet]));
                ddw = ddw.add(&ddw_tet.scale(mesh.tet2volume[i_tet]));
                continue;
            };
            is_near = true;
            let node2vtx = &self.pairs.pair2vtx[i_pair];
            let i_node = node2vtx.iter().position(|&j_vtx| j_vtx == i_vtx).unwrap();
            let coeff = self.pairs.pair2coeff[i_pair][i_node];
            let normal = &self.pairs.pair2normal[i_pair];
            let (depth, disp) = self.pair_depth_and_disp(i_pair, vtx2xyz);
            let stiff = if depth > 0. { params.stiff_contact } else { 0. };
            let stiff_friction = lagged.pair2stiff[i_pair];
            dw.add_in_place(&normal.scale(-coeff * stiff * depth));
            dw.add_in_place(&disp.scale(coeff * stiff_friction));
            let sqcoeff = coeff * coeff;
            add_isotropic_and_normal(
                &mut ddw,
                sqcoeff * stiff_friction,
                sqcoeff * (stiff - stiff_friction),
                normal,
            );
        }
        (dw, ddw, is_near)
    }

    /// Gauss-Seidel iteration where the vertices of the same color are updated in parallel.
    ///
    /// The over-relaxation is not used for the vertices that can be in contact, because they can go
    /// back and forth between the both sides of the boundary of the inequality constraint.
    pub fn iterate(&self, vtx2xyz: &mut [[f64; 3]]) {
        let lagged = self.lagged(vtx2xyz);
        for range in self.color2jdx.windows(2) {
            let vtxs = &self.jdx2vtx[range[0] as usize..range[1] as usize];
            let updated: Vec<_> = vtxs
                .par_iter()
                .with_min_len(16)
                .map(|&i_vtx| {
                    let i_vtx = i_vtx as usize;
                    let (dw, ddw, is_near) = self.dwddw(i_vtx, vtx2xyz, &lagged);
                    let omega = if is_near { 1. } else { self.params.omega };
                    // the matrix is positive definite because of the inertia
                    let step = ddw.try_inverse().unwrap().mult_vec(&dw);
                    vtx2xyz[i_vtx].sub(&step.scale(omega))
                })
                .collect();
            for (&i_vtx, p) in vtxs.iter().zip(updated) {
                vtx2xyz[i_vtx as usize] = p;
            }
        }
    }

    /// norm of the gradient of the energy. This is zero if the iteration converges
    pub fn residual(&self, vtx2xyz: &[[f64; 3]]) -> f64 {
        let lagged = self.lagged(vtx2xyz);
        (0..vtx2xyz.len())
            .into_par_iter()
            .map(|i_vtx| self.dwddw(i_vtx, vtx2xyz, &lagged).0.squared_norm())
            .sum::<f64>()
            .sqrt()
    }

    /// energy of the inertia and the elasticity
    pub fn energy_without_contact(&self, vtx2xyz: &[[f64; 3]]) -> f64 {
        let (mesh, params) = (self.mesh, self.params);
        let inertia: f64 = (0..vtx2xyz.len())
            .map(|i| mesh.vtx2mass[i] * vtx2xyz[i].sub(&self.vtx2trg[i]).squared_norm())
            .sum();
        let elastic: f64 = (0..mesh.tet2vtx.len())
            .map(|i_tet| {
                let f = mesh.deformation_gradient(i_tet, vtx2xyz);
                let r = mat3_col_major::closest_rotation(&f);
                let (w, _, _) =
                    tet::wdwddw_corotated_wrt_node(&f, &r, &[0.; 3], params.lambda, params.myu);
                mesh.tet2volume[i_tet] * w
            })
            .sum();
        0.5 * inertia / (params.dt * params.dt) + elastic
    }
}
