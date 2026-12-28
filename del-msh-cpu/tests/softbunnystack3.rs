//! Elastic Stanford bunnies (tetrahedral meshes) are dropped in a spherical container and stack
//! with friction. This is the 3D version of `softballstack2.rs`.
//!
//! The tetrahedral mesh is made by the isosurface stuffing ([`del_msh_cpu::isosurface_stuffing`]).
//! The elastic potential is either of
//! - the St.Venant-Kirchhoff material ([`del_geo_core::tet::wdwddw_stvk`]). This is only for stiff
//!   bunnies because a tetrahedron can be inverted under large compression
//! - the compressible Neo-Hookean material ([`del_geo_core::tet::wdwddw_neohookean`]). This is also
//!   for soft bunnies because the energy is infinite for a collapsed tetrahedron
//!
//! The contact is handled by the Incremental Potential Contact [Li et al. 2020]
//! - bunny vs container: the barrier for the vertices ([`del_geo_core::sphere::wdwddw_barrier_inside`])
//! - bunny vs bunny: the barrier for the vertex-triangle and the edge-edge pairs on the surfaces
//!   ([`del_geo_core::point3_contact::wdwddw_barrier`])
//! - friction: the lagged friction potential ([`del_geo_core::point3_contact::wdwddw_friction`])
//!
//! The collision inside a bunny (e.g., between the ears) is not considered.

use del_geo_core::vec3::Vec3;
use del_geo_core::{aabb3, ccd3, point3_contact, sphere};
use del_msh_cpu::linear_solver::sparse_ilu;
use del_msh_cpu::linear_solver::sparse_square::MatrixOwned;
use del_msh_cpu::vtx2xn;
use rayon::prelude::*;

const GRAVITY: f64 = 9.8;

/// fixed rigid sphere. The bunnies are inside
struct Container {
    center: [f64; 3],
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

/// constitutive model of the bunnies
#[derive(Clone, Copy)]
enum Material {
    StVenantKirchhoff,
    /// compressible
    NeoHookean,
}

/// range of the elements that belong to a bunny
struct Bunny {
    range2vtx: std::ops::Range<usize>,
    /// in `Bunnies::tri2vtx`
    range2tri: std::ops::Range<usize>,
    /// in `Bunnies::edge2vtx`
    range2edge: std::ops::Range<usize>,
}

/// elastic bunnies, which are put together in a single mesh
struct Bunnies {
    tet2vtx: Vec<[usize; 4]>,
    vtx2xyz_ini: Vec<[f64; 3]>,
    vtx2mass: Vec<f64>,
    /// triangles on the surface
    tri2vtx: Vec<[usize; 3]>,
    /// edges on the surface
    edge2vtx: Vec<[usize; 2]>,
    /// vertices on the surface in the ascending order
    vtxsurf2vtx: Vec<usize>,
    bunnies: Vec<Bunny>,
    material: Material,
    lambda: f64,
    myu: f64,
}

/// pair of primitives of different bunnies
#[derive(Clone, Copy)]
enum Pair {
    VtxTri([usize; 4]),
    EdgeEdge([usize; 4]),
}

/// friction where the contact force, the normal and the contact point are fixed (i.e., lagged)
struct Friction {
    /// four nodes of the pair. All the same for the contact with the container
    node2vtx: [usize; 4],
    /// coefficients to compute the relative displacement at the contact point
    node2coeff: [f64; 4],
    normal: [f64; 3],
    force: f64,
}

/// values fixed during the minimization of the incremental potential
struct Lagged<'a> {
    dt: f64,
    vtx2xyz_start: &'a [[f64; 3]],
    /// positions after the step without any force
    vtx2trg: &'a [[f64; 3]],
    frictions: Vec<Friction>,
}

struct State {
    vtx2xyz: Vec<[f64; 3]>,
    vtx2velo: Vec<[f64; 3]>,
}

/// Tetrahedral mesh of the Stanford bunny whose longest side is one
/// * `ndiv` - resolution of the background lattice
#[allow(clippy::type_complexity)]
fn bunny_tet_mesh(ndiv: usize) -> anyhow::Result<(Vec<[usize; 4]>, Vec<[f64; 3]>)> {
    use del_msh_cpu::{isosurface_stuffing, trimesh3_proximity};
    // leave a margin around the bunny in the unit cube
    let size = 0.9;
    let (tri2vtx, vtx2xyz) = del_msh_cpu::io_wavefront_obj::load_tri_mesh::<_, usize, f64>(
        "../asset/bunny_1k.obj",
        Some(size),
    )?;
    let pseudo_normals = trimesh3_proximity::PseudoNormals::new(&tri2vtx, &vtx2xyz);
    let node2tri_btree =
        del_msh_cpu::bvhnodes_topdown_trimesh3::from_triangle_mesh(&tri2vtx, &vtx2xyz);
    let node2aabb = del_msh_cpu::bvhnode2aabb3::from_uniform_mesh_with_bvh::<usize, f64, 3>(
        0,
        &node2tri_btree,
        &tri2vtx,
        &vtx2xyz,
        None,
    );
    let (lattice_tet2vtx, lattice_vtx2xyz) =
        isosurface_stuffing::bcc_lattice(ndiv, 1. / ndiv as f64, &[-0.5; 3]);
    let lattice_vtx2sdf = trimesh3_proximity::signed_distance_with_bvh(
        &tri2vtx,
        &vtx2xyz,
        &pseudo_normals,
        &node2tri_btree,
        &node2aabb,
        &lattice_vtx2xyz,
    );
    let (tet2vtx, vtx2xyz, _) =
        isosurface_stuffing::from_lattice(&lattice_tet2vtx, &lattice_vtx2xyz, &lattice_vtx2sdf);
    let vtx2xyz = vtx2xyz.iter().map(|p| p.scale(1. / size)).collect();
    Ok((tet2vtx, vtx2xyz))
}

/// bounding box of the vertices while they move from `vtx2xyz0` to `vtx2xyz1`
fn vtx2aabb_swept(
    vtxs: impl IntoIterator<Item = usize>,
    vtx2xyz0: &[[f64; 3]],
    vtx2xyz1: &[[f64; 3]],
) -> [f64; 6] {
    let mut aabb = [f64::MAX, f64::MAX, f64::MAX, f64::MIN, f64::MIN, f64::MIN];
    for i_vtx in vtxs {
        for p in [&vtx2xyz0[i_vtx], &vtx2xyz1[i_vtx]] {
            for i in 0..3 {
                aabb[i] = aabb[i].min(p[i]);
                aabb[i + 3] = aabb[i + 3].max(p[i]);
            }
        }
    }
    aabb
}

/// whether the distance between the bounding boxes is smaller than `margin` for all the axes
fn is_close(a: &[f64; 6], b: &[f64; 6], margin: f64) -> bool {
    (0..3).all(|i| a[i] < b[i + 3] + margin && b[i] < a[i + 3] + margin)
}

impl Pair {
    fn node2vtx(&self) -> &[usize; 4] {
        match self {
            Pair::VtxTri(node2vtx) | Pair::EdgeEdge(node2vtx) => node2vtx,
        }
    }

    fn node2xyz(&self, vtx2xyz: &[[f64; 3]]) -> [[f64; 3]; 4] {
        self.node2vtx().map(|i_vtx| vtx2xyz[i_vtx])
    }

    /// coefficients of the nearest points
    fn node2coeff(&self, node2xyz: &[[f64; 3]; 4]) -> [f64; 4] {
        match self {
            Pair::VtxTri(_) => point3_contact::node2coeff_point_tri(node2xyz),
            Pair::EdgeEdge(_) => point3_contact::node2coeff_edge_edge(node2xyz),
        }
    }

    #[allow(clippy::type_complexity)]
    fn wdwddw_barrier(
        &self,
        contact: &Contact,
        vtx2xyz: &[[f64; 3]],
    ) -> Option<(f64, [[f64; 3]; 4], [[[f64; 9]; 4]; 4])> {
        let node2xyz = self.node2xyz(vtx2xyz);
        let node2coeff = self.node2coeff(&node2xyz);
        let wdwddw = match self {
            Pair::VtxTri(_) => point3_contact::wdwddw_barrier::<f64, 1>,
            Pair::EdgeEdge(_) => point3_contact::wdwddw_barrier::<f64, 2>,
        };
        wdwddw(&node2xyz, &node2coeff, contact.dhat, contact.stiff, true)
    }

    /// largest ratio of the motion (up to one) where the pair does not intersect
    fn max_step(&self, vtx2xyz0: &[[f64; 3]], vtx2xyz1: &[[f64; 3]]) -> f64 {
        let (s, e) = (self.node2xyz(vtx2xyz0), self.node2xyz(vtx2xyz1));
        let nearest = |x: &[[f64; 3]; 4]| self.node2coeff(x);
        match self {
            Pair::VtxTri(_) => ccd3::conservative_time::<_, 1>(&s, &e, nearest, 0.1),
            Pair::EdgeEdge(_) => ccd3::conservative_time::<_, 2>(&s, &e, nearest, 0.1),
        }
    }
}

impl Bunnies {
    /// * `tet2vtx`, `vtx2xyz` - mesh of a bunny
    /// * `transforms` - rotation matrix (column-major) and translation of each bunny
    fn new(
        tet2vtx: &[[usize; 4]],
        vtx2xyz: &[[f64; 3]],
        transforms: &[([f64; 9], [f64; 3])],
        material: Material,
        young: f64,
        poisson: f64,
        density: f64,
    ) -> Self {
        let num_vtx = vtx2xyz.len();
        let tet2tet = del_msh_cpu::elem2elem::from_uniform_mesh::<_, 4, 4>(
            tet2vtx,
            &del_geo_core::tet::FACE2IDX,
            &del_geo_core::tet::IDX2NODE,
            num_vtx,
        );
        // a bunny is a single connected mesh
        let (num_group, _) =
            del_msh_cpu::elem2group::from_uniform_mesh_with_elem2elem(tet2vtx, &tet2tet);
        assert_eq!(num_group, 1);
        let tri2vtx = del_msh_cpu::elem2elem::extract_boundary_mesh_for_uniform_mesh(
            tet2vtx,
            tet2tet.as_flattened(),
            &del_geo_core::tet::FACE2IDX,
            &del_geo_core::tet::IDX2NODE,
        );
        let tri2vtx = tri2vtx.as_chunks::<3>().0;
        let edge2vtx = del_msh_cpu::edge2vtx::from_triangle_mesh(tri2vtx, num_vtx);
        let mut vtxsurf2vtx = tri2vtx.as_flattened().to_vec();
        vtxsurf2vtx.sort_unstable();
        vtxsurf2vtx.dedup();
        let mut vtx2mass = vec![0.; num_vtx];
        for node2vtx in tet2vtx {
            let [p0, p1, p2, p3] = node2vtx.map(|i_vtx| vtx2xyz[i_vtx]);
            let mass = density * del_geo_core::tet::volume(&p0, &p1, &p2, &p3);
            node2vtx.iter().for_each(|&i| vtx2mass[i] += 0.25 * mass);
        }
        let mut res = Self {
            tet2vtx: vec![],
            vtx2xyz_ini: vec![],
            vtx2mass: vec![],
            tri2vtx: vec![],
            edge2vtx: vec![],
            vtxsurf2vtx: vec![],
            bunnies: vec![],
            material,
            lambda: young * poisson / ((1. + poisson) * (1. - 2. * poisson)),
            myu: young / (2. * (1. + poisson)),
        };
        for (i_bunny, (rot, trans)) in transforms.iter().enumerate() {
            let offset = i_bunny * num_vtx;
            res.tet2vtx
                .extend(tet2vtx.iter().map(|t| t.map(|i| i + offset)));
            res.tri2vtx
                .extend(tri2vtx.iter().map(|t| t.map(|i| i + offset)));
            res.edge2vtx
                .extend(edge2vtx.iter().map(|e| e.map(|i| i + offset)));
            res.vtxsurf2vtx
                .extend(vtxsurf2vtx.iter().map(|i| i + offset));
            res.vtx2mass.extend(&vtx2mass);
            res.vtx2xyz_ini.extend(
                vtx2xyz
                    .iter()
                    .map(|p| del_geo_core::mat3_col_major::mult_vec(rot, p).add(trans)),
            );
            let range = |num: usize| i_bunny * num..(i_bunny + 1) * num;
            res.bunnies.push(Bunny {
                range2vtx: range(num_vtx),
                range2tri: range(tri2vtx.len()),
                range2edge: range(edge2vtx.len()),
            });
        }
        res
    }

    fn weight(&self) -> f64 {
        self.vtx2mass.iter().sum::<f64>() * GRAVITY
    }

    fn center_of_mass(&self, vtx2xyz: &[[f64; 3]]) -> [f64; 3] {
        let sum = std::iter::zip(vtx2xyz, &self.vtx2mass)
            .fold([0.; 3], |sum, (p, &m)| sum.add(&p.scale(m)));
        sum.scale(GRAVITY / self.weight())
    }

    /// surface mesh without the internal vertices
    fn surface_tri2vtx(&self) -> Vec<[usize; 3]> {
        self.tri2vtx
            .iter()
            .map(|t| t.map(|i_vtx| self.vtxsurf2vtx.binary_search(&i_vtx).unwrap()))
            .collect()
    }

    /// positions of the vertices of [`Self::surface_tri2vtx`]
    fn surface_vtx2xyz(&self, vtx2xyz: &[[f64; 3]]) -> Vec<[f64; 3]> {
        self.vtxsurf2vtx.iter().map(|&i| vtx2xyz[i]).collect()
    }

    /// Vertex-triangle and edge-edge pairs of different bunnies that can be closer than `margin`
    /// while the vertices move from `vtx2xyz0` to `vtx2xyz1`
    fn pairs(&self, vtx2xyz0: &[[f64; 3]], vtx2xyz1: &[[f64; 3]], margin: f64) -> Vec<Pair> {
        /// elements of a bunny that are close to `aabb` with their bounding boxes
        fn cull<const N: usize>(
            elem2vtx: &[[usize; N]],
            aabb: &[f64; 6],
            margin: f64,
            swept: impl Fn(&[usize]) -> [f64; 6],
        ) -> Vec<([usize; N], [f64; 6])> {
            elem2vtx
                .iter()
                .map(|node2vtx| (*node2vtx, swept(node2vtx)))
                .filter(|(_, aabb_elem)| is_close(aabb_elem, aabb, margin))
                .collect()
        }
        let swept = |vtxs: &[usize]| vtx2aabb_swept(vtxs.iter().copied(), vtx2xyz0, vtx2xyz1);
        let bunny2aabb: Vec<_> = self
            .bunnies
            .iter()
            .map(|b| vtx2aabb_swept(b.range2vtx.clone(), vtx2xyz0, vtx2xyz1))
            .collect();
        let num_bunny = self.bunnies.len();
        let bunny_pairs: Vec<_> = itertools::iproduct!(0..num_bunny, 0..num_bunny)
            .filter(|&(i, j)| i != j && is_close(&bunny2aabb[i], &bunny2aabb[j], margin))
            .collect();
        bunny_pairs
            .par_iter()
            .flat_map_iter(|&(i, j)| {
                let mut pairs = vec![];
                let (bunny_i, bunny_j) = (&self.bunnies[i], &self.bunnies[j]);
                let (aabb_i, aabb_j) = (&bunny2aabb[i], &bunny2aabb[j]);
                let tris = cull(
                    &self.tri2vtx[bunny_j.range2tri.clone()],
                    aabb_i,
                    margin,
                    swept,
                );
                for &i_vtx in &self.vtxsurf2vtx {
                    if !bunny_i.range2vtx.contains(&i_vtx) {
                        continue;
                    }
                    let aabb = swept(&[i_vtx]);
                    if !is_close(&aabb, aabb_j, margin) {
                        continue;
                    }
                    for ([j0, j1, j2], aabb_tri) in &tris {
                        if is_close(&aabb, aabb_tri, margin) {
                            pairs.push(Pair::VtxTri([i_vtx, *j0, *j1, *j2]));
                        }
                    }
                }
                if i < j {
                    let edges_i = cull(
                        &self.edge2vtx[bunny_i.range2edge.clone()],
                        aabb_j,
                        margin,
                        swept,
                    );
                    let edges_j = cull(
                        &self.edge2vtx[bunny_j.range2edge.clone()],
                        aabb_i,
                        margin,
                        swept,
                    );
                    for (([i0, i1], a), ([j0, j1], b)) in itertools::iproduct!(&edges_i, &edges_j) {
                        if is_close(a, b, margin) {
                            pairs.push(Pair::EdgeEdge([*i0, *i1, *j0, *j1]));
                        }
                    }
                }
                pairs
            })
            .collect()
    }

    /// largest ratio of the motion (up to one) where the bunnies do not collide with each other
    fn max_step(&self, vtx2xyz0: &[[f64; 3]], vtx2xyz1: &[[f64; 3]]) -> f64 {
        self.pairs(vtx2xyz0, vtx2xyz1, 0.)
            .par_iter()
            .map(|pair| pair.max_step(vtx2xyz0, vtx2xyz1))
            .reduce(|| 1., f64::min)
    }

    /// contact forces used for the friction
    fn frictions(
        &self,
        container: &Container,
        contact: &Contact,
        vtx2xyz: &[[f64; 3]],
    ) -> Vec<Friction> {
        let mut frictions = vec![];
        for &i_vtx in &self.vtxsurf2vtx {
            let force = container.force(contact, &vtx2xyz[i_vtx]);
            if force.norm() > 0. {
                frictions.push(Friction {
                    node2vtx: [i_vtx; 4],
                    node2coeff: [1., 0., 0., 0.],
                    normal: force.normalize(),
                    force: force.norm(),
                });
            }
        }
        for pair in self.pairs(vtx2xyz, vtx2xyz, contact.dhat) {
            let node2xyz = pair.node2xyz(vtx2xyz);
            let node2coeff = pair.node2coeff(&node2xyz);
            let Some((_, dw, _)) = pair.wdwddw_barrier(contact, vtx2xyz) else {
                continue;
            };
            // the forces on the nodes of the same side are parallel
            let force: f64 = 0.5 * dw.iter().map(|g| g.norm()).sum::<f64>();
            frictions.push(Friction {
                node2vtx: *pair.node2vtx(),
                node2coeff,
                normal: point3_contact::relative_vector(&node2xyz, &node2coeff).normalize(),
                force,
            });
        }
        frictions
    }

    /// Energy, its gradient, and the positive semi-definite approximation of its hessian for
    /// elasticity + gravity + contact + friction + inertia.
    /// `None` if a vertex is outside the container, or if a tetrahedron of the Neo-Hookean material
    /// is inverted.
    #[allow(clippy::type_complexity)]
    fn wdwddw(
        &self,
        container: &Container,
        contact: &Contact,
        vtx2xyz: &[[f64; 3]],
        lagged: Option<&Lagged>,
    ) -> Option<(f64, Vec<[f64; 3]>, MatrixOwned<[f64; 9], usize>)> {
        use del_geo_core::matn_col_major::add_in_place;
        let elastics: Vec<_> = self
            .tet2vtx
            .par_iter()
            .map(|node2vtx| {
                let wdwddw = match self.material {
                    Material::StVenantKirchhoff => del_geo_core::tet::wdwddw_stvk,
                    Material::NeoHookean => del_geo_core::tet::wdwddw_neohookean,
                };
                wdwddw(
                    &node2vtx.map(|i_vtx| self.vtx2xyz_ini[i_vtx]),
                    &node2vtx.map(|i_vtx| vtx2xyz[i_vtx]),
                    self.lambda,
                    self.myu,
                    true,
                )
            })
            .collect::<Option<_>>()?;
        let barriers: Vec<_> = self
            .pairs(vtx2xyz, vtx2xyz, contact.dhat)
            .into_par_iter()
            .filter_map(|pair| {
                pair.wdwddw_barrier(contact, vtx2xyz)
                    .map(|wdwddw| (*pair.node2vtx(), wdwddw))
            })
            .collect();
        let frictions = lagged.map_or(&[][..], |lagged| &lagged.frictions);
        // the sparsity pattern changes with the contact
        let mut mat = {
            let mut elem2vtx = self.tet2vtx.clone();
            elem2vtx.extend(barriers.iter().map(|(node2vtx, _)| node2vtx));
            elem2vtx.extend(
                frictions
                    .iter()
                    .map(|f| f.node2vtx)
                    .filter(|node2vtx| node2vtx[0] != node2vtx[1]),
            );
            let (vtx2idx, idx2vtx) =
                del_msh_cpu::vtx2vtx::from_uniform_mesh(&elem2vtx, vtx2xyz.len(), false);
            MatrixOwned::<[f64; 9], usize>::from_vtx2vtx(&vtx2idx, &idx2vtx)
        };
        let mut col2idx = vec![];
        let mut vtx2dw = vec![[0.; 3]; vtx2xyz.len()];
        let mut w = 0.;
        let elastics = std::iter::zip(&self.tet2vtx, &elastics);
        let barriers = barriers.iter().map(|(node2vtx, wdwddw)| (node2vtx, wdwddw));
        for (node2vtx, (w_e, dw_e, ddw_e)) in elastics.chain(barriers) {
            w += w_e;
            for (&i_vtx, dw) in node2vtx.iter().zip(dw_e) {
                vtx2dw[i_vtx].add_in_place(dw);
            }
            mat.merge(ddw_e, node2vtx, &mut col2idx);
        }
        for (i_vtx, p) in vtx2xyz.iter().enumerate() {
            let weight = self.vtx2mass[i_vtx] * GRAVITY;
            let (w_c, dw_c, ddw_c) = container.wdwddw_barrier(contact, p)?;
            w += w_c + weight * p[2];
            vtx2dw[i_vtx].add_in_place(&dw_c);
            vtx2dw[i_vtx][2] += weight;
            add_in_place(&mut mat.row2val[i_vtx], &ddw_c);
        }
        let Some(lagged) = lagged else {
            return Some((w, vtx2dw, mat));
        };
        let dt = lagged.dt;
        for f in frictions {
            let (w_f, dw_f, ddw_f) = f.wdwddw(contact, lagged.vtx2xyz_start, vtx2xyz, dt);
            w += w_f;
            for (&i_vtx, &c) in f.node2vtx.iter().zip(&f.node2coeff) {
                vtx2dw[i_vtx].add_in_place(&dw_f.scale(c));
            }
            if f.is_container() {
                add_in_place(&mut mat.row2val[f.node2vtx[0]], &ddw_f);
            } else {
                let ddw_f = f
                    .node2coeff
                    .map(|ci| f.node2coeff.map(|cj| ddw_f.map(|v| ci * cj * v)));
                mat.merge(&ddw_f, &f.node2vtx, &mut col2idx);
            }
        }
        for (i_vtx, p) in vtx2xyz.iter().enumerate() {
            let coeff = self.vtx2mass[i_vtx] / (dt * dt);
            let d = p.sub(&lagged.vtx2trg[i_vtx]);
            w += 0.5 * coeff * d.squared_norm();
            vtx2dw[i_vtx].add_in_place(&d.scale(coeff));
            for i_dim in 0..3 {
                mat.row2val[i_vtx][i_dim * 4] += coeff;
            }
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
        let norm = |v: &[[f64; 3]]| vtx2xn::dot(v, v).sqrt();
        let vtx2xyz_start = state.vtx2xyz.clone();
        let vtx2trg: Vec<_> = std::iter::zip(&vtx2xyz_start, &state.vtx2velo)
            .map(|(p, v)| p.add(&v.scale(dt)))
            .collect();
        let mut num_iter = 0;
        let mut residual = f64::MAX;
        for _i_lag in 0..MAX_LAG {
            let lagged = Lagged {
                dt,
                vtx2xyz_start: &vtx2xyz_start,
                vtx2trg: &vtx2trg,
                frictions: self.frictions(container, contact, &state.vtx2xyz),
            };
            let eval =
                |vtx2xyz: &[[f64; 3]]| self.wdwddw(container, contact, vtx2xyz, Some(&lagged));
            let (mut w, mut vtx2dw, mut mat) = eval(&state.vtx2xyz).unwrap();
            residual = norm(&vtx2dw);
            if residual < tol_residual {
                break;
            }
            let mut is_converged = false;
            // The convergence is linear and can be slow for soft bunnies, because the stiffness is
            // overestimated by projecting the hessian of each element to be positive semi-definite
            for _i_newton in 0..1000 {
                num_iter += 1;
                let vtx2dir = solve(&mat, &vtx2dw);
                let slope = vtx2xn::dot(&vtx2dir, &vtx2dw);
                assert!(slope < 0.);
                let advance = |scale: f64| {
                    let mut vtx2xyz = state.vtx2xyz.clone();
                    vtx2xn::add_scaled_vector(&mut vtx2xyz, scale, &vtx2dir);
                    vtx2xyz
                };
                let mut scale = self.max_step(&state.vtx2xyz, &advance(1.));
                let (vtx2xyz_new, new) = loop {
                    let vtx2xyz_new = advance(scale);
                    // The inside of the container is convex, so it is enough to check the end
                    if let Some(new) = eval(&vtx2xyz_new) {
                        // the last term is for the rounding error near the convergence
                        if new.0 <= w + 1.0e-4 * scale * slope + 1.0e-12 * w.abs() {
                            break (vtx2xyz_new, new);
                        }
                    }
                    scale *= 0.5;
                    assert!(scale > 1.0e-10, "the line search failed");
                };
                state.vtx2xyz = vtx2xyz_new;
                (w, vtx2dw, mat) = new;
                if norm(&vtx2dw) < 0.1 * tol_residual {
                    is_converged = true;
                    break;
                }
            }
            assert!(is_converged, "the Newton's method did not converge");
        }
        state.vtx2velo = std::iter::zip(&state.vtx2xyz, &vtx2xyz_start)
            .map(|(p1, p0)| p1.sub(p0).scale(1. / dt))
            .collect();
        (num_iter, residual)
    }

    /// kinetic + elastic + gravitational + contact energies
    fn total_energy(&self, container: &Container, contact: &Contact, state: &State) -> f64 {
        let (potential, _, _) = self
            .wdwddw(container, contact, &state.vtx2xyz, None)
            .unwrap();
        let kinetic: f64 = std::iter::zip(&state.vtx2velo, &self.vtx2mass)
            .map(|(v, m)| 0.5 * m * v.squared_norm())
            .sum();
        potential + kinetic
    }

    /// smallest ratio of the volume of a tetrahedron to the undeformed one
    fn min_volume_ratio(&self, vtx2xyz: &[[f64; 3]]) -> f64 {
        let volume = |node2vtx: &[usize; 4], vtx2xyz: &[[f64; 3]]| {
            let [p0, p1, p2, p3] = node2vtx.map(|i_vtx| vtx2xyz[i_vtx]);
            del_geo_core::tet::volume(&p0, &p1, &p2, &p3)
        };
        self.tet2vtx
            .iter()
            .map(|node2vtx| volume(node2vtx, vtx2xyz) / volume(node2vtx, &self.vtx2xyz_ini))
            .fold(f64::MAX, f64::min)
    }

    /// check that no tetrahedron is inverted, and that the bunnies neither intersect nor leave the
    /// container
    fn assert_valid(&self, container: &Container, vtx2xyz: &[[f64; 3]]) {
        for (i_tet, node2vtx) in self.tet2vtx.iter().enumerate() {
            let [p0, p1, p2, p3] = node2vtx.map(|i_vtx| vtx2xyz[i_vtx]);
            let volume = del_geo_core::tet::volume(&p0, &p1, &p2, &p3);
            assert!(volume > 0., "tetrahedron {i_tet} is inverted");
        }
        for p in vtx2xyz {
            assert!(p.sub(&container.center).norm() < container.rad);
        }
        let tri2aabb: Vec<_> = self
            .tri2vtx
            .iter()
            .map(|node2vtx| vtx2aabb_swept(*node2vtx, vtx2xyz, vtx2xyz))
            .collect();
        for (i_bunny, bunny_i) in self.bunnies.iter().enumerate() {
            let aabb_i = vtx2aabb_swept(bunny_i.range2vtx.clone(), vtx2xyz, vtx2xyz);
            for bunny_j in &self.bunnies[i_bunny + 1..] {
                for j_tri in bunny_j.range2tri.clone() {
                    if !aabb3::is_intersect(&aabb_i, &tri2aabb[j_tri]) {
                        continue;
                    }
                    for i_tri in bunny_i.range2tri.clone() {
                        if !aabb3::is_intersect(&tri2aabb[i_tri], &tri2aabb[j_tri]) {
                            continue;
                        }
                        let [p0, p1, p2] = self.tri2vtx[i_tri].map(|i_vtx| &vtx2xyz[i_vtx]);
                        let [q0, q1, q2] = self.tri2vtx[j_tri].map(|i_vtx| &vtx2xyz[i_vtx]);
                        assert!(
                            del_geo_core::tri3::intersection_against_tri3(p0, p1, p2, q0, q1, q2)
                                .is_none(),
                            "the triangles {i_tri} and {j_tri} intersect"
                        );
                    }
                }
            }
        }
    }
}

impl Container {
    fn wdwddw_barrier(&self, contact: &Contact, p: &[f64; 3]) -> Option<(f64, [f64; 3], [f64; 9])> {
        sphere::wdwddw_barrier_inside(self.rad, &self.center, p, contact.dhat, contact.stiff)
    }

    /// contact force acting on a vertex
    fn force(&self, contact: &Contact, p: &[f64; 3]) -> [f64; 3] {
        let (_, dw, _) = self.wdwddw_barrier(contact, p).unwrap();
        dw.scale(-1.)
    }
}

impl Friction {
    /// whether this is the contact with the container
    fn is_container(&self) -> bool {
        self.node2vtx[0] == self.node2vtx[1]
    }

    /// friction potential for the motion from `vtx2xyz0` to `vtx2xyz1`, and its derivatives w.r.t.
    /// the relative displacement at the contact point
    fn wdwddw(
        &self,
        contact: &Contact,
        vtx2xyz0: &[[f64; 3]],
        vtx2xyz1: &[[f64; 3]],
        dt: f64,
    ) -> (f64, [f64; 3], [f64; 9]) {
        let node2disp = self
            .node2vtx
            .map(|i_vtx| vtx2xyz1[i_vtx].sub(&vtx2xyz0[i_vtx]));
        point3_contact::wdwddw_friction(
            &point3_contact::relative_vector(&node2disp, &self.node2coeff),
            &self.normal,
            self.force,
            contact.friction,
            contact.eps_velocity * dt,
        )
    }
}

/// solve `ddw * x = -dw`
fn solve(ddw: &MatrixOwned<[f64; 9], usize>, vtx2dw: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut ilu = sparse_ilu::Preconditioner::<[f64; 9]>::new();
    ilu.initialize_ilu0(ddw);
    sparse_ilu::copy_value(&mut ilu, ddw);
    sparse_ilu::decompose::<f64, 3, 9>(&mut ilu).unwrap();
    // The right-hand side is normalized because the CG solver returns zero for a tiny one
    let norm = vtx2xn::dot(vtx2dw, vtx2dw).sqrt();
    let mut rhs: Vec<_> = vtx2dw.iter().map(|r| r.scale(-1. / norm)).collect();
    let mut vtx2dir = vec![];
    let conv_ratio_tol = 1.0e-3;
    let hist = del_msh_cpu::linear_solver::cg::preconditioned_conjugate_gradient(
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

/// Drop bunnies with various orientations in a spherical container until they almost come to rest.
///
/// The initial surface is saved as an OBJ file, its motion as a PC2 file, and the container as an
/// OBJ file.
///
/// * `young` - Young's modulus
/// * `name` - name of the output files
fn stack(material: Material, young: f64, name: &str) -> anyhow::Result<()> {
    let (tet2vtx, vtx2xyz) = bunny_tet_mesh(6)?;
    println!("a bunny: {} vtx, {} tet", vtx2xyz.len(), tet2vtx.len());
    let size = 0.48; // longest side of a bunny
    let vtx2xyz: Vec<_> = vtx2xyz.iter().map(|p| p.scale(size)).collect();
    // the bunnies are at the center and the vertices of a regular icosahedron
    let centers = {
        let rad = 0.64;
        let mut centers = vec![[0.; 3], [0., 0., -rad], [0., 0., rad]];
        for i in 0..10 {
            let t = std::f64::consts::PI * i as f64 / 5.;
            let sign = if i % 2 == 0 { -1. } else { 1. };
            centers.push([2. * t.cos(), 2. * t.sin(), sign].scale(rad / 5f64.sqrt()));
        }
        centers
    };
    let transforms: Vec<_> = centers
        .into_iter()
        .enumerate()
        .map(|(i, center)| {
            let [rx, ry, rz] = [0.9, 1.7, 2.3].map(|v| v * i as f64);
            let rot = del_geo_core::mat3_col_major::from_bryant_angles(rx, ry, rz);
            (rot, center)
        })
        .collect();
    let bunnies = Bunnies::new(&tet2vtx, &vtx2xyz, &transforms, material, young, 0.3, 1000.);
    let container = Container {
        center: [0.; 3],
        rad: 1.,
    };
    let contact = Contact {
        dhat: 0.01,
        stiff: 1.0e6,
        friction: 0.3,
        eps_velocity: 1.0e-2,
    };
    let (dt, num_step) = (0.01, 300);

    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out)?;
    del_msh_cpu::io_wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join(format!("{name}.obj")),
        &bunnies.surface_tri2vtx(),
        &bunnies.surface_vtx2xyz(&bunnies.vtx2xyz_ini),
    )?;
    let sphere_mesh =
        del_msh_cpu::trimesh3_primitive::sphere_yup::<usize, f64>(container.rad, 32, 32);
    del_msh_cpu::io_wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join(format!("{name}__container.obj")),
        &sphere_mesh.tri2vtx,
        &sphere_mesh.vtx2xyz,
    )?;
    let mut cache = del_msh_cpu::io_pc2::Writer::new(
        path_dir_out.join(format!("{name}.pc2")),
        bunnies.vtxsurf2vtx.len(),
        1.0,
        1.0,
    )?;
    let weight = bunnies.weight();
    let tol_residual = 1.0e-4 * weight;
    let mut state = State {
        vtx2xyz: bunnies.vtx2xyz_ini.clone(),
        vtx2velo: vec![[0.; 3]; bunnies.vtx2xyz_ini.len()],
    };
    bunnies.assert_valid(&container, &state.vtx2xyz);
    cache.write_frame(bunnies.surface_vtx2xyz(&state.vtx2xyz).as_flattened())?;
    let mut energy = bunnies.total_energy(&container, &contact, &state);
    let mut max_iter = 0;
    let mut min_volume_ratio = f64::MAX;
    let mut steps_inconsistent = vec![];
    for i_step in 0..num_step {
        let (num_iter, residual) = bunnies.step(&container, &contact, &mut state, dt, tol_residual);
        if residual >= tol_residual {
            steps_inconsistent.push(i_step);
        }
        max_iter = max_iter.max(num_iter);
        cache.write_frame(bunnies.surface_vtx2xyz(&state.vtx2xyz).as_flattened())?;
        bunnies.assert_valid(&container, &state.vtx2xyz);
        min_volume_ratio = min_volume_ratio.min(bunnies.min_volume_ratio(&state.vtx2xyz));
        // the energy does not increase
        let energy_new = bunnies.total_energy(&container, &contact, &state);
        assert!(energy_new < energy + 1.0e-3 * weight * container.rad);
        energy = energy_new;
    }
    cache.finish()?;
    println!("maximum Newton iterations in a step: {max_iter}");
    println!("minimum volume ratio of a tetrahedron: {min_volume_ratio}");
    // The iteration for the lagged friction is not guaranteed to converge. It can fail in a few steps
    println!("steps with inconsistent friction: {steps_inconsistent:?}");
    assert!(steps_inconsistent.len() <= num_step / 20);

    // The bunnies almost come to rest, while one of them can keep rocking slowly on its round back.
    // Without the friction, they are still sliding at this time
    let mass = weight / GRAVITY;
    let speed_rms = (std::iter::zip(&state.vtx2velo, &bunnies.vtx2mass)
        .map(|(v, m)| m * v.squared_norm())
        .sum::<f64>()
        / mass)
        .sqrt();
    println!("root mean square of the speed: {speed_rms}");
    assert!(speed_rms < 0.05);

    // force and torque (around the center) from the container
    let (mut force, mut force_friction, mut torque) = ([0.; 3], 0., [0.; 3]);
    let vtx2xyz_prev: Vec<_> = std::iter::zip(&state.vtx2xyz, &state.vtx2velo)
        .map(|(p, v)| p.sub(&v.scale(dt)))
        .collect();
    let frictions = bunnies.frictions(&container, &contact, &state.vtx2xyz);
    for f in frictions.iter().filter(|f| f.is_container()) {
        let (_, dw, _) = f.wdwddw(&contact, &vtx2xyz_prev, &state.vtx2xyz, dt);
        let force_vtx = f.normal.scale(f.force).sub(&dw);
        force.add_in_place(&force_vtx);
        force_friction += dw.norm();
        let arm = state.vtx2xyz[f.node2vtx[0]].sub(&container.center);
        torque.add_in_place(&arm.cross(&force_vtx));
    }
    let com = bunnies
        .center_of_mass(&state.vtx2xyz)
        .sub(&container.center);
    println!("weight: {weight}, force: {force:?}, friction: {force_friction}");
    println!("center of mass: {com:?}, torque: {torque:?}");
    // the container supports the weight, and a part of the support is the friction
    let force_gravity = [0., 0., -weight];
    assert!(force.add(&force_gravity).norm() < 1.0e-2 * weight);
    assert!(force_friction > 1.0e-2 * weight);
    // the torque of the friction balances with that of the gravity
    let torque_gravity = com.cross(&force_gravity);
    assert!(torque.add(&torque_gravity).norm() < 1.0e-2 * weight * container.rad);
    // the bunnies are stacked, i.e., some of them are lifted by the others
    let bunny2support: Vec<f64> = bunnies
        .bunnies
        .iter()
        .map(|bunny| {
            state.vtx2xyz[bunny.range2vtx.clone()]
                .iter()
                .map(|p| container.force(&contact, p)[2])
                .sum::<f64>()
                * bunnies.bunnies.len() as f64
                / weight
        })
        .collect();
    println!("ratio of the weight directly supported by the container: {bunny2support:.2?}");
    assert!(bunny2support.iter().filter(|&&ratio| ratio < 0.5).count() >= 2);
    Ok(())
}

/// Stiff bunnies of the St.Venant-Kirchhoff material
///
/// Run with `cargo test --release -p del-msh-cpu --test softbunnystack3`
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "it takes several minutes without optimization"
)]
fn test_stack() -> anyhow::Result<()> {
    stack(Material::StVenantKirchhoff, 1.5e6, "softbunnystack3__stack")
}

/// Soft bunnies of the compressible Neo-Hookean material.
/// The volumetric locking is not a problem because Poisson's ratio is not close to 0.5.
///
/// Run with `cargo test --release -p del-msh-cpu --test softbunnystack3`
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "it takes several minutes without optimization"
)]
fn test_stack_neohookean() -> anyhow::Result<()> {
    stack(
        Material::NeoHookean,
        1.0e5,
        "softbunnystack3__stack_neohookean",
    )
}
