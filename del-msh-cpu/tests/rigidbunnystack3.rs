//! Rigid Stanford bunnies (triangle meshes) are dropped in a spherical container and stack with
//! friction. This is the rigid version of `softbunnystack3.rs`.
//!
//! The mass and the inertia tensor are computed from the surface mesh, so a tetrahedral mesh is not
//! necessary. The motion of a bunny is either of
//! - rigid body ([`RigidBodyState`], 6 degrees of freedom): the position of the center of mass and
//!   the rotation vector `θ` of the time step, i.e., `R = R_start exp([θ]×)`. The inertia is the
//!   quadratic potential around the free motion predicted by [`del_msh_cpu::rigid3`]
//! - Affine Body Dynamics [Lan et al. 2022] ([`AffineBodyState`], 12 degrees of freedom): the
//!   position of the center of mass and a 3x3 matrix `A`, which is kept almost a rotation by a stiff
//!   potential. The vertices are linear w.r.t. the degrees of freedom
//!
//! The contact is handled by the Incremental Potential Contact
//! [Li et al. 2020, Ferguson et al. 2021]
//! - bunny vs container: the barrier for the vertices ([`del_geo_core::sphere::wdwddw_barrier_inside`])
//! - bunny vs bunny: the barrier for the vertex-triangle and the edge-edge pairs
//!   ([`del_geo_core::point3_contact::wdwddw_barrier`])
//! - friction: the lagged friction potential ([`del_geo_core::point3_contact::wdwddw_friction`])

use del_geo_core::mat3_col_major::{self, Mat3ColMajor};
use del_geo_core::vec3::Vec3;
use del_geo_core::{point3_contact, sphere};
use del_msh_cpu::bvhnode2aabb3::search_pairs;
use del_msh_cpu::linear_solver::dense::DenseMatrix;
use del_msh_cpu::rigid3::{RigidBodyInertia, RigidBodyState};
use del_msh_cpu::trimesh3::mass_property;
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

/// The shape shared by all the bunnies. The origin is the center of mass
struct Shape {
    vtx2xyz: Vec<[f64; 3]>,
    tri2vtx: Vec<[usize; 3]>,
    edge2vtx: Vec<[usize; 2]>,
    /// trivial connectivity to handle vertices in the same way as the other elements
    vtx2vtx: Vec<[usize; 1]>,
    node2vtx_btree: Vec<[usize; 3]>,
    node2edge_btree: Vec<[usize; 3]>,
    node2tri_btree: Vec<[usize; 3]>,
    volume: f64,
    inertia: RigidBodyInertia<f64>,
}

/// Motion of a body with `N` degrees of freedom, which moves the vertices by an affine map
trait Body<const N: usize>: Clone + Sync {
    /// values fixed during a time step
    type Target: Sync;

    fn from_rigid(state: &RigidBodyState<f64>) -> Self;

    /// motion without any force in a time step
    fn target(&self, shape: &Shape, dt: f64) -> Self::Target;

    /// degrees of freedom at the start of the time step
    fn dof(&self) -> [f64; N];

    /// matrix (column-major) and translation that map the shape to the world
    fn affine(&self, dof: &[f64; N]) -> ([f64; 9], [f64; 3]);

    /// derivative of the position of the point `p` of the shape w.r.t. the degrees of freedom
    fn jacobian(&self, dof: &[f64; N], p: &[f64; 3]) -> [[f64; 3]; N];

    /// Translation and `s` for the motion from `dof0` to `dof1` such that the relative speed of the
    /// point `p` from the center of mass is not larger than `s * |p|`
    fn speed(&self, dof0: &[f64; N], dof1: &[f64; N]) -> ([f64; 3], f64);

    /// potential of the inertia and the one that keeps the shape. The hessian is positive definite
    fn wdwddw(
        &self,
        shape: &Shape,
        dt: f64,
        target: &Self::Target,
        dof: &[f64; N],
    ) -> (f64, [f64; N], [[f64; N]; N]);

    /// state at the end of the time step
    fn advance(&self, dt: f64, target: &Self::Target, dof: &[f64; N]) -> Self;

    fn kinetic_energy(&self, shape: &Shape) -> f64;

    /// potential energy that keeps the shape
    fn shape_energy(&self, shape: &Shape) -> f64;
}

/// state of Affine Body Dynamics
#[derive(Clone)]
struct AffineBodyState {
    /// center of mass
    pos: [f64; 3],
    velo: [f64; 3],
    /// column-major
    mat: [f64; 9],
    /// time derivative of `mat`
    mat_velo: [f64; 9],
}

/// vertex of a bunny
#[derive(Clone, Copy)]
struct Node {
    i_body: usize,
    i_vtx: usize,
}

/// Pair of primitives of different bunnies. The first `SPLIT` nodes belong to the first bunny
#[derive(Clone, Copy)]
enum Pair {
    /// `SPLIT = 1`
    VtxTri([Node; 4]),
    /// `SPLIT = 2`
    EdgeEdge([Node; 4]),
}

/// friction where the contact force, the normal and the contact point are fixed (i.e., lagged)
struct Friction {
    /// four nodes of the pair. Only the first one is used for the contact with the container
    nodes: [Node; 4],
    /// coefficients to compute the relative displacement at the contact point
    node2coeff: [f64; 4],
    normal: [f64; 3],
    force: f64,
    is_container: bool,
}

/// values fixed during a time step
struct Step<'a, B: Body<N>, const N: usize> {
    shape: &'a Shape,
    container: &'a Container,
    contact: &'a Contact,
    dt: f64,
    start: &'a [B],
    body2vtx2xyz_start: Vec<Vec<[f64; 3]>>,
    targets: Vec<B::Target>,
}

/// contribution of an element to the gradient and the hessian for (up to) two bunnies
struct Local<const N: usize> {
    bodies: [usize; 2],
    w: f64,
    dw: [[f64; N]; 2],
    ddw: [[[[f64; N]; N]; 2]; 2],
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    std::iter::zip(a, b).map(|(a, b)| a * b).sum()
}

/// Matrix `J` where `exp([θ + dθ]×) = exp([θ]×) exp([J dθ]×)`. Its largest singular value is one
fn right_jacobian(theta: &[f64; 3]) -> [f64; 9] {
    let sq = theta.squared_norm();
    let (a, b) = if sq < 1.0e-4 {
        (0.5 - sq / 24., 1. / 6. - sq / 120.)
    } else {
        let t = sq.sqrt();
        ((1. - t.cos()) / sq, (t - t.sin()) / (sq * t))
    };
    let skew = mat3_col_major::from_vec3_to_skew_mat(theta);
    <[f64; 9]>::from_identity()
        .sub(&skew.scale(a))
        .add(&skew.mult_mat_col_major(&skew).scale(b))
}

impl Body<6> for RigidBodyState<f64> {
    /// position, rotation vector and angular velocity at the end
    type Target = ([f64; 3], [f64; 3], [f64; 3]);

    fn from_rigid(state: &RigidBodyState<f64>) -> Self {
        state.clone()
    }

    fn target(&self, shape: &Shape, dt: f64) -> Self::Target {
        let free = self.step_runge_kutta4(dt, &shape.inertia, |_| ([0.; 3], [0.; 3]));
        let theta = mat3_col_major::to_vec3_axisangle_from_rot_mat(
            &self.rot.transpose().mult_mat_col_major(&free.rot),
        );
        (free.pos, theta, free.omega)
    }

    fn dof(&self) -> [f64; 6] {
        let [x, y, z] = self.pos;
        [x, y, z, 0., 0., 0.]
    }

    fn affine(&self, &[x, y, z, rx, ry, rz]: &[f64; 6]) -> ([f64; 9], [f64; 3]) {
        let rot = mat3_col_major::from_axisangle_vec(&[rx, ry, rz]);
        (self.rot.mult_mat_col_major(&rot), [x, y, z])
    }

    fn jacobian(&self, dof: &[f64; 6], p: &[f64; 3]) -> [[f64; 3]; 6] {
        let (rot, _) = self.affine(dof);
        let jac = right_jacobian(&[dof[3], dof[4], dof[5]]);
        std::array::from_fn(|i| {
            if i < 3 {
                std::array::from_fn(|j| if i == j { 1. } else { 0. })
            } else {
                let axis = mat3_col_major::to_vec3_column(&jac, i - 3);
                rot.mult_vec(&axis.cross(p))
            }
        })
    }

    fn speed(&self, dof0: &[f64; 6], dof1: &[f64; 6]) -> ([f64; 3], f64) {
        let [x, y, z, rx, ry, rz] = std::array::from_fn(|i| dof1[i] - dof0[i]);
        ([x, y, z], [rx, ry, rz].norm())
    }

    fn wdwddw(
        &self,
        shape: &Shape,
        dt: f64,
        (pos, theta, _): &Self::Target,
        &[x, y, z, rx, ry, rz]: &[f64; 6],
    ) -> (f64, [f64; 6], [[f64; 6]; 6]) {
        let inv_dt2 = 1. / (dt * dt);
        let mass = shape.inertia.mass * inv_dt2;
        let irot = shape.inertia.irot.scale(inv_dt2);
        let d_pos = [x, y, z].sub(pos);
        let d_theta = [rx, ry, rz].sub(theta);
        let (dw_pos, dw_theta) = (d_pos.scale(mass), irot.mult_vec(&d_theta));
        let w = 0.5 * (d_pos.dot(&dw_pos) + d_theta.dot(&dw_theta));
        let dw = std::array::from_fn(|i| if i < 3 { dw_pos[i] } else { dw_theta[i - 3] });
        let mut ddw = [[0.; 6]; 6];
        for i in 0..3 {
            ddw[i][i] = mass;
            for j in 0..3 {
                ddw[3 + i][3 + j] = irot[i + 3 * j];
            }
        }
        (w, dw, ddw)
    }

    fn advance(&self, dt: f64, (_, theta, omega): &Self::Target, dof: &[f64; 6]) -> Self {
        let (rot, pos) = self.affine(dof);
        let d_theta = [dof[3], dof[4], dof[5]].sub(theta);
        Self {
            pos,
            rot,
            velo: pos.sub(&self.pos).scale(1. / dt),
            // the contact changes the angular velocity of the free motion
            omega: omega.add(&d_theta.scale(1. / dt)),
        }
    }

    fn kinetic_energy(&self, shape: &Shape) -> f64 {
        RigidBodyState::kinetic_energy(self, &shape.inertia)
    }

    fn shape_energy(&self, _: &Shape) -> f64 {
        0.
    }
}

impl AffineBodyState {
    /// Stiffness of the potential `stiffness * volume * |A^T A - I|^2`, the same unit as Young's
    /// modulus
    const STIFFNESS: f64 = 1.0e8;

    /// potential that keeps `mat` almost a rotation. The hessian is positive semi-definite
    fn wdwddw_orthogonality(mat: &[f64; 9], stiff: f64) -> (f64, [f64; 9], [[f64; 9]; 9]) {
        use del_geo_core::mat3_sym;
        let strain = mat
            .transpose()
            .mult_mat_col_major(mat)
            .sub(&<[f64; 9]>::from_identity());
        let w = stiff * strain.squared_norm();
        let dw = mat.mult_mat_col_major(&strain).scale(4. * stiff);
        // The negative eigenvalues of the strain (i.e., compression) are clamped to zero
        let mut strain_pos = [0.; 9];
        let sym = mat3_sym::from_mat3_by_symmetrization(&strain);
        // `None` if the strain is negligible
        if let Some((u, l)) = mat3_sym::eigen_decomposition_jacobi(&sym, 100) {
            for (i, l) in l.iter().enumerate() {
                let v = [u[i], u[i + 3], u[i + 6]]; // `u` is row-major
                mat3_col_major::add_in_place_scaled_outer_product(
                    &mut strain_pos,
                    l.max(0.),
                    &v,
                    &v,
                );
            }
        }
        // derivatives of the strain w.r.t. the entries of the matrix
        let dstrain: [[f64; 9]; 9] = std::array::from_fn(|i| {
            let (i_row, i_col) = (i % 3, i / 3);
            std::array::from_fn(|kl| {
                let (k, l) = (kl % 3, kl / 3);
                let a = if k == i_col { mat[i_row + 3 * l] } else { 0. };
                let b = if l == i_col { mat[i_row + 3 * k] } else { 0. };
                a + b
            })
        });
        let ddw = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let geometric = if i % 3 == j % 3 {
                    strain_pos[i / 3 + 3 * (j / 3)]
                } else {
                    0.
                };
                stiff * (4. * geometric + 2. * dot(&dstrain[i], &dstrain[j]))
            })
        });
        (w, dw, ddw)
    }
}

/// The degrees of freedom are `pos` followed by `mat`
impl Body<12> for AffineBodyState {
    type Target = [f64; 12];

    fn from_rigid(state: &RigidBodyState<f64>) -> Self {
        // `dR/dt = R [ω]×`
        let skew = mat3_col_major::from_vec3_to_skew_mat(&state.omega);
        Self {
            pos: state.pos,
            velo: state.velo,
            mat: state.rot,
            mat_velo: state.rot.mult_mat_col_major(&skew),
        }
    }

    fn target(&self, _: &Shape, dt: f64) -> Self::Target {
        std::array::from_fn(|i| {
            if i < 3 {
                self.pos[i] + dt * self.velo[i]
            } else {
                self.mat[i - 3] + dt * self.mat_velo[i - 3]
            }
        })
    }

    fn dof(&self) -> [f64; 12] {
        std::array::from_fn(|i| if i < 3 { self.pos[i] } else { self.mat[i - 3] })
    }

    fn affine(&self, dof: &[f64; 12]) -> ([f64; 9], [f64; 3]) {
        (
            std::array::from_fn(|i| dof[i + 3]),
            std::array::from_fn(|i| dof[i]),
        )
    }

    fn jacobian(&self, _: &[f64; 12], p: &[f64; 3]) -> [[f64; 3]; 12] {
        std::array::from_fn(|i| {
            let v = if i < 3 { 1. } else { p[i / 3 - 1] };
            std::array::from_fn(|j| if i % 3 == j { v } else { 0. })
        })
    }

    fn speed(&self, dof0: &[f64; 12], dof1: &[f64; 12]) -> ([f64; 3], f64) {
        let (mat, trans) = self.affine(&std::array::from_fn(|i| dof1[i] - dof0[i]));
        // the Frobenius norm is not smaller than the spectral norm
        (trans, mat.norm())
    }

    fn wdwddw(
        &self,
        shape: &Shape,
        dt: f64,
        target: &Self::Target,
        dof: &[f64; 12],
    ) -> (f64, [f64; 12], [[f64; 12]; 12]) {
        let inv_dt2 = 1. / (dt * dt);
        let mass = shape.inertia.mass * inv_dt2;
        let second = shape.second_moment().scale(inv_dt2);
        let (d_mat, d_pos) = self.affine(&std::array::from_fn(|i| dof[i] - target[i]));
        let dw_pos = d_pos.scale(mass);
        let dw_mat = d_mat.mult_mat_col_major(&second);
        let (mat, _) = self.affine(dof);
        let (w_o, dw_o, ddw_o) = Self::wdwddw_orthogonality(&mat, Self::STIFFNESS * shape.volume);
        let w = w_o + 0.5 * (d_pos.dot(&dw_pos) + dot(&d_mat, &dw_mat));
        let dw = std::array::from_fn(|i| {
            if i < 3 {
                dw_pos[i]
            } else {
                dw_mat[i - 3] + dw_o[i - 3]
            }
        });
        let mut ddw = [[0.; 12]; 12];
        (0..3).for_each(|i| ddw[i][i] = mass);
        for i in 0..9 {
            for j in 0..9 {
                ddw[3 + i][3 + j] = ddw_o[i][j];
                if i % 3 == j % 3 {
                    ddw[3 + i][3 + j] += second[i / 3 + 3 * (j / 3)];
                }
            }
        }
        (w, dw, ddw)
    }

    fn advance(&self, dt: f64, _: &Self::Target, dof: &[f64; 12]) -> Self {
        let (mat, pos) = self.affine(dof);
        Self {
            pos,
            velo: pos.sub(&self.pos).scale(1. / dt),
            mat,
            mat_velo: mat.sub(&self.mat).scale(1. / dt),
        }
    }

    fn kinetic_energy(&self, shape: &Shape) -> f64 {
        let momentum = self.mat_velo.mult_mat_col_major(&shape.second_moment());
        0.5 * (shape.inertia.mass * self.velo.squared_norm() + dot(&self.mat_velo, &momentum))
    }

    fn shape_energy(&self, shape: &Shape) -> f64 {
        Self::wdwddw_orthogonality(&self.mat, Self::STIFFNESS * shape.volume).0
    }
}

impl Shape {
    /// Stanford bunny
    /// * `size` - longest side of the bounding box
    ///
    /// # Return
    /// shape and the center of mass from the center of the bounding box
    fn bunny(size: f64, density: f64) -> anyhow::Result<(Self, [f64; 3])> {
        use del_msh_cpu::{bvhnodes_morton, elem2center};
        let (tri2vtx, vtx2xyz) = del_msh_cpu::io_wavefront_obj::load_tri_mesh::<_, usize, f64>(
            "../asset/bunny_1k.obj",
            Some(size),
        )?;
        let (volume, cog, inertia) = mass_property(&tri2vtx, &vtx2xyz);
        assert!(volume > 0.);
        let inertia = RigidBodyInertia::new(density * volume, inertia.scale(density)).unwrap();
        let vtx2xyz: Vec<_> = vtx2xyz.iter().map(|p| p.sub(&cog)).collect();
        let edge2vtx = del_msh_cpu::edge2vtx::from_triangle_mesh(&tri2vtx, vtx2xyz.len());
        let vtx2xyz_f32: Vec<[f32; 3]> = vtx2xyz.iter().map(|p| p.map(|v| v as f32)).collect();
        let edge2center =
            elem2center::from_uniform_mesh_as_points::<usize, f32, 2, 3>(&edge2vtx, &vtx2xyz_f32);
        let shape = Self {
            vtx2vtx: (0..vtx2xyz.len()).map(|i_vtx| [i_vtx]).collect(),
            node2vtx_btree: bvhnodes_morton::from_vtx2xyz(&vtx2xyz_f32),
            node2edge_btree: bvhnodes_morton::from_vtx2xyz(&edge2center),
            node2tri_btree: bvhnodes_morton::from_triangle_mesh(&tri2vtx, &vtx2xyz_f32),
            vtx2xyz,
            tri2vtx,
            edge2vtx,
            volume,
            inertia,
        };
        Ok((shape, cog))
    }

    fn weight(&self) -> f64 {
        self.inertia.mass * GRAVITY
    }

    /// integral of `density * p * p^T`
    fn second_moment(&self) -> [f64; 9] {
        let irot = &self.inertia.irot;
        let half_trace = 0.5 * (irot[0] + irot[4] + irot[8]);
        <[f64; 9]>::from_diagonal(&[half_trace; 3]).sub(irot)
    }

    fn vtx2xyz(&self, (mat, trans): &([f64; 9], [f64; 3])) -> Vec<[f64; 3]> {
        let transform = |p: &[f64; 3]| mat.mult_vec(p).add(trans);
        self.vtx2xyz.iter().map(transform).collect()
    }

    fn body2vtx2xyz<B: Body<N>, const N: usize>(&self, states: &[B]) -> Vec<Vec<[f64; 3]>> {
        states
            .iter()
            .map(|s| self.vtx2xyz(&s.affine(&s.dof())))
            .collect()
    }

    /// Vertex-triangle and edge-edge pairs of different bunnies that are closer than `margin`
    /// * `margin` - function of the indices of two bunnies
    fn pairs(
        &self,
        body2vtx2xyz: &[Vec<[f64; 3]>],
        margin: impl Fn(usize, usize) -> f64 + Sync,
    ) -> Vec<Pair> {
        use del_msh_cpu::bvhnode2aabb3::from_uniform_mesh_with_bvh;
        let body2aabbs: Vec<_> = body2vtx2xyz
            .par_iter()
            .map(|vtx2xyz| {
                [
                    from_uniform_mesh_with_bvh(
                        0,
                        &self.node2vtx_btree,
                        &self.vtx2vtx,
                        vtx2xyz,
                        None,
                    ),
                    from_uniform_mesh_with_bvh(
                        0,
                        &self.node2edge_btree,
                        &self.edge2vtx,
                        vtx2xyz,
                        None,
                    ),
                    from_uniform_mesh_with_bvh(
                        0,
                        &self.node2tri_btree,
                        &self.tri2vtx,
                        vtx2xyz,
                        None,
                    ),
                ]
            })
            .collect();
        let num_body = body2vtx2xyz.len();
        let body_pairs: Vec<_> = itertools::iproduct!(0..num_body, 0..num_body)
            .filter(|(i, j)| i != j)
            .collect();
        body_pairs
            .par_iter()
            .flat_map_iter(|&(i, j)| {
                let margin = margin(i, j);
                let [node2aabb_vtx, node2aabb_edge, _] = &body2aabbs[i];
                let [_, node2aabb_edge_j, node2aabb_tri] = &body2aabbs[j];
                let node = |i_body: usize, i_vtx: usize| Node { i_body, i_vtx };
                let mut pairs: Vec<_> = search_pairs(
                    &self.node2vtx_btree,
                    node2aabb_vtx,
                    &self.node2tri_btree,
                    node2aabb_tri,
                    margin,
                )
                .into_iter()
                .map(|(i_vtx, j_tri)| {
                    let [j0, j1, j2] = self.tri2vtx[j_tri].map(|j_vtx| node(j, j_vtx));
                    Pair::VtxTri([node(i, i_vtx), j0, j1, j2])
                })
                .collect();
                if i < j {
                    let edges = search_pairs(
                        &self.node2edge_btree,
                        node2aabb_edge,
                        &self.node2edge_btree,
                        node2aabb_edge_j,
                        margin,
                    );
                    pairs.extend(edges.into_iter().map(|(i_edge, j_edge)| {
                        let [i0, i1] = self.edge2vtx[i_edge].map(|i_vtx| node(i, i_vtx));
                        let [j0, j1] = self.edge2vtx[j_edge].map(|j_vtx| node(j, j_vtx));
                        Pair::EdgeEdge([i0, i1, j0, j1])
                    }));
                }
                pairs
            })
            .collect()
    }

    /// check that the bunnies neither intersect nor leave the container
    fn assert_valid(&self, container: &Container, body2vtx2xyz: &[Vec<[f64; 3]>]) {
        for p in body2vtx2xyz.iter().flatten() {
            assert!(p.sub(&container.center).norm() < container.rad);
        }
        let body2aabbs: Vec<_> = body2vtx2xyz
            .iter()
            .map(|vtx2xyz| {
                del_msh_cpu::bvhnode2aabb3::from_uniform_mesh_with_bvh(
                    0,
                    &self.node2tri_btree,
                    &self.tri2vtx,
                    vtx2xyz,
                    None,
                )
            })
            .collect();
        for i in 0..body2vtx2xyz.len() {
            for j in i + 1..body2vtx2xyz.len() {
                let btree = &self.node2tri_btree;
                for (i_tri, j_tri) in
                    search_pairs(btree, &body2aabbs[i], btree, &body2aabbs[j], 1.0e-10)
                {
                    let [p0, p1, p2] = self.tri2vtx[i_tri].map(|i_vtx| &body2vtx2xyz[i][i_vtx]);
                    let [q0, q1, q2] = self.tri2vtx[j_tri].map(|j_vtx| &body2vtx2xyz[j][j_vtx]);
                    assert!(
                        del_geo_core::tri3::intersection_against_tri3(p0, p1, p2, q0, q1, q2)
                            .is_none(),
                        "the bunnies {i} and {j} intersect"
                    );
                }
            }
        }
    }
}

impl Pair {
    fn nodes(&self) -> &[Node; 4] {
        match self {
            Pair::VtxTri(nodes) | Pair::EdgeEdge(nodes) => nodes,
        }
    }

    /// coefficients of the nearest points
    fn node2coeff(&self, node2xyz: &[[f64; 3]; 4]) -> [f64; 4] {
        match self {
            Pair::VtxTri(_) => point3_contact::node2coeff_point_tri(node2xyz),
            Pair::EdgeEdge(_) => point3_contact::node2coeff_edge_edge(node2xyz),
        }
    }

    fn distance(&self, node2xyz: &[[f64; 3]; 4]) -> f64 {
        point3_contact::relative_vector(node2xyz, &self.node2coeff(node2xyz)).norm()
    }

    #[allow(clippy::type_complexity)]
    fn wdwddw_barrier(
        &self,
        contact: &Contact,
        node2xyz: &[[f64; 3]; 4],
    ) -> Option<(f64, [[f64; 3]; 4], [[[f64; 9]; 4]; 4])> {
        let node2coeff = self.node2coeff(node2xyz);
        let wdwddw = match self {
            Pair::VtxTri(_) => point3_contact::wdwddw_barrier::<f64, 1>,
            Pair::EdgeEdge(_) => point3_contact::wdwddw_barrier::<f64, 2>,
        };
        wdwddw(node2xyz, &node2coeff, contact.dhat, contact.stiff, true)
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

impl<'a, B: Body<N>, const N: usize> Step<'a, B, N> {
    fn new(
        shape: &'a Shape,
        container: &'a Container,
        contact: &'a Contact,
        dt: f64,
        start: &'a [B],
    ) -> Self {
        Self {
            shape,
            container,
            contact,
            dt,
            start,
            body2vtx2xyz_start: shape.body2vtx2xyz(start),
            targets: start.iter().map(|s| s.target(shape, dt)).collect(),
        }
    }

    fn body2vtx2xyz(&self, dofs: &[[f64; N]]) -> Vec<Vec<[f64; 3]>> {
        std::iter::zip(self.start, dofs)
            .map(|(s, dof)| self.shape.vtx2xyz(&s.affine(dof)))
            .collect()
    }

    /// largest ratio of the motion (up to one) where the bunnies do not collide with each other
    ///
    /// The vertices can move along curves, so the time is advanced conservatively using the upper bound
    /// of the relative speed. The distance of a pair does not get smaller than 1/10 of the initial one
    fn max_step(&self, dofs0: &[[f64; N]], dofs1: &[[f64; N]]) -> f64 {
        const RATIO: f64 = 0.1;
        let shape = self.shape;
        let motions: Vec<_> = itertools::izip!(self.start, dofs0, dofs1)
            .map(|(s, d0, d1)| s.speed(d0, d1))
            .collect();
        let speed = |i: usize, rad_i: f64, j: usize, rad_j: f64| {
            let ((trans_i, rot_i), (trans_j, rot_j)) = (&motions[i], &motions[j]);
            trans_i.sub(trans_j).norm() + rot_i * rad_i + rot_j * rad_j
        };
        let rad_max = shape.vtx2xyz.iter().map(|p| p.norm()).fold(0., f64::max);
        let body2vtx2xyz = self.body2vtx2xyz(dofs0);
        shape
            .pairs(&body2vtx2xyz, |i, j| speed(i, rad_max, j, rad_max))
            .par_iter()
            .map(|pair| {
                let nodes = pair.nodes();
                let (i, j) = (nodes[0].i_body, nodes[3].i_body);
                let rad = |i_body: usize| {
                    nodes
                        .iter()
                        .filter(|node| node.i_body == i_body)
                        .map(|node| shape.vtx2xyz[node.i_vtx].norm())
                        .fold(0., f64::max)
                };
                let speed = speed(i, rad(i), j, rad(j));
                let distance0 = pair.distance(&nodes.map(|n| body2vtx2xyz[n.i_body][n.i_vtx]));
                let mut distance = distance0;
                let mut time = 0.;
                loop {
                    time += (distance - RATIO * distance0) / speed;
                    if time.is_nan() || time >= 1. {
                        return 1.;
                    }
                    let [pose_i, pose_j] = [i, j].map(|i_body| {
                        let (d0, d1) = (&dofs0[i_body], &dofs1[i_body]);
                        let dof = std::array::from_fn(|k| d0[k] + time * (d1[k] - d0[k]));
                        self.start[i_body].affine(&dof)
                    });
                    distance = pair.distance(&nodes.map(|n| {
                        let (mat, trans) = if n.i_body == i { &pose_i } else { &pose_j };
                        mat.mult_vec(&shape.vtx2xyz[n.i_vtx]).add(trans)
                    }));
                    if distance < 2. * RATIO * distance0 {
                        return time;
                    }
                }
            })
            .reduce(|| 1., f64::min)
    }

    /// contact forces used for the friction
    fn frictions(&self, body2vtx2xyz: &[Vec<[f64; 3]>]) -> Vec<Friction> {
        let mut frictions = vec![];
        for (i_body, vtx2xyz) in body2vtx2xyz.iter().enumerate() {
            for (i_vtx, p) in vtx2xyz.iter().enumerate() {
                let force = self.container.force(self.contact, p);
                if force.norm() > 0. {
                    frictions.push(Friction {
                        nodes: [Node { i_body, i_vtx }; 4],
                        node2coeff: [1., 0., 0., 0.],
                        normal: force.normalize(),
                        force: force.norm(),
                        is_container: true,
                    });
                }
            }
        }
        for pair in self.shape.pairs(body2vtx2xyz, |_, _| self.contact.dhat) {
            let node2xyz = pair.nodes().map(|n| body2vtx2xyz[n.i_body][n.i_vtx]);
            let Some((_, dw, _)) = pair.wdwddw_barrier(self.contact, &node2xyz) else {
                continue;
            };
            let node2coeff = pair.node2coeff(&node2xyz);
            frictions.push(Friction {
                nodes: *pair.nodes(),
                node2coeff,
                normal: point3_contact::relative_vector(&node2xyz, &node2coeff).normalize(),
                // the forces on the nodes of the same side are parallel
                force: 0.5 * dw.iter().map(|g| g.norm()).sum::<f64>(),
                is_container: false,
            });
        }
        frictions
    }

    /// friction potential and its derivatives w.r.t. the relative displacement at the contact point
    fn wdwddw_friction(
        &self,
        f: &Friction,
        body2vtx2xyz: &[Vec<[f64; 3]>],
    ) -> (f64, [f64; 3], [f64; 9]) {
        let node2disp = f.nodes.map(|n| {
            body2vtx2xyz[n.i_body][n.i_vtx].sub(&self.body2vtx2xyz_start[n.i_body][n.i_vtx])
        });
        point3_contact::wdwddw_friction(
            &point3_contact::relative_vector(&node2disp, &f.node2coeff),
            &f.normal,
            f.force,
            self.contact.friction,
            self.contact.eps_velocity * self.dt,
        )
    }

    /// Energy, its gradient, and the positive definite approximation of its hessian for
    /// gravity + contact + friction + inertia + potential to keep the shape. The curvature of the
    /// motion of the vertices w.r.t. the degrees of freedom is ignored in the hessian.
    ///
    /// `None` if a vertex is outside the container
    fn wdwddw(
        &self,
        dofs: &[[f64; N]],
        frictions: &[Friction],
    ) -> Option<(f64, Vec<f64>, DenseMatrix)> {
        let shape = self.shape;
        let body2vtx2xyz = self.body2vtx2xyz(dofs);
        let xyz = |n: &Node| body2vtx2xyz[n.i_body][n.i_vtx];
        // chain rule for an element where the first and the last nodes belong to different bunnies
        let local =
            |nodes: &[Node], w: f64, dw: &[[f64; 3]], ddw: &dyn Fn(usize, usize) -> [f64; 9]| {
                let bodies = [nodes[0].i_body, nodes[nodes.len() - 1].i_body];
                let jacs: Vec<_> = nodes
                    .iter()
                    .map(|n| {
                        let p = &shape.vtx2xyz[n.i_vtx];
                        let jac = self.start[n.i_body].jacobian(&dofs[n.i_body], p);
                        (if n.i_body == bodies[0] { 0 } else { 1 }, jac)
                    })
                    .collect();
                let mut res = Local {
                    bodies,
                    w,
                    dw: [[0.; N]; 2],
                    ddw: [[[[0.; N]; N]; 2]; 2],
                };
                for (i, (side_i, jac_i)) in jacs.iter().enumerate() {
                    for (k, col) in jac_i.iter().enumerate() {
                        res.dw[*side_i][k] += col.dot(&dw[i]);
                    }
                    for (j, (side_j, jac_j)) in jacs.iter().enumerate() {
                        let ddw_ij = ddw(i, j);
                        for (l, col_j) in jac_j.iter().enumerate() {
                            let v = ddw_ij.mult_vec(col_j);
                            for (k, col_i) in jac_i.iter().enumerate() {
                                res.ddw[*side_i][*side_j][k][l] += col_i.dot(&v);
                            }
                        }
                    }
                }
                res
            };
        let mut locals = vec![];
        for (i_body, vtx2xyz) in body2vtx2xyz.iter().enumerate() {
            for (i_vtx, p) in vtx2xyz.iter().enumerate() {
                let (w, dw, ddw) = self.container.wdwddw_barrier(self.contact, p)?;
                if w > 0. {
                    locals.push(local(&[Node { i_body, i_vtx }], w, &[dw], &|_, _| ddw));
                }
            }
        }
        locals.par_extend(
            shape
                .pairs(&body2vtx2xyz, |_, _| self.contact.dhat)
                .par_iter()
                .filter_map(|pair| {
                    let nodes = pair.nodes();
                    let (w, dw, ddw) =
                        pair.wdwddw_barrier(self.contact, &nodes.each_ref().map(xyz))?;
                    Some(local(nodes, w, &dw, &|i, j| ddw[i][j]))
                }),
        );
        locals.par_extend(frictions.par_iter().map(|f| {
            let (w, dw, ddw) = self.wdwddw_friction(f, &body2vtx2xyz);
            let num_node = if f.is_container { 1 } else { 4 };
            let c = &f.node2coeff;
            let dw = c.map(|c| dw.scale(c));
            let ddw = |i: usize, j: usize| ddw.scale(c[i] * c[j]);
            local(&f.nodes[..num_node], w, &dw[..num_node], &ddw)
        }));
        //
        let n = dofs.len() * N;
        let (mut w, mut dw, mut ddw) = (0., vec![0.; n], vec![0.; n * n]);
        let mut add_block = |i_body: usize, j_body: usize, block: &[[f64; N]; N]| {
            for (i, row) in block.iter().enumerate() {
                let offset = (i_body * N + i) * n + j_body * N;
                std::iter::zip(&mut ddw[offset..offset + N], row).for_each(|(a, b)| *a += b);
            }
        };
        for l in &locals {
            // the second bunny is empty for the contact with the container
            let num_side = if l.bodies[0] == l.bodies[1] { 1 } else { 2 };
            w += l.w;
            for (i, &i_body) in l.bodies[..num_side].iter().enumerate() {
                for (k, v) in l.dw[i].iter().enumerate() {
                    dw[i_body * N + k] += v;
                }
                for (j, &j_body) in l.bodies[..num_side].iter().enumerate() {
                    add_block(i_body, j_body, &l.ddw[i][j]);
                }
            }
        }
        for (i_body, (start, target, dof)) in
            itertools::izip!(self.start, &self.targets, dofs).enumerate()
        {
            let (w_b, dw_b, ddw_b) = start.wdwddw(shape, self.dt, target, dof);
            // the first three degrees of freedom are the center of mass
            w += w_b + shape.weight() * dof[2];
            dw[i_body * N + 2] += shape.weight();
            for (k, v) in dw_b.iter().enumerate() {
                dw[i_body * N + k] += v;
            }
            add_block(i_body, i_body, &ddw_b);
        }
        Some((w, dw, DenseMatrix { n, ij2val: ddw }))
    }

    /// Backward Euler step by minimizing the incremental potential with the Newton's method.
    ///
    /// The minimization is repeated while updating the lagged friction until it is consistent with
    /// the contact force.
    ///
    /// # Return
    /// new state, number of the Newton iterations, and the norm of the residual with the consistent
    /// friction
    fn solve(&self, tol_residual: f64) -> (Vec<B>, usize, f64) {
        const MAX_LAG: usize = 30;
        let mut dofs: Vec<_> = self.start.iter().map(|s| s.dof()).collect();
        let mut num_iter = 0;
        let mut residual = f64::MAX;
        for _i_lag in 0..MAX_LAG {
            let frictions = self.frictions(&self.body2vtx2xyz(&dofs));
            let (mut w, mut dw, mut ddw) = self.wdwddw(&dofs, &frictions).unwrap();
            residual = dot(&dw, &dw).sqrt();
            if residual < tol_residual {
                break;
            }
            let mut is_converged = false;
            for _i_newton in 0..1000 {
                num_iter += 1;
                let dir: Vec<_> = ddw.solve(&dw).iter().map(|v| -v).collect();
                let slope = dot(&dir, &dw);
                assert!(slope < 0.);
                let advance = |scale: f64| -> Vec<[f64; N]> {
                    std::iter::zip(&dofs, dir.as_chunks::<N>().0)
                        .map(|(dof, dir)| std::array::from_fn(|k| dof[k] + scale * dir[k]))
                        .collect()
                };
                let mut scale = self.max_step(&dofs, &advance(1.));
                let (dofs_new, new) = loop {
                    let dofs_new = advance(scale);
                    // The inside of the container is convex, so it is enough to check the end
                    if let Some(new) = self.wdwddw(&dofs_new, &frictions) {
                        // the last term is for the rounding error near the convergence
                        if new.0 <= w + 1.0e-4 * scale * slope + 1.0e-12 * w.abs() {
                            break (dofs_new, new);
                        }
                    }
                    scale *= 0.5;
                    assert!(scale > 1.0e-10, "the line search failed");
                };
                dofs = dofs_new;
                (w, dw, ddw) = new;
                if dot(&dw, &dw).sqrt() < 0.1 * tol_residual {
                    is_converged = true;
                    break;
                }
            }
            assert!(is_converged, "the Newton's method did not converge");
        }
        let states = itertools::izip!(self.start, &self.targets, &dofs)
            .map(|(start, target, dof)| start.advance(self.dt, target, dof))
            .collect();
        (states, num_iter, residual)
    }
}

/// kinetic + gravitational + contact energies + energy to keep the shape
fn total_energy<B: Body<N>, const N: usize>(
    shape: &Shape,
    container: &Container,
    contact: &Contact,
    states: &[B],
) -> f64 {
    let body2vtx2xyz = shape.body2vtx2xyz(states);
    let body: f64 = states
        .iter()
        .map(|s| s.kinetic_energy(shape) + s.shape_energy(shape) + shape.weight() * s.dof()[2])
        .sum();
    let barrier_container: f64 = body2vtx2xyz
        .iter()
        .flatten()
        .map(|p| container.wdwddw_barrier(contact, p).unwrap().0)
        .sum();
    let barrier_pair: f64 = shape
        .pairs(&body2vtx2xyz, |_, _| contact.dhat)
        .iter()
        .filter_map(|pair| {
            let node2xyz = pair.nodes().map(|n| body2vtx2xyz[n.i_body][n.i_vtx]);
            pair.wdwddw_barrier(contact, &node2xyz)
        })
        .map(|(w, _, _)| w)
        .sum();
    body + barrier_container + barrier_pair
}

/// The mass property of a cuboid that is not at the origin
#[test]
fn test_mass_property() {
    let size = [1.0, 2.0, 3.0];
    let (tet2vtx, vtx2xyz) = del_msh_cpu::trimesh3_primitive::cuboid(size, [1, 1, 1]);
    let (face2idx, idx2node) = (&del_geo_core::tet::FACE2IDX, &del_geo_core::tet::IDX2NODE);
    let tet2tet = del_msh_cpu::elem2elem::from_uniform_mesh::<_, 4, 4>(
        &tet2vtx,
        face2idx,
        idx2node,
        vtx2xyz.len(),
    );
    let tri2vtx = del_msh_cpu::elem2elem::extract_boundary_mesh_for_uniform_mesh(
        &tet2vtx,
        tet2tet.as_flattened(),
        face2idx,
        idx2node,
    );
    let tri2vtx = tri2vtx.as_chunks::<3>().0;
    let (_, cog0, _) = mass_property(tri2vtx, &vtx2xyz);
    let trans = [0.3, -0.7, 1.1];
    let vtx2xyz: Vec<_> = vtx2xyz.iter().map(|p| p.add(&trans)).collect();
    let (volume, cog, inertia) = mass_property(tri2vtx, &vtx2xyz);
    assert!((volume - 6.).abs() < 1.0e-10);
    assert!(cog.sub(&cog0).sub(&trans).norm() < 1.0e-10);
    let [a, b, c] = size.map(|v| v * v);
    let answer = <[f64; 9]>::from_diagonal(&[b + c, c + a, a + b].scale(0.5));
    assert!(inertia.sub(&answer).norm() < 1.0e-10);
}

/// container, contact and the initial state of the bunnies
fn problem() -> anyhow::Result<(Shape, Container, Contact, Vec<RigidBodyState<f64>>)> {
    let size = 0.48; // longest side of a bunny
    let (shape, cog) = Shape::bunny(size, 1000.)?;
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
    let states = centers
        .into_iter()
        .enumerate()
        .map(|(i, center)| {
            let [rx, ry, rz] = [0.9, 1.7, 2.3].map(|v| v * i as f64);
            let rot = mat3_col_major::from_bryant_angles(rx, ry, rz);
            RigidBodyState {
                pos: center.add(&rot.mult_vec(&cog)),
                rot,
                velo: [0.; 3],
                omega: [0.; 3],
            }
        })
        .collect();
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
    Ok((shape, container, contact, states))
}

/// Compare the derivatives of the energy of an affine body with the finite difference.
/// The body is stretched, so the hessian is exact
#[test]
fn test_affine_body_derivative() -> anyhow::Result<()> {
    let (shape, _, _, states) = problem()?;
    let mut state = states[3].clone();
    state.velo = [0.3, -0.2, 0.1];
    state.omega = [1., 2., -3.];
    let body = AffineBodyState::from_rigid(&state);
    // the kinetic energy is the same as that of the rigid body
    let kinetic = Body::kinetic_energy(&state, &shape);
    assert!((body.kinetic_energy(&shape) - kinetic).abs() < 1.0e-10 * kinetic);
    let dt = 0.01;
    let target = body.target(&shape, dt);
    let mut dof = body.dof();
    let stretch = [1.2, 0.1, 0.05, 0.1, 1.3, -0.1, 0.05, -0.1, 1.4];
    let mat = body.mat.mult_mat_col_major(&stretch);
    dof[3..].copy_from_slice(&mat);
    let (_, dw0, ddw0) = body.wdwddw(&shape, dt, &target, &dof);
    let eps = 1.0e-5;
    let scale_dw = dot(&dw0, &dw0).sqrt();
    let scale_ddw = dot(ddw0.as_flattened(), ddw0.as_flattened()).sqrt();
    for i in 0..12 {
        let eval = |d: f64| {
            let mut dof = dof;
            dof[i] += d;
            body.wdwddw(&shape, dt, &target, &dof)
        };
        let ((w1, dw1, _), (w2, dw2, _)) = (eval(-eps), eval(eps));
        assert!(((w2 - w1) / (2. * eps) - dw0[i]).abs() < 1.0e-6 * scale_dw);
        for j in 0..12 {
            let diff = (dw2[j] - dw1[j]) / (2. * eps);
            assert!((diff - ddw0[i][j]).abs() < 1.0e-6 * scale_ddw);
        }
    }
    Ok(())
}

/// Drop bunnies with various orientations in a spherical container until they almost come to rest.
///
/// The initial surface is saved as an OBJ file, its motion as a PC2 file, and the container as an
/// OBJ file.
///
/// * `name` - name of the output files
///
/// # Return
/// the largest `|A^T A - I|` of the matrix `A` that maps the shape to the world
fn stack<B: Body<N>, const N: usize>(name: &str) -> anyhow::Result<f64> {
    let (shape, container, contact, states) = problem()?;
    let mut states: Vec<B> = states.iter().map(B::from_rigid).collect();
    let (dt, num_step) = (0.01, 300);
    let num_body = states.len();

    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out)?;
    let num_vtx = shape.vtx2xyz.len();
    let tri2vtx: Vec<[usize; 3]> = (0..num_body)
        .flat_map(|i_body| {
            let tri2vtx = shape.tri2vtx.iter();
            tri2vtx.map(move |t| t.map(|i_vtx| i_vtx + i_body * num_vtx))
        })
        .collect();
    del_msh_cpu::io_wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join(format!("{name}.obj")),
        &tri2vtx,
        &shape.body2vtx2xyz(&states).concat(),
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
        num_vtx * num_body,
        1.0,
        1.0,
    )?;
    let weight = shape.weight() * num_body as f64;
    let tol_residual = 1.0e-4 * weight;
    shape.assert_valid(&container, &shape.body2vtx2xyz(&states));
    cache.write_frame(shape.body2vtx2xyz(&states).concat().as_flattened())?;
    let mut energy = total_energy(&shape, &container, &contact, &states);
    let mut max_iter = 0;
    let mut max_distortion = 0f64;
    let mut steps_inconsistent = vec![];
    let mut states_prev = states.clone();
    for i_step in 0..num_step {
        let step = Step::new(&shape, &container, &contact, dt, &states);
        let (states_new, num_iter, residual) = step.solve(tol_residual);
        states_prev = std::mem::replace(&mut states, states_new);
        if residual >= tol_residual {
            steps_inconsistent.push(i_step);
        }
        max_iter = max_iter.max(num_iter);
        let body2vtx2xyz = shape.body2vtx2xyz(&states);
        cache.write_frame(body2vtx2xyz.concat().as_flattened())?;
        shape.assert_valid(&container, &body2vtx2xyz);
        for s in &states {
            let (mat, _) = s.affine(&s.dof());
            let mtm = mat.transpose().mult_mat_col_major(&mat);
            let distortion = mtm.sub(&<[f64; 9]>::from_identity()).norm();
            max_distortion = max_distortion.max(distortion);
        }
        // the energy does not increase
        let energy_new = total_energy(&shape, &container, &contact, &states);
        assert!(energy_new < energy + 1.0e-3 * weight * container.rad);
        energy = energy_new;
    }
    cache.finish()?;
    println!("{name}");
    println!("maximum distortion: {max_distortion:e}");
    println!("maximum Newton iterations in a step: {max_iter}");
    // The iteration for the lagged friction is not guaranteed to converge. It can fail in a few steps
    println!("steps with inconsistent friction: {steps_inconsistent:?}");
    assert!(steps_inconsistent.len() <= num_step / 20);

    // the bunnies almost come to rest
    let kinetic: f64 = states.iter().map(|s| s.kinetic_energy(&shape)).sum();
    let speed_rms = (2. * kinetic * GRAVITY / weight).sqrt();
    println!("root mean square of the speed: {speed_rms}");
    assert!(speed_rms < 0.05);

    // force and torque (around the center) from the container
    let (mut force, mut force_friction, mut torque) = ([0.; 3], 0., [0.; 3]);
    let mut body2support = vec![0.; num_body];
    let body2vtx2xyz = shape.body2vtx2xyz(&states);
    let step = Step::new(&shape, &container, &contact, dt, &states_prev);
    let frictions = step.frictions(&body2vtx2xyz);
    for f in frictions.iter().filter(|f| f.is_container) {
        let (_, dw, _) = step.wdwddw_friction(f, &body2vtx2xyz);
        let force_vtx = f.normal.scale(f.force).sub(&dw);
        force.add_in_place(&force_vtx);
        force_friction += dw.norm();
        let Node { i_body, i_vtx } = f.nodes[0];
        let arm = body2vtx2xyz[i_body][i_vtx].sub(&container.center);
        torque.add_in_place(&arm.cross(&force_vtx));
        body2support[i_body] += force_vtx[2] / shape.weight();
    }
    let com = states
        .iter()
        .fold([0.; 3], |sum, s| sum.add(&s.affine(&s.dof()).1))
        .scale(1. / num_body as f64)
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
    println!("ratio of the weight directly supported by the container: {body2support:.2?}");
    assert!(body2support.iter().filter(|&&ratio| ratio < 0.5).count() >= 2);
    Ok(max_distortion)
}

/// Rigid bodies with 6 degrees of freedom
///
/// Run with `cargo test --release -p del-msh-cpu --test rigidbunnystack3`
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "it takes several minutes without optimization"
)]
fn test_stack() -> anyhow::Result<()> {
    let distortion = stack::<RigidBodyState<f64>, 6>("rigidbunnystack3__stack")?;
    assert!(distortion < 1.0e-10);
    Ok(())
}

/// Affine Body Dynamics with 12 degrees of freedom. The bunnies are almost rigid
///
/// Run with `cargo test --release -p del-msh-cpu --test rigidbunnystack3`
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "it takes several minutes without optimization"
)]
fn test_stack_affine() -> anyhow::Result<()> {
    let distortion = stack::<AffineBodyState, 12>("rigidbunnystack3__stack_affine")?;
    assert!(distortion < 1.0e-3);
    Ok(())
}
