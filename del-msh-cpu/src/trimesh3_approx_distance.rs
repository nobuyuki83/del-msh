//! Move points away from a triangle mesh using an inverse-cubic distance integral.
//!
//! This module implements part of the shell construction method described by
//! Peng et al. in [Sections 4.1 and 4.2](https://cims.nyu.edu/gcl/papers/peng2004imt.pdf#page=3).
//! It takes fixed-length steps along the gradient direction of the averaged
//! distance function with `p = 3` (Equation 3).
//!
//! # Reference
//!
//! Jianbo Peng, Daniel Kristjansson, and Denis Zorin (2004).
//! *Interactive Modeling of Topologically Complex Geometric Detail*.
//! ACM Transactions on Graphics, 23(3), 635–643 (SIGGRAPH 2004).
//! [DOI 10.1145/1015706.1015773](https://dl.acm.org/doi/10.1145/1015706.1015773).

use crate::trimesh3::{vtx2normal, TriMesh3Ref};
use del_geo_core::vec3::Vec3;

const DEFAULT_THETA: f64 = 0.2;

fn triangle_gradient(node2vtx: &[usize; 3], vtx2xyz: &[[f64; 3]], q: &[f64; 3]) -> [f64; 3] {
    let [a, b, c] = node2vtx.map(|i| &vtx2xyz[i]);
    del_geo_core::tri3::wdw_integral_of_inverse_distance_cubic(a, b, c, q).1
}

fn take_step(q: &[f64; 3], dq: &[f64; 3], step: f64) -> [f64; 3] {
    if dq.squared_norm() == 0. {
        return *q;
    }
    q.add(&dq.normalize().scale(step))
}

/// Take one step along the negative gradient of the inverse-cubic distance integral.
pub fn extend_avoid_intersection_bruteforce(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f64; 3]],
    q: &[f64; 3],
    step: f64,
) -> [f64; 3] {
    let mut dq = [0f64; 3];
    for node2vtx in tri2vtx {
        dq = dq.sub(&triangle_gradient(node2vtx, vtx2xyz, q));
    }
    take_step(q, &dq, step)
}

#[derive(Clone, Copy, Default)]
struct Moment {
    area: f64,
    center: [f64; 3],
    radius_squared: f64,
}

/// Reusable Barnes-Hut approximation of the inverse-cubic surface integral.
pub struct BarnesHut<'a> {
    mesh: TriMesh3Ref<'a, usize, f64>,
    node2tri_btree: &'a [[usize; 3]],
    node2moment: Vec<Moment>,
}

impl<'a> BarnesHut<'a> {
    /// Compute area-weighted centroids and enclosing radii once for a static mesh.
    /// The BVH has root 0, branches `[parent, left, right]` and leaves
    /// `[parent, triangle, usize::MAX]`. Each AABB stores its minimum then maximum.
    pub fn new(
        tri2vtx: &'a [[usize; 3]],
        vtx2xyz: &'a [[f64; 3]],
        node2tri_btree: &'a [[usize; 3]],
        node2aabb: &[[f64; 6]],
    ) -> Self {
        assert_eq!(node2tri_btree.len(), (2 * tri2vtx.len()).saturating_sub(1));
        assert_eq!(node2aabb.len(), node2tri_btree.len());
        let mesh = TriMesh3Ref { tri2vtx, vtx2xyz };
        let mut node2moment = vec![Moment::default(); node2tri_btree.len()];
        // Morton trees need not number parents before their children.
        let mut idx2node = Vec::with_capacity(node2tri_btree.len());
        if !tri2vtx.is_empty() {
            idx2node.push(0);
        }
        for i in 0..node2tri_btree.len() {
            let [_, left, right] = node2tri_btree[idx2node[i]];
            if right != usize::MAX {
                idx2node.extend([left, right]);
            }
        }
        for i_node in idx2node.into_iter().rev() {
            let [_, left, right] = node2tri_btree[i_node];
            let (area, center) = if right == usize::MAX {
                let [a, b, c] = mesh.node2xyz(&tri2vtx[left]);
                (
                    del_geo_core::tri3::area(a, b, c),
                    a.add(b).add(c).scale(1. / 3.),
                )
            } else {
                let (a, b) = (node2moment[left], node2moment[right]);
                let area = a.area + b.area;
                if area == 0. {
                    continue;
                }
                (
                    area,
                    a.center.add(&b.center.sub(&a.center).scale(b.area / area)),
                )
            };
            // Bound the farthest corner relative to the area centroid, which
            // can be offset from the AABB center.
            let aabb = &node2aabb[i_node];
            let extent =
                std::array::from_fn(|k| (center[k] - aabb[k]).max(aabb[k + 3] - center[k]));
            node2moment[i_node] = Moment {
                area,
                center,
                radius_squared: extent.squared_norm(),
            };
        }
        Self {
            mesh,
            node2tri_btree,
            node2moment,
        }
    }

    /// Approximate a node when its radius is smaller than `theta` times the
    /// distance to its centroid. Use `0 <= theta <= 1`. Zero integrates
    /// every triangle, and larger values allow more distant groups to be combined.
    pub fn extend_avoid_intersection(&self, q: &[f64; 3], step: f64, theta: f64) -> [f64; 3] {
        assert!((0.0..=1.0).contains(&theta));
        if self.node2tri_btree.is_empty() || step == 0. {
            return *q;
        }
        let mut dq = [0.; 3];
        let mut stack = Vec::with_capacity(32);
        stack.push(0);
        while let Some(i_node) = stack.pop() {
            let m = &self.node2moment[i_node];
            if m.area == 0. {
                continue;
            }
            let r = q.sub(&m.center);
            let r2 = r.squared_norm();
            if m.radius_squared < theta * theta * r2 {
                // Negative gradient of the monopole potential area / |r|^3.
                dq.add_in_place(&r.scale(3. * m.area / (r2 * r2 * r2.sqrt())));
                continue;
            }
            let [_, left, right] = self.node2tri_btree[i_node];
            if right == usize::MAX {
                dq = dq.sub(&triangle_gradient(
                    &self.mesh.tri2vtx[left],
                    self.mesh.vtx2xyz,
                    q,
                ));
            } else {
                stack.extend([right, left]);
            }
        }
        take_step(q, &dq, step)
    }
}

/// Take one Barnes-Hut step with a supplied triangle BVH and opening angle
/// `theta` in `[0, 1]`. A smaller value improves accuracy. Zero disables approximation.
///
/// This builds the area moments in linear time. For multiple queries, build
/// [`BarnesHut`] once and call [`BarnesHut::extend_avoid_intersection`] for each point.
pub fn extend_avoid_intersection_barnes_hut(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f64; 3]],
    q: &[f64; 3],
    step: f64,
    node2tri_btree: &[[usize; 3]],
    node2aabb: &[[f64; 6]],
    theta: f64,
) -> [f64; 3] {
    BarnesHut::new(tri2vtx, vtx2xyz, node2tri_btree, node2aabb)
        .extend_avoid_intersection(q, step, theta)
}

/// Move every vertex away from the mesh while avoiding the mesh itself.
/// Each vertex first moves by `step` along its normal, then takes `num_iter - 1` more
/// steps using a shared [`BarnesHut`] tree with `theta = 0.2`. With `num_iter == 0`
/// it moves only along the normal.
/// Returns the new positions without modifying the mesh.
pub fn vtx2xyz_extended_avoid_intersection(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f64; 3]],
    step: f64,
    num_iter: usize,
) -> Vec<[f64; 3]> {
    if tri2vtx.is_empty() || step == 0. {
        return vtx2xyz.to_vec();
    }
    let vtx2nrm = vtx2normal(TriMesh3Ref { tri2vtx, vtx2xyz });
    let mut vtx2xyz_extended: Vec<_> = vtx2xyz
        .iter()
        .zip(vtx2nrm)
        .map(|(p, n)| p.add(&n.scale(step)))
        .collect();
    if num_iter <= 1 {
        return vtx2xyz_extended;
    }
    let node2tri_btree = if tri2vtx.len() == 1 {
        vec![[usize::MAX, 0, usize::MAX]]
    } else {
        // Only the Morton ordering uses f32. Keep boxes and moments in f64.
        let origin = &vtx2xyz[tri2vtx[0][0]];
        let vtx2xyz_morton: Vec<_> = vtx2xyz
            .iter()
            .map(|p| p.sub(origin).map(|x| x as f32))
            .collect();
        crate::bvhnodes_morton::from_triangle_mesh(tri2vtx, &vtx2xyz_morton)
    };
    let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
        0,
        &node2tri_btree,
        tri2vtx,
        vtx2xyz,
        None,
    );
    let tree = BarnesHut::new(tri2vtx, vtx2xyz, &node2tri_btree, &node2aabb);
    use rayon::prelude::*;
    vtx2xyz_extended.par_iter_mut().for_each(|q| {
        for _ in 1..num_iter {
            *q = tree.extend_avoid_intersection(q, step, DEFAULT_THETA);
        }
    });
    vtx2xyz_extended
}

#[test]
fn test_extend_avoid_intersection_barnes_hut() {
    let (tri2vtx, vtx2xyz) = crate::trimesh3_primitive::torus_zup::<usize, f64>(0.5, 0.2, 48, 20);
    let node2tri_btree = crate::bvhnodes_topdown_trimesh3::from_triangle_mesh(&tri2vtx, &vtx2xyz);
    let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
        0,
        &node2tri_btree,
        &tri2vtx,
        &vtx2xyz,
        None,
    );
    let tree = BarnesHut::new(&tri2vtx, &vtx2xyz, &node2tri_btree, &node2aabb);
    let step = 0.025;
    let mut errors = [0.0f64; 3];
    for i in 0..32 {
        // Sample the inner and outer sides of the torus at several heights.
        let u = 0.73 * i as f64 + 0.21;
        let v = 1.17 * i as f64 + 0.37;
        let r = 0.2 + step * (1 + i % 5) as f64;
        let rho = 0.5 + r * v.cos();
        let q = [rho * u.cos(), rho * u.sin(), r * v.sin()];
        let reference = extend_avoid_intersection_bruteforce(&tri2vtx, &vtx2xyz, &q, step);
        for (error, theta) in errors.iter_mut().zip([0., DEFAULT_THETA, 0.5]) {
            let actual = tree.extend_avoid_intersection(&q, step, theta);
            assert!((actual.sub(&q).norm() - step).abs() < 1e-14);
            *error = error.max(actual.sub(&reference).norm() / step);
        }
    }
    let [exact, fine, coarse] = errors;
    assert!(exact < 1e-12, "{exact}");
    assert!(fine < 0.005 && fine < coarse, "{fine} {coarse}");
}

#[test]
fn test_extend_avoid_intersection_bunny_1k() -> anyhow::Result<()> {
    use crate::trimesh3_intersection::search_bruteforce;

    let (tri2vtx, vtx2xyz) = crate::io_wavefront_obj::load_tri_mesh::<_, usize, f64>(
        "../asset/bunny_1k.obj",
        Some(1.0),
    )?;
    let step = 0.004;
    let num_iter = 25;
    let vtx2xyz_inflated = vtx2xyz_extended_avoid_intersection(&tri2vtx, &vtx2xyz, step, num_iter);
    assert_eq!(vtx2xyz_inflated.len(), vtx2xyz.len());
    assert!(vtx2xyz_inflated.iter().flatten().all(|x| x.is_finite()));

    // Move the same total distance along each original vertex normal.
    let distance = step * num_iter as f64;
    let vtx2nrm = vtx2normal(TriMesh3Ref {
        tri2vtx: &tri2vtx,
        vtx2xyz: &vtx2xyz,
    });
    let vtx2xyz_normal_offset: Vec<_> = vtx2xyz
        .iter()
        .zip(vtx2nrm)
        .map(|(p, n)| p.add(&n.scale(distance)))
        .collect();
    let n_normal = search_bruteforce(&tri2vtx, &vtx2xyz_normal_offset).len();
    let n_inflated = search_bruteforce(&tri2vtx, &vtx2xyz_inflated).len();
    println!("Self-intersecting pairs (normal offset = {n_normal}, inflated = {n_inflated})");
    assert!(n_inflated < n_normal);

    let signed_volume = |vtx2xyz: &[[f64; 3]]| {
        tri2vtx
            .iter()
            .map(|&[a, b, c]| {
                del_geo_core::tet::volume(&[0.; 3], &vtx2xyz[a], &vtx2xyz[b], &vtx2xyz[c])
            })
            .sum::<f64>()
    };
    assert!(signed_volume(&vtx2xyz_inflated) > signed_volume(&vtx2xyz));

    let out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(out)?;
    crate::io_wavefront_obj::save_tri2vtx_vtx2xyz(
        out.join("trimesh3_approx_distance__extend_avoid_intersection_bunny_1k.obj"),
        &tri2vtx,
        &vtx2xyz_inflated,
    )
}

#[test]
fn test_extend_avoid_intersection_bunny_1k_hairs() -> anyhow::Result<()> {
    use rand::{RngExt, SeedableRng};
    use rayon::prelude::*;

    let (tri2vtx, vtx2xyz) = crate::io_wavefront_obj::load_tri_mesh::<_, usize, f64>(
        "../asset/bunny_1k.obj",
        Some(1.0),
    )?;
    let node2tri_btree = crate::bvhnodes_topdown_trimesh3::from_triangle_mesh(&tri2vtx, &vtx2xyz);
    let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
        0,
        &node2tri_btree,
        &tri2vtx,
        &vtx2xyz,
        None,
    );
    let tree = BarnesHut::new(&tri2vtx, &vtx2xyz, &node2tri_btree, &node2aabb);

    let num_samples = 1000;
    let num_iter = 50;
    let step = 0.004;
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let tri2cumsumarea = crate::trimesh::tri2cumsumarea(&tri2vtx, vtx2xyz.as_flattened(), 3);
    let mut vtx2xyz_hairs = vec![[0.; 3]; num_samples * (num_iter + 1)];
    for hair in vtx2xyz_hairs.chunks_exact_mut(num_iter + 1) {
        let (i_tri, r0, r1) =
            crate::trimesh::sample_uniformly(&tri2cumsumarea, rng.random(), rng.random());
        let tri = crate::trimesh3::to_tri3(&tri2vtx, &vtx2xyz, i_tri);
        hair[0] = tri.position_from_barycentric_coordinates(r0, r1);
        // Start along the face normal to avoid evaluating the integral on the surface.
        hair[1] = hair[0].add(&tri.unit_normal().scale(step));
    }
    vtx2xyz_hairs
        .par_chunks_mut(num_iter + 1)
        .enumerate()
        .for_each(|(i_sample, hair)| {
            for i in 2..=num_iter {
                hair[i] = tree.extend_avoid_intersection(&hair[i - 1], step, DEFAULT_THETA);
            }
            for (i, segment) in hair.windows(2).enumerate() {
                let length = segment[1].sub(&segment[0]).norm();
                assert!(
                    (length - step).abs() < 1e-12,
                    "sample {i_sample}, segment {i}, length {length}"
                );
            }
        });

    let out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(out)?;
    let hair2vtx_offset: Vec<_> = (0..=num_samples).map(|i| i * (num_iter + 1)).collect();
    crate::io_wavefront_obj::save_polyline2vtx_vtx2xyz(
        out.join("trimesh3_approx_distance__extend_avoid_intersection_bunny_1k_hairs.obj"),
        &hair2vtx_offset,
        &vtx2xyz_hairs,
    )
}

#[test]
fn test_barnes_hut_area_weighted_center() {
    // Areas 1 and 3 give the combined centroid (11/3, 5/6, 0).
    let tri2vtx = [[0, 1, 2], [3, 4, 5]];
    let vtx2xyz = [
        [0., 0., 0.],
        [2., 0., 0.],
        [0., 1., 0.],
        [4., 0., 0.],
        [6., 0., 0.],
        [4., 3., 0.],
    ];
    let node2tri_btree = [[usize::MAX, 1, 2], [0, 0, usize::MAX], [0, 1, usize::MAX]];
    let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
        0,
        &node2tri_btree,
        &tri2vtx,
        &vtx2xyz,
        None,
    );
    let q = [1., 2., 30.];
    let step = 0.1;
    let actual = extend_avoid_intersection_barnes_hut(
        &tri2vtx,
        &vtx2xyz,
        &q,
        step,
        &node2tri_btree,
        &node2aabb,
        0.2,
    );
    let direction = q.sub(&[11. / 3., 5. / 6., 0.]).normalize();
    assert!(actual.sub(&q.add(&direction.scale(step))).norm() < 1e-14);
    assert_eq!(
        extend_avoid_intersection_barnes_hut(&[], &[], &q, step, &[], &[], 0.2),
        q
    );
}

#[test]
fn test_barnes_hut_single_triangle() {
    let tri2vtx = [[0, 1, 2]];
    let vtx2xyz = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let step = 0.05;
    let vtx2xyz_extended = vtx2xyz_extended_avoid_intersection(&tri2vtx, &vtx2xyz, step, 2);
    for (p, actual) in vtx2xyz.iter().zip(vtx2xyz_extended) {
        let q = p.add(&[0., 0., step]);
        assert_eq!(
            actual,
            extend_avoid_intersection_bruteforce(&tri2vtx, &vtx2xyz, &q, step)
        );
    }
}

#[test]
fn test_vtx2xyz_extended_avoid_intersection() {
    let mesh = crate::trimesh3_primitive::sphere_yup::<usize, f64>(1.0, 16, 8);
    let step = 0.05;
    for num_iter in [1, 4] {
        let vtx2xyz_extended =
            vtx2xyz_extended_avoid_intersection(&mesh.tri2vtx, &mesh.vtx2xyz, step, num_iter);
        assert_eq!(vtx2xyz_extended.len(), mesh.vtx2xyz.len());
        // every step moves the vertex outward by about `step` on a sphere
        for (p0, p1) in mesh.vtx2xyz.iter().zip(vtx2xyz_extended.iter()) {
            let r0 = del_geo_core::vec3::norm(p0);
            let r1 = del_geo_core::vec3::norm(p1);
            assert!(r1 > r0);
            assert!((r1 - r0 - step * num_iter as f64).abs() < 0.3 * step * num_iter as f64);
        }
    }
}
