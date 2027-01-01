use del_geo_core::ccd3::{EdgeEdge, FaceVertex};
use num_traits::AsPrimitive;

fn edge_edge_time<'a, T>(
    [i0, i1]: [usize; 2],
    [j0, j1]: [usize; 2],
    vtx2xyz_start: &'a [[T; 3]],
    vtx2xyz_end: &'a [[T; 3]],
    epsilon: T,
) -> Option<T>
where
    T: num_traits::Float + 'static + std::fmt::Debug + std::fmt::Display,
    i64: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    if i0 == j0 || i0 == j1 || i1 == j0 || i1 == j1 {
        return None;
    }
    let at = |vtx2xyz: &'a [[T; 3]]| EdgeEdge {
        a0: &vtx2xyz[i0],
        a1: &vtx2xyz[i1],
        b0: &vtx2xyz[j0],
        b1: &vtx2xyz[j1],
    };
    del_geo_core::ccd3::intersecting_time_ee(at(vtx2xyz_start), at(vtx2xyz_end), epsilon)
}

fn face_vertex_time<'a, T>(
    tri: [usize; 3],
    v: usize,
    vtx2xyz_start: &'a [[T; 3]],
    vtx2xyz_end: &'a [[T; 3]],
    epsilon: T,
) -> Option<T>
where
    T: num_traits::Float + 'static + std::fmt::Debug + std::fmt::Display,
    i64: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    if tri.contains(&v) {
        return None;
    }
    let at = |vtx2xyz: &'a [[T; 3]]| FaceVertex {
        f0: &vtx2xyz[tri[0]],
        f1: &vtx2xyz[tri[1]],
        f2: &vtx2xyz[tri[2]],
        v: &vtx2xyz[v],
    };
    del_geo_core::ccd3::intersecting_time_fv(at(vtx2xyz_start), at(vtx2xyz_end), epsilon)
}

fn morton_nodes<const N: usize>(elem2vtx: &[[usize; N]], vtx2xyz: &[[f32; 3]]) -> Vec<[usize; 3]> {
    match elem2vtx.len() {
        0 => vec![],
        1 => vec![[usize::MAX, 0, usize::MAX]],
        _ => {
            let elem2center = crate::elem2center::from_uniform_mesh_as_points(elem2vtx, vtx2xyz);
            crate::bvhnodes_morton::from_vtx2xyz(&elem2center)
        }
    }
}

/// Build a Morton tree using mid-step centers, then bound the full linear motion.
/// Only the spatial ordering uses f32. The swept boxes retain the input precision.
fn swept_bvh<T: num_traits::Float, const N: usize>(
    elem2vtx: &[[usize; N]],
    vtx2xyz_start: &[[T; 3]],
    vtx2xyz_end: &[[T; 3]],
) -> (Vec<[usize; 3]>, Vec<[T; 6]>) {
    if elem2vtx.is_empty() {
        return (vec![], vec![]);
    }
    let half = T::one() / (T::one() + T::one());
    let vtx2xyz_mid: Vec<[f32; 3]> = vtx2xyz_start
        .iter()
        .zip(vtx2xyz_end)
        .map(|(p, q)| std::array::from_fn(|k| ((p[k] + q[k]) * half).to_f32().unwrap()))
        .collect();
    let node2elem_btree = morton_nodes(elem2vtx, &vtx2xyz_mid);
    let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
        0,
        &node2elem_btree,
        elem2vtx,
        vtx2xyz_start,
        Some(vtx2xyz_end),
    );
    (node2elem_btree, node2aabb)
}

struct Bvh<'a, B, F> {
    node2elem_btree: &'a [[usize; 3]],
    node2aabb: &'a [B],
    overlaps: F,
}

impl<B, F: Fn(&B, &B) -> bool> Bvh<'_, B, F> {
    fn visit_overlaps(&self, node: usize, query: &B, visit: &mut impl FnMut(usize)) {
        if !(self.overlaps)(&self.node2aabb[node], query) {
            return;
        }
        let [_, left, right] = self.node2elem_btree[node];
        if right == usize::MAX {
            visit(left);
        } else {
            self.visit_overlaps(left, query, visit);
            self.visit_overlaps(right, query, visit);
        }
    }

    // Starting with two identical roots visits each unordered leaf pair once.
    fn visit_pairs(&self, i: usize, j: usize, visit: &mut impl FnMut(usize, usize)) {
        let [_, a, b] = self.node2elem_btree[i];
        if i == j {
            if b != usize::MAX && (self.overlaps)(&self.node2aabb[i], &self.node2aabb[i]) {
                self.visit_pairs(a, a, visit);
                self.visit_pairs(a, b, visit);
                self.visit_pairs(b, b, visit);
            }
            return;
        }
        let [_, c, d] = self.node2elem_btree[j];
        if b == usize::MAX {
            self.visit_overlaps(j, &self.node2aabb[i], &mut |edge| visit(a, edge));
        } else if d == usize::MAX {
            self.visit_overlaps(i, &self.node2aabb[j], &mut |edge| visit(edge, c));
        } else if (self.overlaps)(&self.node2aabb[i], &self.node2aabb[j]) {
            self.visit_pairs(a, c, visit);
            self.visit_pairs(a, d, visit);
            self.visit_pairs(b, c, visit);
            self.visit_pairs(b, d, visit);
        }
    }
}

pub fn edge_edge_between_bvh_branches<T>(
    edge2vtx: &[[usize; 2]],
    vtx2xyz_start: &[[T; 3]],
    vtx2xyz_end: &[[T; 3]],
    i_node0: usize,
    i_node1: usize,
    node2edge_btree: &[[usize; 3]],
    node2aabb: &[[T; 6]],
) where
    T: num_traits::Float + 'static + std::fmt::Debug + std::fmt::Display,
    i64: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    let bvh = Bvh {
        node2elem_btree: node2edge_btree,
        node2aabb,
        overlaps: del_geo_core::aabb3::is_intersect,
    };
    bvh.visit_pairs(i_node0, i_node1, &mut |i, j| {
        if let Some(t) = edge_edge_time(
            edge2vtx[i],
            edge2vtx[j],
            vtx2xyz_start,
            vtx2xyz_end,
            1.0e-5.as_(),
        ) {
            dbg!(t);
        }
    });
}

pub fn edge_edge_inside_branch<T>(
    edge2vtx: &[[usize; 2]],
    vtx2xyz_start: &[[T; 3]],
    vtx2xyz_end: &[[T; 3]],
    i_node: usize,
    node2edge_btree: &[[usize; 3]],
    node2aabb: &[[T; 6]],
) where
    T: num_traits::Float + 'static + std::fmt::Display + std::fmt::Debug,
    i64: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    edge_edge_between_bvh_branches(
        edge2vtx,
        vtx2xyz_start,
        vtx2xyz_end,
        i_node,
        i_node,
        node2edge_btree,
        node2aabb,
    );
}

/// Search for edge-edge and face-vertex contacts over t in [0, 1] with epsilon 1e-5.
/// Supply a triangle BVH with AABBs covering both endpoint configurations, or pass
/// two empty slices to build it here. The edge BVH is built internally.
pub fn search_with_bvh<T>(
    edge2vtx: &[[usize; 2]],
    tri2vtx: &[[usize; 3]],
    vtx2xyz_start: &[[T; 3]],
    vtx2xyz_end: &[[T; 3]],
    node2tri_btree: &[[usize; 3]],
    node2aabb: &[[T; 6]],
) -> (Vec<[usize; 3]>, Vec<T>)
where
    T: num_traits::Float + 'static + std::fmt::Debug + std::fmt::Display,
    i64: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    search_with_bvh_and_epsilon(
        edge2vtx,
        tri2vtx,
        vtx2xyz_start,
        vtx2xyz_end,
        node2tri_btree,
        node2aabb,
        1.0e-5.as_(),
    )
}

/// Like [`search_with_bvh`], with the same root tolerance and output order as
/// [`search_bruteforce`] for a given `epsilon`.
pub fn search_with_bvh_and_epsilon<T>(
    edge2vtx: &[[usize; 2]],
    tri2vtx: &[[usize; 3]],
    vtx2xyz_start: &[[T; 3]],
    vtx2xyz_end: &[[T; 3]],
    node2tri_btree: &[[usize; 3]],
    node2aabb: &[[T; 6]],
    epsilon: T,
) -> (Vec<[usize; 3]>, Vec<T>)
where
    T: num_traits::Float + 'static + std::fmt::Debug + std::fmt::Display,
    i64: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    assert_eq!(vtx2xyz_start.len(), vtx2xyz_end.len());
    assert_eq!(node2tri_btree.len(), node2aabb.len());
    let mut hits = Vec::new();
    if edge2vtx.len() >= 2 {
        let (node2edge_btree, node2aabb) = swept_bvh(edge2vtx, vtx2xyz_start, vtx2xyz_end);
        let bvh = Bvh {
            node2elem_btree: &node2edge_btree,
            node2aabb: &node2aabb,
            overlaps: del_geo_core::aabb3::is_intersect,
        };
        bvh.visit_pairs(0, 0, &mut |a, b| {
            // Match the argument order of the brute-force narrow phase.
            let (i, j) = (a.min(b), a.max(b));
            if let Some(t) = edge_edge_time(
                edge2vtx[i],
                edge2vtx[j],
                vtx2xyz_start,
                vtx2xyz_end,
                epsilon,
            ) {
                hits.push(([i, j, 0], t));
            }
        });
    }
    if !tri2vtx.is_empty() {
        let (node2tri_btree_owned, node2aabb_owned);
        let bvh = if node2tri_btree.is_empty() {
            (node2tri_btree_owned, node2aabb_owned) =
                swept_bvh(tri2vtx, vtx2xyz_start, vtx2xyz_end);
            Bvh {
                node2elem_btree: &node2tri_btree_owned,
                node2aabb: &node2aabb_owned,
                overlaps: del_geo_core::aabb3::is_intersect,
            }
        } else {
            assert_eq!(node2tri_btree.len(), 2 * tri2vtx.len() - 1);
            Bvh {
                node2elem_btree: node2tri_btree,
                node2aabb,
                overlaps: del_geo_core::aabb3::is_intersect,
            }
        };
        for (v, (&p, &q)) in vtx2xyz_start.iter().zip(vtx2xyz_end).enumerate() {
            let query = crate::vtx2xyz::aabb3(&[p, q], T::zero());
            bvh.visit_overlaps(0, &query, &mut |i| {
                if let Some(t) =
                    face_vertex_time(tri2vtx[i], v, vtx2xyz_start, vtx2xyz_end, epsilon)
                {
                    hits.push(([i, v, 1], t));
                }
            });
        }
    }
    hits.sort_unstable_by_key(|&([i, j, kind], _)| (kind, i, j));
    hits.into_iter().unzip()
}

#[derive(Clone, Copy)]
struct MotionBounds<T> {
    start: [T; 6],
    end: [T; 6],
    meshes: u8,
}

impl<T: num_traits::Float> MotionBounds<T> {
    fn may_overlap_by(&self, other: &Self, t_max: T) -> bool {
        if (self.meshes | other.meshes) != 3 {
            return false;
        }
        // Interpolated endpoint boxes enclose every linearly moving vertex.
        // A positive gap at both 0 and t_max separates the boxes throughout.
        for k in 0..3 {
            let (left, right) = if self.start[k + 3] < other.start[k] {
                (self, other)
            } else if other.start[k + 3] < self.start[k] {
                (other, self)
            } else {
                continue;
            };
            let gap0 = right.start[k] - left.start[k + 3];
            let gap1 = right.end[k] - left.end[k + 3];
            if (T::one() - t_max) * gap0 + t_max * gap1 > T::zero() {
                return false;
            }
        }
        true
    }
}

// With no split, every pair of primitives is eligible, including self contacts.
fn mesh_mask(v: usize, split: Option<usize>) -> u8 {
    match split {
        Some(n) if v < n => 1,
        Some(_) => 2,
        None => 3,
    }
}

fn motion_bounds<T: num_traits::Float, const N: usize>(
    node2elem_btree: &[[usize; 3]],
    elem2vtx: &[[usize; N]],
    vtx2xyz_start: &[[T; 3]],
    vtx2xyz_end: &[[T; 3]],
    split: Option<usize>,
) -> Vec<MotionBounds<T>> {
    fn fill<T: num_traits::Float>(
        i: usize,
        node2elem_btree: &[[usize; 3]],
        node2motion_bounds: &mut [MotionBounds<T>],
        leaf: &impl Fn(usize) -> MotionBounds<T>,
    ) -> MotionBounds<T> {
        let [_, l, r] = node2elem_btree[i];
        node2motion_bounds[i] = if r == usize::MAX {
            leaf(l)
        } else {
            let a = fill(l, node2elem_btree, node2motion_bounds, leaf);
            let b = fill(r, node2elem_btree, node2motion_bounds, leaf);
            MotionBounds {
                start: del_geo_core::aabb3::from_two_aabbs(&a.start, &b.start),
                end: del_geo_core::aabb3::from_two_aabbs(&a.end, &b.end),
                meshes: a.meshes | b.meshes,
            }
        };
        node2motion_bounds[i]
    }

    let empty = MotionBounds {
        start: [T::zero(); 6],
        end: [T::zero(); 6],
        meshes: 0,
    };
    let mut node2motion_bounds = vec![empty; node2elem_btree.len()];
    fill(0, node2elem_btree, &mut node2motion_bounds, &|i| {
        let vertices = &elem2vtx[i];
        MotionBounds {
            start: crate::vtx2xyz::aabb3_indexed(vertices, vtx2xyz_start, T::zero()),
            end: crate::vtx2xyz::aabb3_indexed(vertices, vtx2xyz_end, T::zero()),
            meshes: mesh_mask(vertices[0], split),
        }
    });
    node2motion_bounds
}

/// Earliest edge-edge or face-vertex contact during linear motion over `[0, 1]`.
/// Returns `None` if there is no contact, including when both primitive lists are empty.
/// For two merged meshes, pass `Some(num_vertices_of_first_mesh)` to exclude
/// self contacts. Each primitive must then belong entirely to one mesh.
/// Pass `None` to include self contacts as in [`search_bruteforce`].
pub fn first_intersection_time_with_bvh<T>(
    edge2vtx: &[[usize; 2]],
    tri2vtx: &[[usize; 3]],
    vtx2xyz_start: &[[T; 3]],
    vtx2xyz_end: &[[T; 3]],
    vertex_split: Option<usize>,
    epsilon: T,
) -> Option<T>
where
    T: num_traits::Float + 'static + std::fmt::Debug + std::fmt::Display,
    i64: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    assert_eq!(vtx2xyz_start.len(), vtx2xyz_end.len());
    // Both traversal callbacks see the latest bound, including within a subtree.
    let best = std::cell::Cell::new(None::<T>);
    let overlaps = |a: &MotionBounds<T>, b: &MotionBounds<T>| {
        let t_max = best.get().unwrap_or(T::one());
        t_max > T::zero() && a.may_overlap_by(b, t_max)
    };
    let record = |t: Option<T>| {
        if let Some(t) = t {
            if best.get().is_none_or(|previous| t < previous) {
                best.set(Some(t));
            }
        }
    };

    // Sort by initial position so initially separate meshes tend to form distinct branches.
    let vtx2xyz_start_f32: Vec<_> = vtx2xyz_start
        .iter()
        .map(|p| p.map(|x| x.to_f32().unwrap()))
        .collect();
    if !tri2vtx.is_empty() {
        let node2tri_btree = morton_nodes(tri2vtx, &vtx2xyz_start_f32);
        let node2motion_bounds = motion_bounds(
            &node2tri_btree,
            tri2vtx,
            vtx2xyz_start,
            vtx2xyz_end,
            vertex_split,
        );
        let bvh = Bvh {
            node2elem_btree: &node2tri_btree,
            node2aabb: &node2motion_bounds,
            overlaps,
        };
        for (v, (&p, &q)) in vtx2xyz_start.iter().zip(vtx2xyz_end).enumerate() {
            let point = MotionBounds {
                start: [p[0], p[1], p[2], p[0], p[1], p[2]],
                end: [q[0], q[1], q[2], q[0], q[1], q[2]],
                meshes: mesh_mask(v, vertex_split),
            };
            bvh.visit_overlaps(0, &point, &mut |i| {
                record(face_vertex_time(
                    tri2vtx[i],
                    v,
                    vtx2xyz_start,
                    vtx2xyz_end,
                    epsilon,
                ));
            });
            if best.get() == Some(T::zero()) {
                return best.get();
            }
        }
    }
    if edge2vtx.len() >= 2 {
        let node2edge_btree = morton_nodes(edge2vtx, &vtx2xyz_start_f32);
        let node2motion_bounds = motion_bounds(
            &node2edge_btree,
            edge2vtx,
            vtx2xyz_start,
            vtx2xyz_end,
            vertex_split,
        );
        let bvh = Bvh {
            node2elem_btree: &node2edge_btree,
            node2aabb: &node2motion_bounds,
            overlaps,
        };
        bvh.visit_pairs(0, 0, &mut |a, b| {
            let (i, j) = (a.min(b), a.max(b));
            record(edge_edge_time(
                edge2vtx[i],
                edge2vtx[j],
                vtx2xyz_start,
                vtx2xyz_end,
                epsilon,
            ));
        });
    }
    best.get()
}

pub fn search_bruteforce<T>(
    edge2vtx: &[[usize; 2]],
    tri2vtx: &[[usize; 3]],
    vtx2xyz_start: &[[T; 3]],
    vtx2xyz_end: &[[T; 3]],
    epsilon: T,
) -> (Vec<[usize; 3]>, Vec<T>)
where
    T: num_traits::Float + 'static + std::fmt::Display + std::fmt::Debug,
    i64: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    assert_eq!(vtx2xyz_start.len(), vtx2xyz_end.len());
    let mut pairs = Vec::new();
    let mut times = Vec::new();
    for (i, &edge) in edge2vtx.iter().enumerate() {
        for (j, &other) in edge2vtx.iter().enumerate().skip(i + 1) {
            if let Some(t) = edge_edge_time(edge, other, vtx2xyz_start, vtx2xyz_end, epsilon) {
                pairs.push([i, j, 0]);
                times.push(t);
            }
        }
    }
    for (i, &tri) in tri2vtx.iter().enumerate() {
        for v in 0..vtx2xyz_start.len() {
            if let Some(t) = face_vertex_time(tri, v, vtx2xyz_start, vtx2xyz_end, epsilon) {
                pairs.push([i, v, 1]);
                times.push(t);
            }
        }
    }
    (pairs, times)
}

#[allow(clippy::identity_op)]
pub fn print_intersection<T>(intersection_pair: &[usize], intersection_time: &[T])
where
    T: std::fmt::Display + Copy,
{
    for i in 0..intersection_pair.len() / 3 {
        if intersection_pair[i * 3 + 2] == 0 {
            // edge-edge
            println!(
                "edge-edge {} {} ## {}",
                intersection_pair[i * 3 + 0],
                intersection_pair[i * 3 + 1],
                intersection_time[i]
            );
        } else {
            println!(
                "face-vtx {} {} ## {}",
                intersection_pair[i * 3 + 0],
                intersection_pair[i * 3 + 1],
                intersection_time[i]
            );
        }
    }
}

#[test]
fn test_ccd_swept_triangle_and_edge() {
    let tri2vtx = [[0, 1, 2]];
    let edge2vtx = [[0, 1], [3, 4]];
    let vtx2xyz_start = [
        [-1.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, -1.0, 2.0],
        [0.0, 1.0, 1.0],
    ];
    // The triangle passes vertex 4 at t=1/2 and crosses edge (3, 4) at t=3/4.
    let mut vtx2xyz_end = vtx2xyz_start;
    for p in &mut vtx2xyz_end[..3] {
        p[2] += 2.0;
    }
    let (node2tri_btree, node2aabb) = swept_bvh(&tri2vtx, &vtx2xyz_start, &vtx2xyz_end);
    let hits = search_with_bvh(
        &edge2vtx,
        &tri2vtx,
        &vtx2xyz_start,
        &vtx2xyz_end,
        &node2tri_btree,
        &node2aabb,
    );
    assert_eq!(
        hits,
        search_bruteforce(&edge2vtx, &tri2vtx, &vtx2xyz_start, &vtx2xyz_end, 1.0e-5)
    );
    assert_eq!(hits.0, [[0, 1, 0], [0, 4, 1]]);
    assert_eq!(hits.1, [0.75, 0.5]);
    assert_eq!(
        first_intersection_time_with_bvh(
            &edge2vtx,
            &tri2vtx,
            &vtx2xyz_start,
            &vtx2xyz_end,
            None,
            1.0e-5
        ),
        Some(0.5)
    );
    assert_eq!(
        first_intersection_time_with_bvh(
            &edge2vtx,
            &[],
            &vtx2xyz_start,
            &vtx2xyz_end,
            None,
            1.0e-5
        ),
        Some(0.75)
    );

    let stationary = search_with_bvh(
        &edge2vtx,
        &tri2vtx,
        &vtx2xyz_start,
        &vtx2xyz_start,
        &[],
        &[],
    );
    assert!(stationary.0.is_empty() && stationary.1.is_empty());
    assert_eq!(
        first_intersection_time_with_bvh(
            &edge2vtx,
            &tri2vtx,
            &vtx2xyz_start,
            &vtx2xyz_start,
            None,
            1.0e-5
        ),
        None
    );

    // Lower the outside vertex. The edge now crosses before the face-vertex hit.
    let mut vtx2xyz_start = vtx2xyz_start;
    vtx2xyz_start[3][2] = 0.0;
    vtx2xyz_end[3][2] = 0.0;
    let hits = search_bruteforce(&edge2vtx, &tri2vtx, &vtx2xyz_start, &vtx2xyz_end, 1.0e-5);
    assert_eq!(hits.1, [0.25, 0.5]);
    assert_eq!(
        first_intersection_time_with_bvh(
            &edge2vtx,
            &tri2vtx,
            &vtx2xyz_start,
            &vtx2xyz_end,
            Some(3),
            1.0e-5
        ),
        Some(0.25)
    );
}

#[test]
fn test_ccd_pruning_and_endpoint_contacts() {
    let tri2vtx = [[0, 1, 2]];
    let vtx2xyz_start = [
        [0.0f64, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.25, 0.25, 0.0],
        [0.25, 0.25, 1.0],
    ];
    let mut vtx2xyz_end = vtx2xyz_start;
    vtx2xyz_end[3][2] = -1.0;
    vtx2xyz_end[4][2] = 0.0;

    // Vertex 3 touches at t=0 but belongs to the same mesh as the face.
    let first = |split| {
        first_intersection_time_with_bvh(
            &[],
            &tri2vtx,
            &vtx2xyz_start,
            &vtx2xyz_end,
            split,
            1.0e-12,
        )
    };
    assert_eq!(first(None), Some(0.0));
    assert_eq!(first(Some(4)), Some(1.0));

    let node2elem_btree = [[usize::MAX, 0, usize::MAX]];
    let face = motion_bounds(
        &node2elem_btree,
        &tri2vtx,
        &vtx2xyz_start,
        &vtx2xyz_end,
        Some(4),
    )[0];
    let point = motion_bounds(
        &node2elem_btree,
        &[[4]],
        &vtx2xyz_start,
        &vtx2xyz_end,
        Some(4),
    )[0];
    assert!(face.may_overlap_by(&point, 1.0));
    assert!(!face.may_overlap_by(&point, 0.75));
}

#[test]
fn test_ccd_bunny_1k_torus() {
    use del_geo_core::vec3::Vec3;

    let gap = 0.8;
    let (tri2vtx, vtx2xyz_start, num_bunny_vtx) = {
        let (mut tri2vtx, mut vtx2xyz_start) = crate::io::wavefront_obj::load_tri_mesh::<
            _,
            usize,
            f64,
        >("../asset/bunny_1k.obj", Some(1.0))
        .unwrap();
        let (tri2vtx_torus, vtx2xyz_torus) =
            crate::trimesh3_primitive::torus_zup::<usize, f64>(0.5, 0.2, 16, 10);

        // Ten minor divisions give the torus a flat top band. Place the bunny's
        // lowest vertex over its interior so the initial gap predicts first contact.
        let bottom = vtx2xyz_start
            .iter()
            .min_by(|a, b| a[2].total_cmp(&b[2]))
            .unwrap();
        let top_z = crate::vtx2xyz::aabb3(&vtx2xyz_torus, 0.0)[5];
        let shift = [0.1, 0.5, top_z + gap].sub(bottom);
        for p in &mut vtx2xyz_start {
            *p = p.add(&shift);
        }
        let num_bunny_vtx = vtx2xyz_start.len();
        crate::uniform_mesh::merge(
            &mut tri2vtx,
            &mut vtx2xyz_start,
            &tri2vtx_torus,
            &vtx2xyz_torus,
        );
        (tri2vtx, vtx2xyz_start, num_bunny_vtx)
    };

    // Linear motion over t in [0, 1].
    let (vtx2xyz_end, expected) = {
        let bunny_velocity = [0.0, 0.0, -1.5];
        let torus_velocity = [0.0, 0.0, 0.5];
        let mut vtx2xyz_end = vtx2xyz_start.clone();
        let (vtx2xyz_bunny, vtx2xyz_torus) = vtx2xyz_end.split_at_mut(num_bunny_vtx);
        for p in vtx2xyz_bunny {
            *p = p.add(&bunny_velocity);
        }
        for p in vtx2xyz_torus {
            *p = p.add(&torus_velocity);
        }
        let expected = gap / (torus_velocity[2] - bunny_velocity[2]);
        (vtx2xyz_end, expected)
    };

    let edge2vtx = crate::edge2vtx::from_triangle_mesh(&tri2vtx, vtx2xyz_start.len());
    let epsilon = 1.0e-12;
    let start = std::time::Instant::now();
    let toi = first_intersection_time_with_bvh(
        &edge2vtx,
        &tri2vtx,
        &vtx2xyz_start,
        &vtx2xyz_end,
        Some(num_bunny_vtx),
        epsilon,
    )
    .expect("the bunny should hit the torus");
    println!(
        "first contact BVH including construction: {:?}",
        start.elapsed()
    );
    let start = std::time::Instant::now();
    let (pairs, times) = search_with_bvh_and_epsilon(
        &edge2vtx,
        &tri2vtx,
        &vtx2xyz_start,
        &vtx2xyz_end,
        &[],
        &[],
        epsilon,
    );
    println!("BVH including construction: {:?}", start.elapsed());
    {
        let start = std::time::Instant::now();
        let (reference_pairs, reference_times) =
            search_bruteforce(&edge2vtx, &tri2vtx, &vtx2xyz_start, &vtx2xyz_end, epsilon);
        println!("brute force: {:?}", start.elapsed());
        assert_eq!(pairs.len(), reference_pairs.len());
        assert_eq!(pairs, reference_pairs);
        assert_eq!(times, reference_times);
    }
    let is_bunny = |v: usize| v < num_bunny_vtx;
    let reference_toi = pairs
        .into_iter()
        .zip(times)
        .filter(|([i, j, kind], _)| match kind {
            0 => is_bunny(edge2vtx[*i][0]) != is_bunny(edge2vtx[*j][0]),
            1 => is_bunny(tri2vtx[*i][0]) != is_bunny(*j),
            _ => unreachable!(),
        })
        .map(|(_, t)| t)
        .min_by(f64::total_cmp)
        .expect("the bunny should hit the torus");
    assert_eq!(toi, reference_toi);
    println!("bunny_1k vs torus: first contact at t = {toi}");
    assert!(
        (toi - expected).abs() < 1.0e-7,
        "t = {toi}, expected {expected}"
    );

    let vtx2xyz_contact: Vec<_> = vtx2xyz_start
        .iter()
        .zip(&vtx2xyz_end)
        .map(|(p0, p1)| p0.add(&p1.sub(p0).scale(toi)))
        .collect();
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join("trimesh3_intersection_time__ccd_bunny_1k_torus.obj"),
        &tri2vtx,
        &vtx2xyz_contact,
    )
    .unwrap();
}
