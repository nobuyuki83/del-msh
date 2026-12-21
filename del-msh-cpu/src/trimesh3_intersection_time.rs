use del_geo_core::ccd3::{EdgeEdge, FaceVertex};
use num_traits::AsPrimitive;

fn edge_edge_time<'a, T>(
    [i0, i1]: [usize; 2],
    [j0, j1]: [usize; 2],
    start: &'a [[T; 3]],
    end: &'a [[T; 3]],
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
    let at = |xyz: &'a [[T; 3]]| EdgeEdge {
        a0: &xyz[i0],
        a1: &xyz[i1],
        b0: &xyz[j0],
        b1: &xyz[j1],
    };
    del_geo_core::ccd3::intersecting_time_ee(at(start), at(end), epsilon)
}

fn face_vertex_time<'a, T>(
    tri: [usize; 3],
    v: usize,
    start: &'a [[T; 3]],
    end: &'a [[T; 3]],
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
    let at = |xyz: &'a [[T; 3]]| FaceVertex {
        f0: &xyz[tri[0]],
        f1: &xyz[tri[1]],
        f2: &xyz[tri[2]],
        v: &xyz[v],
    };
    del_geo_core::ccd3::intersecting_time_fv(at(start), at(end), epsilon)
}

fn morton_nodes<const N: usize>(elem2vtx: &[[usize; N]], xyz: &[[f32; 3]]) -> Vec<[usize; 3]> {
    match elem2vtx.len() {
        0 => vec![],
        1 => vec![[usize::MAX, 0, usize::MAX]],
        _ => {
            let centers = crate::elem2center::from_uniform_mesh_as_points(elem2vtx, xyz);
            crate::bvhnodes_morton::from_vtx2xyz(&centers)
        }
    }
}

/// Build a Morton tree using mid-step centers, then bound the full linear motion.
/// Only the spatial ordering uses f32. The swept boxes retain the input precision.
fn swept_bvh<T: num_traits::Float, const N: usize>(
    elem2vtx: &[[usize; N]],
    start: &[[T; 3]],
    end: &[[T; 3]],
) -> (Vec<[usize; 3]>, Vec<[T; 6]>) {
    if elem2vtx.is_empty() {
        return (vec![], vec![]);
    }
    let half = T::one() / (T::one() + T::one());
    let midpoints: Vec<[f32; 3]> = start
        .iter()
        .zip(end)
        .map(|(p, q)| std::array::from_fn(|k| ((p[k] + q[k]) * half).to_f32().unwrap()))
        .collect();
    let nodes = morton_nodes(elem2vtx, &midpoints);
    let boxes =
        crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(0, &nodes, elem2vtx, start, Some(end));
    (nodes, boxes)
}

struct Bvh<'a, B, F> {
    nodes: &'a [[usize; 3]],
    boxes: &'a [B],
    overlaps: F,
}

impl<B, F: Fn(&B, &B) -> bool> Bvh<'_, B, F> {
    fn visit_overlaps(&self, node: usize, query: &B, visit: &mut impl FnMut(usize)) {
        if !(self.overlaps)(&self.boxes[node], query) {
            return;
        }
        let [_, left, right] = self.nodes[node];
        if right == usize::MAX {
            visit(left);
        } else {
            self.visit_overlaps(left, query, visit);
            self.visit_overlaps(right, query, visit);
        }
    }

    // Starting with two identical roots visits each unordered leaf pair once.
    fn visit_pairs(&self, i: usize, j: usize, visit: &mut impl FnMut(usize, usize)) {
        let [_, a, b] = self.nodes[i];
        if i == j {
            if b != usize::MAX && (self.overlaps)(&self.boxes[i], &self.boxes[i]) {
                self.visit_pairs(a, a, visit);
                self.visit_pairs(a, b, visit);
                self.visit_pairs(b, b, visit);
            }
            return;
        }
        let [_, c, d] = self.nodes[j];
        if b == usize::MAX {
            self.visit_overlaps(j, &self.boxes[i], &mut |edge| visit(a, edge));
        } else if d == usize::MAX {
            self.visit_overlaps(i, &self.boxes[j], &mut |edge| visit(edge, c));
        } else if (self.overlaps)(&self.boxes[i], &self.boxes[j]) {
            self.visit_pairs(a, c, visit);
            self.visit_pairs(a, d, visit);
            self.visit_pairs(b, c, visit);
            self.visit_pairs(b, d, visit);
        }
    }
}

pub fn edge_edge_between_bvh_branches<T>(
    edge2vtx: &[[usize; 2]],
    vtx2xyz0: &[[T; 3]],
    vtx2xyz1: &[[T; 3]],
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
        nodes: node2edge_btree,
        boxes: node2aabb,
        overlaps: del_geo_core::aabb3::is_intersect,
    };
    bvh.visit_pairs(i_node0, i_node1, &mut |i, j| {
        if let Some(t) = edge_edge_time(edge2vtx[i], edge2vtx[j], vtx2xyz0, vtx2xyz1, 1.0e-5.as_())
        {
            dbg!(t);
        }
    });
}

pub fn edge_edge_inside_branch<T>(
    edge2vtx: &[[usize; 2]],
    vtx2xyz0: &[[T; 3]],
    vtx2xyz1: &[[T; 3]],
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
        vtx2xyz0,
        vtx2xyz1,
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
    vtx2xyz0: &[[T; 3]],
    vtx2xyz1: &[[T; 3]],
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
        vtx2xyz0,
        vtx2xyz1,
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
    vtx2xyz0: &[[T; 3]],
    vtx2xyz1: &[[T; 3]],
    node2tri_btree: &[[usize; 3]],
    node2aabb: &[[T; 6]],
    epsilon: T,
) -> (Vec<[usize; 3]>, Vec<T>)
where
    T: num_traits::Float + 'static + std::fmt::Debug + std::fmt::Display,
    i64: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    assert_eq!(vtx2xyz0.len(), vtx2xyz1.len());
    assert_eq!(node2tri_btree.len(), node2aabb.len());
    let mut hits = Vec::new();
    if edge2vtx.len() >= 2 {
        let (nodes, boxes) = swept_bvh(edge2vtx, vtx2xyz0, vtx2xyz1);
        let bvh = Bvh {
            nodes: &nodes,
            boxes: &boxes,
            overlaps: del_geo_core::aabb3::is_intersect,
        };
        bvh.visit_pairs(0, 0, &mut |a, b| {
            // Match the argument order of the brute-force narrow phase.
            let (i, j) = (a.min(b), a.max(b));
            if let Some(t) = edge_edge_time(edge2vtx[i], edge2vtx[j], vtx2xyz0, vtx2xyz1, epsilon) {
                hits.push(([i, j, 0], t));
            }
        });
    }
    if !tri2vtx.is_empty() {
        let owned;
        let bvh = if node2tri_btree.is_empty() {
            owned = swept_bvh(tri2vtx, vtx2xyz0, vtx2xyz1);
            Bvh {
                nodes: &owned.0,
                boxes: &owned.1,
                overlaps: del_geo_core::aabb3::is_intersect,
            }
        } else {
            assert_eq!(node2tri_btree.len(), 2 * tri2vtx.len() - 1);
            Bvh {
                nodes: node2tri_btree,
                boxes: node2aabb,
                overlaps: del_geo_core::aabb3::is_intersect,
            }
        };
        for (v, (&p, &q)) in vtx2xyz0.iter().zip(vtx2xyz1).enumerate() {
            let query = crate::vtx2xyz::aabb3(&[p, q], T::zero());
            bvh.visit_overlaps(0, &query, &mut |i| {
                if let Some(t) = face_vertex_time(tri2vtx[i], v, vtx2xyz0, vtx2xyz1, epsilon) {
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
    nodes: &[[usize; 3]],
    elem2vtx: &[[usize; N]],
    start: &[[T; 3]],
    end: &[[T; 3]],
    split: Option<usize>,
) -> Vec<MotionBounds<T>> {
    fn fill<T: num_traits::Float>(
        i: usize,
        nodes: &[[usize; 3]],
        boxes: &mut [MotionBounds<T>],
        leaf: &impl Fn(usize) -> MotionBounds<T>,
    ) -> MotionBounds<T> {
        let [_, l, r] = nodes[i];
        boxes[i] = if r == usize::MAX {
            leaf(l)
        } else {
            let a = fill(l, nodes, boxes, leaf);
            let b = fill(r, nodes, boxes, leaf);
            MotionBounds {
                start: del_geo_core::aabb3::from_two_aabbs(&a.start, &b.start),
                end: del_geo_core::aabb3::from_two_aabbs(&a.end, &b.end),
                meshes: a.meshes | b.meshes,
            }
        };
        boxes[i]
    }

    let empty = MotionBounds {
        start: [T::zero(); 6],
        end: [T::zero(); 6],
        meshes: 0,
    };
    let mut boxes = vec![empty; nodes.len()];
    fill(0, nodes, &mut boxes, &|i| {
        let vertices = &elem2vtx[i];
        MotionBounds {
            start: crate::vtx2xyz::aabb3_indexed(vertices, start, T::zero()),
            end: crate::vtx2xyz::aabb3_indexed(vertices, end, T::zero()),
            meshes: mesh_mask(vertices[0], split),
        }
    });
    boxes
}

/// Earliest edge-edge or face-vertex contact during linear motion over `[0, 1]`.
/// Returns `None` if there is no contact, including when both primitive lists are empty.
/// For two merged meshes, pass `Some(num_vertices_of_first_mesh)` to exclude
/// self contacts. Each primitive must then belong entirely to one mesh.
/// Pass `None` to include self contacts as in [`search_bruteforce`].
pub fn first_intersection_time_with_bvh<T>(
    edge2vtx: &[[usize; 2]],
    tri2vtx: &[[usize; 3]],
    vtx2xyz0: &[[T; 3]],
    vtx2xyz1: &[[T; 3]],
    vertex_split: Option<usize>,
    epsilon: T,
) -> Option<T>
where
    T: num_traits::Float + 'static + std::fmt::Debug + std::fmt::Display,
    i64: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    assert_eq!(vtx2xyz0.len(), vtx2xyz1.len());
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
    let xyz: Vec<_> = vtx2xyz0
        .iter()
        .map(|p| p.map(|x| x.to_f32().unwrap()))
        .collect();
    if !tri2vtx.is_empty() {
        let nodes = morton_nodes(tri2vtx, &xyz);
        let boxes = motion_bounds(&nodes, tri2vtx, vtx2xyz0, vtx2xyz1, vertex_split);
        let bvh = Bvh {
            nodes: &nodes,
            boxes: &boxes,
            overlaps,
        };
        for (v, (&p, &q)) in vtx2xyz0.iter().zip(vtx2xyz1).enumerate() {
            let point = MotionBounds {
                start: [p[0], p[1], p[2], p[0], p[1], p[2]],
                end: [q[0], q[1], q[2], q[0], q[1], q[2]],
                meshes: mesh_mask(v, vertex_split),
            };
            bvh.visit_overlaps(0, &point, &mut |i| {
                record(face_vertex_time(tri2vtx[i], v, vtx2xyz0, vtx2xyz1, epsilon));
            });
            if best.get() == Some(T::zero()) {
                return best.get();
            }
        }
    }
    if edge2vtx.len() >= 2 {
        let nodes = morton_nodes(edge2vtx, &xyz);
        let boxes = motion_bounds(&nodes, edge2vtx, vtx2xyz0, vtx2xyz1, vertex_split);
        let bvh = Bvh {
            nodes: &nodes,
            boxes: &boxes,
            overlaps,
        };
        bvh.visit_pairs(0, 0, &mut |a, b| {
            let (i, j) = (a.min(b), a.max(b));
            record(edge_edge_time(
                edge2vtx[i],
                edge2vtx[j],
                vtx2xyz0,
                vtx2xyz1,
                epsilon,
            ));
        });
    }
    best.get()
}

pub fn search_bruteforce<T>(
    edge2vtx: &[[usize; 2]],
    tri2vtx: &[[usize; 3]],
    vtx2xyz0: &[[T; 3]],
    vtx2xyz1: &[[T; 3]],
    epsilon: T,
) -> (Vec<[usize; 3]>, Vec<T>)
where
    T: num_traits::Float + 'static + std::fmt::Display + std::fmt::Debug,
    i64: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    assert_eq!(vtx2xyz0.len(), vtx2xyz1.len());
    let mut pairs = Vec::new();
    let mut times = Vec::new();
    for (i, &edge) in edge2vtx.iter().enumerate() {
        for (j, &other) in edge2vtx.iter().enumerate().skip(i + 1) {
            if let Some(t) = edge_edge_time(edge, other, vtx2xyz0, vtx2xyz1, epsilon) {
                pairs.push([i, j, 0]);
                times.push(t);
            }
        }
    }
    for (i, &tri) in tri2vtx.iter().enumerate() {
        for v in 0..vtx2xyz0.len() {
            if let Some(t) = face_vertex_time(tri, v, vtx2xyz0, vtx2xyz1, epsilon) {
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
    let start = [
        [-1.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, -1.0, 2.0],
        [0.0, 1.0, 1.0],
    ];
    // The triangle passes vertex 4 at t=1/2 and crosses edge (3, 4) at t=3/4.
    let mut end = start;
    for p in &mut end[..3] {
        p[2] += 2.0;
    }
    let (nodes, boxes) = swept_bvh(&tri2vtx, &start, &end);
    let hits = search_with_bvh(&edge2vtx, &tri2vtx, &start, &end, &nodes, &boxes);
    assert_eq!(
        hits,
        search_bruteforce(&edge2vtx, &tri2vtx, &start, &end, 1.0e-5)
    );
    assert_eq!(hits.0, [[0, 1, 0], [0, 4, 1]]);
    assert_eq!(hits.1, [0.75, 0.5]);
    assert_eq!(
        first_intersection_time_with_bvh(&edge2vtx, &tri2vtx, &start, &end, None, 1.0e-5),
        Some(0.5)
    );
    assert_eq!(
        first_intersection_time_with_bvh(&edge2vtx, &[], &start, &end, None, 1.0e-5),
        Some(0.75)
    );

    let stationary = search_with_bvh(&edge2vtx, &tri2vtx, &start, &start, &[], &[]);
    assert!(stationary.0.is_empty() && stationary.1.is_empty());
    assert_eq!(
        first_intersection_time_with_bvh(&edge2vtx, &tri2vtx, &start, &start, None, 1.0e-5),
        None
    );

    // Lower the outside vertex. The edge now crosses before the face-vertex hit.
    let mut start = start;
    start[3][2] = 0.0;
    end[3][2] = 0.0;
    let hits = search_bruteforce(&edge2vtx, &tri2vtx, &start, &end, 1.0e-5);
    assert_eq!(hits.1, [0.25, 0.5]);
    assert_eq!(
        first_intersection_time_with_bvh(&edge2vtx, &tri2vtx, &start, &end, Some(3), 1.0e-5),
        Some(0.25)
    );
}

#[test]
fn test_ccd_pruning_and_endpoint_contacts() {
    let tri2vtx = [[0, 1, 2]];
    let start = [
        [0.0f64, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.25, 0.25, 0.0],
        [0.25, 0.25, 1.0],
    ];
    let mut end = start;
    end[3][2] = -1.0;
    end[4][2] = 0.0;

    // Vertex 3 touches at t=0 but belongs to the same mesh as the face.
    let first =
        |split| first_intersection_time_with_bvh(&[], &tri2vtx, &start, &end, split, 1.0e-12);
    assert_eq!(first(None), Some(0.0));
    assert_eq!(first(Some(4)), Some(1.0));

    let leaf = [[usize::MAX, 0, usize::MAX]];
    let face = motion_bounds(&leaf, &tri2vtx, &start, &end, Some(4))[0];
    let point = motion_bounds(&leaf, &[[4]], &start, &end, Some(4))[0];
    assert!(face.may_overlap_by(&point, 1.0));
    assert!(!face.may_overlap_by(&point, 0.75));
}

#[test]
fn test_ccd_bunny_1k_torus() {
    use del_geo_core::vec3::Vec3;

    let gap = 0.8;
    let (tri2vtx, vtx2xyz0, num_bunny_vtx) = {
        let (mut tri2vtx, mut xyz) = crate::io_wavefront_obj::load_tri_mesh::<_, usize, f64>(
            "../asset/bunny_1k.obj",
            Some(1.0),
        )
        .unwrap();
        let (torus_tri, torus_xyz) =
            crate::trimesh3_primitive::torus_zup::<usize, f64>(0.5, 0.2, 16, 10);

        // Ten minor divisions give the torus a flat top band. Place the bunny's
        // lowest vertex over its interior so the initial gap predicts first contact.
        let bottom = xyz.iter().min_by(|a, b| a[2].total_cmp(&b[2])).unwrap();
        let top_z = crate::vtx2xyz::aabb3(&torus_xyz, 0.0)[5];
        let shift = [0.1, 0.5, top_z + gap].sub(bottom);
        for p in &mut xyz {
            *p = p.add(&shift);
        }
        let num_bunny_vtx = xyz.len();
        crate::uniform_mesh::merge(&mut tri2vtx, &mut xyz, &torus_tri, &torus_xyz);
        (tri2vtx, xyz, num_bunny_vtx)
    };

    // Linear motion over t in [0, 1].
    let (vtx2xyz1, expected) = {
        let bunny_velocity = [0.0, 0.0, -1.5];
        let torus_velocity = [0.0, 0.0, 0.5];
        let mut xyz = vtx2xyz0.clone();
        let (bunny, torus) = xyz.split_at_mut(num_bunny_vtx);
        for p in bunny {
            *p = p.add(&bunny_velocity);
        }
        for p in torus {
            *p = p.add(&torus_velocity);
        }
        let expected = gap / (torus_velocity[2] - bunny_velocity[2]);
        (xyz, expected)
    };

    let edge2vtx = crate::edge2vtx::from_triangle_mesh(&tri2vtx, vtx2xyz0.len());
    let epsilon = 1.0e-12;
    let start = std::time::Instant::now();
    let toi = first_intersection_time_with_bvh(
        &edge2vtx,
        &tri2vtx,
        &vtx2xyz0,
        &vtx2xyz1,
        Some(num_bunny_vtx),
        epsilon,
    )
    .expect("the bunny should hit the torus");
    println!(
        "first contact BVH including construction: {:?}",
        start.elapsed()
    );
    let start = std::time::Instant::now();
    let (pairs, times) =
        search_with_bvh_and_epsilon(&edge2vtx, &tri2vtx, &vtx2xyz0, &vtx2xyz1, &[], &[], epsilon);
    println!("BVH including construction: {:?}", start.elapsed());
    {
        let start = std::time::Instant::now();
        let (reference_pairs, reference_times) =
            search_bruteforce(&edge2vtx, &tri2vtx, &vtx2xyz0, &vtx2xyz1, epsilon);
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

    let vtx2xyz_contact: Vec<_> = vtx2xyz0
        .iter()
        .zip(&vtx2xyz1)
        .map(|(p0, p1)| p0.add(&p1.sub(p0).scale(toi)))
        .collect();
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    crate::io_wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join("ccd_bunny_1k_torus.obj"),
        &tri2vtx,
        &vtx2xyz_contact,
    )
    .unwrap();
}
