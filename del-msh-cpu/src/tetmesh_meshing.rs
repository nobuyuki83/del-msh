//! 3D tetrahedral mesh with dynamic topology change for meshing
//!
//! This is based on `dtet_v3` in delfem2, but the insertion of a point is rewritten such that
//! it works for degenerate points (e.g., points on a grid or on a sphere), using the exact signs by
//! [`del_geo_core::tet::orientation`] and [`del_geo_core::tet::insphere`].
//!
//! The quality of the mesh can be improved by the flips of the faces and the edges
//! ([`reconnect`], [`find_face_flip`], [`find_edge_flip`]) and by moving the vertices
//! ([`smooth_vertices`]). [`reconnect_and_smooth`] does the both.
//! [`collapse_reconnect_and_smooth`] also removes the vertices that make short edges
//! ([`collapse_short_edges`]).
//!
//! The topology is stored in three arrays:
//! * `tet2vtx` - vertex indices of each tetrahedron, whose volume is positive
//! * `tet2tet` - index of the tetrahedron adjacent at the face opposite to each node
//!   (`usize::MAX` on the boundary)
//! * `vtx2tet` - index of one of the tetrahedra around each vertex (`usize::MAX` if unreferenced)

use del_geo_core::tet::IDX2NODE;
use std::collections::HashMap;

pub(crate) fn to_f64<T: num_traits::Float>(p: &[T; 3]) -> [f64; 3] {
    p.map(|v| v.to_f64().unwrap())
}

/// vertices of the face opposite to a node. The normal is outward
pub(crate) fn face2vtx(node2vtx: &[usize; 4], i_face: usize) -> [usize; 3] {
    std::array::from_fn(|i| node2vtx[IDX2NODE[i_face * 3 + i]])
}

/// Sign of the volume of the tetrahedron made by a point and a face.
/// This is positive if the point is on the inner side of the face
fn side_of_face<T: num_traits::Float>(
    p: &[f64; 3],
    i_tet: usize,
    i_face: usize,
    tet2vtx: &[[usize; 4]],
    vtx2xyz: &[[T; 3]],
) -> i32 {
    let [q0, q1, q2] = face2vtx(&tet2vtx[i_tet], i_face).map(|i| to_f64(&vtx2xyz[i]));
    del_geo_core::tet::orientation(p, &q0, &q1, &q2)
}

/// Make a large tetrahedron that surrounds input 3D points
///
/// The four vertices of the tetrahedron are appended to `vtx2xyz`.
///
/// # Returns
/// `(tet2vtx, tet2tet, vtx2tet)`
#[allow(clippy::type_complexity)]
pub fn make_super_tetrahedron<T>(
    vtx2xyz: &mut Vec<[T; 3]>,
    min_xyz: &[T; 3],
    max_xyz: &[T; 3],
) -> (Vec<[usize; 4]>, Vec<[usize; 4]>, Vec<usize>)
where
    T: num_traits::Float,
{
    let half = T::from(0.5).unwrap();
    let center: [T; 3] = std::array::from_fn(|i| (min_xyz[i] + max_xyz[i]) * half);
    let size = (0..3).fold(T::zero(), |s, i| s.max(max_xyz[i] - min_xyz[i]));
    let size = if size > T::zero() { size } else { T::one() };
    // The boundary of the triangulation gets closer to the convex hull as this is larger
    let len = size * T::from(1000).unwrap();
    let num_vtx = vtx2xyz.len();
    for sign in [[-1, 1, -1], [1, -1, -1], [1, 1, 1], [-1, -1, 1]] {
        vtx2xyz.push(std::array::from_fn(|i| {
            center[i] + len * T::from(sign[i]).unwrap()
        }));
    }
    let mut vtx2tet = vec![usize::MAX; num_vtx];
    vtx2tet.resize(num_vtx + 4, 0);
    let tet2vtx = vec![std::array::from_fn(|i| num_vtx + i)];
    (tet2vtx, vec![[usize::MAX; 4]], vtx2tet)
}

/// Find a tetrahedron that includes a point, by walking from the tetrahedron `i_tet_start`
///
/// The point may be on the boundary of the returned tetrahedron.
/// `None` if the point is outside the mesh.
pub fn find_tet_including_point<T>(
    p: &[T; 3],
    i_tet_start: usize,
    tet2vtx: &[[usize; 4]],
    tet2tet: &[[usize; 4]],
    vtx2xyz: &[[T; 3]],
) -> Option<usize>
where
    T: num_traits::Float,
{
    let p = to_f64(p);
    let is_out =
        |i_tet: usize, i_face: usize| side_of_face(&p, i_tet, i_face, tet2vtx, vtx2xyz) < 0;
    let mut i_tet = i_tet_start;
    for i_step in 0..tet2vtx.len() {
        // change the order of the faces at each step to avoid walking in a loop
        let Some(i_face) = (0..4).map(|i| (i + i_step) % 4).find(|&i| is_out(i_tet, i)) else {
            return Some(i_tet);
        };
        i_tet = tet2tet[i_tet][i_face];
        if i_tet == usize::MAX {
            break; // the mesh may not be convex
        }
    }
    (0..tet2vtx.len()).find(|&i_tet| (0..4).all(|i_face| !is_out(i_tet, i_face)))
}

/// Tetrahedra whose circumsphere includes a point
///
/// As the mesh is Delaunay and the signs are exact, they are connected, and all the faces on the
/// boundary of this cavity are visible from the point. So the cavity can be filled by connecting
/// the point to the faces.
///
/// # Returns
/// * tetrahedra in the cavity
/// * boundary faces of the cavity as the pairs of a tetrahedron in the cavity and its face
fn find_cavity<T>(
    p: &[f64; 3],
    i_tet_in: usize,
    tet2vtx: &[[usize; 4]],
    tet2tet: &[[usize; 4]],
    vtx2xyz: &[[T; 3]],
) -> (Vec<usize>, Vec<(usize, usize)>)
where
    T: num_traits::Float,
{
    let mut tet2is_inside = HashMap::from([(i_tet_in, true), (usize::MAX, false)]);
    let mut cavity = vec![i_tet_in];
    let mut faces = vec![];
    let mut i_cavity = 0;
    while i_cavity < cavity.len() {
        let i_tet = cavity[i_cavity];
        i_cavity += 1;
        for (i_face, &j_tet) in tet2tet[i_tet].iter().enumerate() {
            let is_inside = *tet2is_inside.entry(j_tet).or_insert_with(|| {
                let [q0, q1, q2, q3] = tet2vtx[j_tet].map(|i| to_f64(&vtx2xyz[i]));
                let is_inside = del_geo_core::tet::insphere(&q0, &q1, &q2, &q3, p) > 0;
                if is_inside {
                    cavity.push(j_tet);
                }
                is_inside
            });
            if !is_inside {
                faces.push((i_tet, i_face));
            }
        }
    }
    (cavity, faces)
}

/// Insert a vertex to a mesh while keeping the Delaunay condition (Bowyer-Watson algorithm)
///
/// * `i_vtx` - index of the inserted vertex, which is not referenced by the mesh
/// * `i_tet_in` - tetrahedron including the vertex (see [`find_tet_including_point`])
///
/// The mesh must satisfy the Delaunay condition. The volumes of the new tetrahedra are positive
/// even if many points are on a plane or on a sphere, because the signs are computed exactly.
/// The indices of the tetrahedra change, but they are always contiguous.
///
/// # Returns
/// `false` if the vertex is not inserted, where the mesh is unchanged. This happens if the vertex
/// is at the same position as another vertex, or if it is on the boundary of the mesh.
pub fn add_point_delaunay<T>(
    i_vtx: usize,
    i_tet_in: usize,
    tet2vtx: &mut Vec<[usize; 4]>,
    tet2tet: &mut Vec<[usize; 4]>,
    vtx2tet: &mut [usize],
    vtx2xyz: &[[T; 3]],
) -> bool
where
    T: num_traits::Float,
{
    assert_eq!(vtx2tet.len(), vtx2xyz.len());
    assert_eq!(vtx2tet[i_vtx], usize::MAX);
    let p = to_f64(&vtx2xyz[i_vtx]);
    if tet2vtx[i_tet_in]
        .iter()
        .any(|&j_vtx| to_f64(&vtx2xyz[j_vtx]) == p)
    {
        return false;
    }
    let (cavity, faces) = find_cavity(&p, i_tet_in, tet2vtx, tet2tet, vtx2xyz);
    // the other faces are visible
    if faces.iter().any(|&(i_tet, i_face)| {
        tet2tet[i_tet][i_face] == usize::MAX
            && side_of_face(&p, i_tet, i_face, tet2vtx, vtx2xyz) <= 0
    }) {
        return false;
    }
    let new2vtx: Vec<[usize; 4]> = faces
        .iter()
        .map(|&(i_tet, i_face)| {
            let [i0, i1, i2] = face2vtx(&tet2vtx[i_tet], i_face);
            [i_vtx, i0, i1, i2]
        })
        .collect();
    crate::tetmesh::replace_tets(&cavity, &new2vtx, tet2vtx, tet2tet, vtx2tet);
    true
}

/// Delaunay tetrahedralization of 3D points
///
/// All the tetrahedra have positive volume. If points are at the same position, only one of them
/// is used. The result is empty if all the points are on a plane.
///
/// The Delaunay condition is satisfied exactly. If more than four points are on a sphere, one of the
/// possible tetrahedralizations is chosen.
///
/// The points are inserted in a large but finite tetrahedron, so a very flat tetrahedron on the
/// boundary of the convex hull may be missing.
///
/// # Returns
/// `tet2vtx`
pub fn delaunay<T>(vtx2xyz: &[[T; 3]]) -> Vec<[usize; 4]>
where
    T: num_traits::Float,
{
    if vtx2xyz.is_empty() {
        return vec![];
    }
    let num_vtx = vtx2xyz.len();
    let (mut tet2vtx, _, _) = delaunay_with_super_tetrahedron(&mut vtx2xyz.to_vec());
    tet2vtx.retain(|node2vtx| node2vtx.iter().all(|&i_vtx| i_vtx < num_vtx));
    tet2vtx
}

/// Delaunay tetrahedralization that includes the vertices of the super tetrahedron
///
/// The four vertices are appended to `vtx2xyz`, which must not be empty. If points are at the same
/// position, only one of them is referenced.
///
/// # Returns
/// `(tet2vtx, tet2tet, vtx2tet)`
#[allow(clippy::type_complexity)]
pub(crate) fn delaunay_with_super_tetrahedron<T>(
    vtx2xyz: &mut Vec<[T; 3]>,
) -> (Vec<[usize; 4]>, Vec<[usize; 4]>, Vec<usize>)
where
    T: num_traits::Float,
{
    use rand::{seq::SliceRandom, SeedableRng};
    let num_vtx = vtx2xyz.len();
    assert!(vtx2xyz.as_flattened().iter().all(|v| v.is_finite()));
    let (mut min_xyz, mut max_xyz) = (vtx2xyz[0], vtx2xyz[0]);
    for p in vtx2xyz.iter() {
        for i in 0..3 {
            min_xyz[i] = min_xyz[i].min(p[i]);
            max_xyz[i] = max_xyz[i].max(p[i]);
        }
    }
    let (mut tet2vtx, mut tet2tet, mut vtx2tet) =
        make_super_tetrahedron(vtx2xyz, &min_xyz, &max_xyz);
    // The cavities are large if the points are inserted in a regular order (e.g., on a grid)
    let mut order: Vec<usize> = (0..num_vtx).collect();
    order.shuffle(&mut rand::rngs::StdRng::seed_from_u64(0));
    let mut i_tet = 0;
    for i_vtx in order {
        let p = &vtx2xyz[i_vtx];
        i_tet = find_tet_including_point(p, i_tet, &tet2vtx, &tet2tet, vtx2xyz)
            .expect("the super tetrahedron includes all the points");
        if add_point_delaunay(
            i_vtx,
            i_tet,
            &mut tet2vtx,
            &mut tet2tet,
            &mut vtx2tet,
            vtx2xyz,
        ) {
            i_tet = vtx2tet[i_vtx];
        }
    }
    (tet2vtx, tet2tet, vtx2tet)
}

/// Candidate of the change of the topology (flip or edge collapse), which replaces tetrahedra with
/// others that fill the same region
///
/// Compare `cost_old` and `cost_new` to decide whether to [`Replacement::apply`] it.
pub struct Replacement {
    /// tetrahedra to be removed
    pub tets: Vec<usize>,
    /// vertices of the new tetrahedra, whose volumes are positive
    pub new2vtx: Vec<[usize; 4]>,
    /// the largest cost of the tetrahedra before the change
    pub cost_old: f64,
    /// the largest cost of the tetrahedra after the change
    pub cost_new: f64,
}

impl Replacement {
    /// Change the mesh. This must be called before the mesh is changed by the others.
    ///
    /// # Returns
    /// indices of the new tetrahedra (see [`crate::tetmesh::replace_tets`])
    pub fn apply(
        &self,
        tet2vtx: &mut Vec<[usize; 4]>,
        tet2tet: &mut Vec<[usize; 4]>,
        vtx2tet: &mut [usize],
    ) -> Vec<usize> {
        crate::tetmesh::replace_tets(&self.tets, &self.new2vtx, tet2vtx, tet2tet, vtx2tet)
    }
}

/// the largest cost of tetrahedra. `None` if there is one whose volume is not positive
fn max_cost<T, F>(tets: &[[usize; 4]], vtx2xyz: &[[T; 3]], cost: &F) -> Option<f64>
where
    T: num_traits::Float,
    F: Fn(&[[f64; 3]; 4]) -> f64,
{
    tets.iter().try_fold(f64::NEG_INFINITY, |max, node2vtx| {
        let q = node2vtx.map(|i_vtx| to_f64(&vtx2xyz[i_vtx]));
        let is_positive = del_geo_core::tet::orientation(&q[0], &q[1], &q[2], &q[3]) > 0;
        is_positive.then(|| max.max(cost(&q)))
    })
}

/// Flip that replaces two tetrahedra sharing a face with three sharing an edge (2-3 flip)
///
/// * `i_face` - face of the tetrahedron `i_tet`, which is opposite to the `i_face`-th node
/// * `cost` - badness of a tetrahedron with positive volume
///
/// This corresponds to `FaceSwapTet` and `GetFaceSwapCrt` in delfem2.
///
/// # Returns
/// `None` if the face is on the boundary, or the union of the two tetrahedra is not strictly convex
pub fn find_face_flip<T, F>(
    i_tet: usize,
    i_face: usize,
    tet2vtx: &[[usize; 4]],
    tet2tet: &[[usize; 4]],
    vtx2xyz: &[[T; 3]],
    cost: F,
) -> Option<Replacement>
where
    T: num_traits::Float,
    F: Fn(&[[f64; 3]; 4]) -> f64,
{
    let j_tet = tet2tet[i_tet][i_face];
    if j_tet == usize::MAX {
        return None;
    }
    let j_face = tet2tet[j_tet].iter().position(|&k| k == i_tet).unwrap();
    let (iv, jv) = (tet2vtx[i_tet][i_face], tet2vtx[j_tet][j_face]);
    let [k0, k1, k2] = face2vtx(&tet2vtx[i_tet], i_face);
    let new2vtx = vec![[iv, jv, k0, k1], [iv, jv, k1, k2], [iv, jv, k2, k0]];
    Some(Replacement {
        cost_new: max_cost(&new2vtx, vtx2xyz, &cost)?,
        cost_old: max_cost(&[tet2vtx[i_tet], tet2vtx[j_tet]], vtx2xyz, &cost)?,
        tets: vec![i_tet, j_tet],
        new2vtx,
    })
}

/// Triangulation of a polygon with the smallest cost (Klincsek's dynamic programming)
///
/// * `num` - number of the vertices of the polygon
/// * `zero` - cost of an empty set of triangles
/// * `merge` - cost of the union of two sets of triangles (e.g., maximum or sum)
/// * `cost` - cost of the triangle `(i, j, k)` where `i < j < k`. `None` if it cannot be used
///
/// # Returns
/// cost and the triangles. `None` if the polygon cannot be triangulated
pub(crate) fn triangulate_polygon(
    num: usize,
    zero: f64,
    merge: impl Fn(f64, f64) -> f64,
    cost: impl Fn(usize, usize, usize) -> Option<f64>,
) -> Option<(f64, Vec<[usize; 3]>)> {
    // `best[i][k]` is the smallest cost of the part of the polygon from `i` to `k`, and the vertex
    // `j` of its triangle `(i, j, k)`. This is `None` if the part cannot be triangulated
    let mut best = vec![vec![None; num]; num];
    for i in 0..num - 1 {
        best[i][i + 1] = Some((zero, usize::MAX));
    }
    for len in 2..num {
        for i in 0..num - len {
            let k = i + len;
            best[i][k] = (i + 1..k)
                .filter_map(|j| {
                    let (cost0, _) = best[i][j]?;
                    let (cost1, _) = best[j][k]?;
                    Some((merge(merge(cost0, cost1), cost(i, j, k)?), j))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
        }
    }
    let (cost_min, _) = best[0][num - 1]?;
    let mut triangles = Vec::with_capacity(num - 2);
    let mut stack = vec![(0, num - 1)];
    while let Some((i, k)) = stack.pop() {
        if k == i + 1 {
            continue;
        }
        let (_, j) = best[i][k].unwrap();
        triangles.push([i, j, k]);
        stack.extend([(i, j), (j, k)]);
    }
    Some((cost_min, triangles))
}

/// Flip that removes an edge by replacing the `n` tetrahedra around it with `2 * (n - 2)`
/// (e.g., 3-2 flip and 4-4 flip)
///
/// * `i_node`, `j_node` - the edge is between these nodes of the tetrahedron `i_tet`
/// * `cost` - badness of a tetrahedron with positive volume
///
/// The polygon around the edge is triangulated, and its triangles are connected to the both ends of
/// the edge. Among all the triangulations, the one with the smallest `cost_new` is chosen by the
/// dynamic programming (Klincsek, "Minimal triangulations of polygonal domains", 1980).
///
/// This corresponds to `EdgeSwapTet` and `GetEdgeSwapPtnCrt` in delfem2, which are for `n <= 5`.
///
/// # Returns
/// `None` if the edge is on the boundary or if it cannot be removed
pub fn find_edge_flip<T, F>(
    i_tet: usize,
    i_node: usize,
    j_node: usize,
    tet2vtx: &[[usize; 4]],
    tet2tet: &[[usize; 4]],
    vtx2xyz: &[[T; 3]],
    cost: F,
) -> Option<Replacement>
where
    T: num_traits::Float,
    F: Fn(&[[f64; 3]; 4]) -> f64,
{
    let ring = crate::tetmesh::edge_ring(i_tet, i_node, j_node, tet2vtx, tet2tet)?;
    let num = ring.vtxs.len();
    // the two tetrahedra made from a triangle of the polygon
    let tets_of_triangle = |i: usize, j: usize, k: usize| {
        let [i, j, k] = [i, j, k].map(|i| ring.vtxs[i]);
        [[ring.edge2vtx[0], i, j, k], [ring.edge2vtx[1], k, j, i]]
    };
    let (cost_new, triangles) =
        triangulate_polygon(num, f64::NEG_INFINITY, f64::max, |i, j, k| {
            max_cost(&tets_of_triangle(i, j, k), vtx2xyz, &cost)
        })?;
    let new2vtx = triangles
        .into_iter()
        .flat_map(|[i, j, k]| tets_of_triangle(i, j, k))
        .collect();
    let old2vtx: Vec<[usize; 4]> = ring.tets.iter().map(|&i_tet| tet2vtx[i_tet]).collect();
    Some(Replacement {
        cost_old: max_cost(&old2vtx, vtx2xyz, &cost)?,
        cost_new,
        tets: ring.tets,
        new2vtx,
    })
}

/// Edge collapse that merges a vertex into another vertex, whose position does not change
///
/// * `i_node` - node of the tetrahedron `i_tet` for the vertex to be removed
/// * `j_node` - node of the tetrahedron `i_tet` for the vertex that it is merged into
/// * `cost` - badness of a tetrahedron with positive volume
///
/// After this is applied, the removed vertex is unreferenced (`usize::MAX` in `vtx2tet`).
/// This corresponds to `EdgeDel` and `GetEdgeDelCrt` in delfem2.
///
/// # Returns
/// `None` if the removed vertex is on the boundary, or if a tetrahedron is inverted
pub fn find_edge_collapse<T, F>(
    i_tet: usize,
    i_node: usize,
    j_node: usize,
    tet2vtx: &[[usize; 4]],
    tet2tet: &[[usize; 4]],
    vtx2xyz: &[[T; 3]],
    cost: F,
) -> Option<Replacement>
where
    T: num_traits::Float,
    F: Fn(&[[f64; 3]; 4]) -> f64,
{
    assert_ne!(i_node, j_node);
    let (i_vtx, j_vtx) = (tet2vtx[i_tet][i_node], tet2vtx[i_tet][j_node]);
    // tetrahedra around the removed vertex
    let mut tets = vec![i_tet];
    let mut is_visited = std::collections::HashSet::from([i_tet]);
    let mut i_tets = 0;
    while i_tets < tets.len() {
        let k_tet = tets[i_tets];
        i_tets += 1;
        for k_node in (0..4).filter(|&k_node| tet2vtx[k_tet][k_node] != i_vtx) {
            let l_tet = tet2tet[k_tet][k_node];
            if l_tet == usize::MAX {
                return None;
            }
            if is_visited.insert(l_tet) {
                tets.push(l_tet);
            }
        }
    }
    let old2vtx: Vec<[usize; 4]> = tets.iter().map(|&i_tet| tet2vtx[i_tet]).collect();
    let new2vtx: Vec<[usize; 4]> = old2vtx
        .iter()
        .filter(|node2vtx| !node2vtx.contains(&j_vtx))
        .map(|node2vtx| node2vtx.map(|k_vtx| if k_vtx == i_vtx { j_vtx } else { k_vtx }))
        .collect();
    Some(Replacement {
        cost_new: max_cost(&new2vtx, vtx2xyz, &cost)?,
        cost_old: max_cost(&old2vtx, vtx2xyz, &cost)?,
        tets,
        new2vtx,
    })
}

/// Tetrahedron to be improved in [`improve_from_worst`]
struct BadTet {
    cost: f64,
    i_tet: usize,
    /// to ignore this if the tetrahedron is already replaced
    node2vtx: [usize; 4],
}

/// The worst tetrahedron is the largest. The order of the others is for the reproducibility
impl Ord for BadTet {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.cost
            .total_cmp(&other.cost)
            .then_with(|| self.node2vtx.cmp(&other.node2vtx))
    }
}

impl PartialOrd for BadTet {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for BadTet {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for BadTet {}

/// Change the topology around the tetrahedra whose cost is larger than `cost_target`, from the worst one
///
/// * `find` - find the change for a tetrahedron from `(i_tet, tet2vtx, tet2tet)`, where `cost_new`
///   must be smaller than `cost_old`
///
/// # Returns
/// number of the changes
fn improve_from_worst<T, F, G>(
    tet2vtx: &mut Vec<[usize; 4]>,
    tet2tet: &mut Vec<[usize; 4]>,
    vtx2tet: &mut [usize],
    vtx2xyz: &[[T; 3]],
    cost: F,
    cost_target: f64,
    find: G,
) -> usize
where
    T: num_traits::Float,
    F: Fn(&[[f64; 3]; 4]) -> f64,
    G: Fn(usize, &[[usize; 4]], &[[usize; 4]]) -> Option<Replacement>,
{
    let bad_tet = |i_tet: usize, tet2vtx: &[[usize; 4]]| {
        let node2vtx = tet2vtx[i_tet];
        let cost = cost(&node2vtx.map(|i_vtx| to_f64(&vtx2xyz[i_vtx])));
        (cost > cost_target).then_some(BadTet {
            cost,
            i_tet,
            node2vtx,
        })
    };
    let mut queue: std::collections::BinaryHeap<BadTet> = (0..tet2vtx.len())
        .filter_map(|i_tet| bad_tet(i_tet, tet2vtx))
        .collect();
    let mut num_replaced = 0;
    // This terminates because the list of the costs in the descending order always decreases in the
    // lexicographic order
    while let Some(BadTet {
        i_tet, node2vtx, ..
    }) = queue.pop()
    {
        if tet2vtx.get(i_tet) != Some(&node2vtx) {
            continue;
        }
        let Some(replacement) = find(i_tet, tet2vtx, tet2tet) else {
            continue;
        };
        let num_tet = tet2vtx.len();
        let new2tet = replacement.apply(tet2vtx, tet2tet, vtx2tet);
        num_replaced += 1;
        // The candidates of the tetrahedra sharing an edge with the new ones can be different now.
        // The edges on the boundary are not flipped
        let mut changed = new2tet.clone();
        for &i_tet in &new2tet {
            for [i, j] in del_geo_core::tet::EDGE2NODE {
                if let Some(ring) = crate::tetmesh::edge_ring(i_tet, i, j, tet2vtx, tet2tet) {
                    changed.extend(ring.tets);
                }
            }
            changed.extend(tet2tet[i_tet]);
        }
        // the last tetrahedra may be moved to the indices of the removed ones
        if tet2vtx.len() < num_tet {
            changed.extend(
                replacement
                    .tets
                    .iter()
                    .filter(|&&i_tet| i_tet < tet2vtx.len()),
            );
        }
        changed.retain(|&i_tet| i_tet != usize::MAX);
        changed.sort_unstable();
        changed.dedup();
        queue.extend(changed.iter().filter_map(|&i_tet| bad_tet(i_tet, tet2vtx)));
    }
    num_replaced
}

/// Improve the quality of a mesh by the flips, without moving the vertices
///
/// The tetrahedra whose cost is larger than `cost_target` are improved from the worst one. Among the
/// flips of its 4 faces and 6 edges that reduce the largest cost of the tetrahedra they replace,
/// the one with the smallest `cost_new` is chosen. This stops when there is no such flip.
///
/// * `cost` - badness of a tetrahedron with positive volume
///   (e.g., [`del_geo_core::tet::longest_edge_over_inradius`], for which 15 is used in delfem2)
///
/// The result is a local optimum, where many bad tetrahedra can remain: flips alone cannot improve the
/// ones that have a very short edge, the ones on the boundary (the boundary does not change), and the
/// ones whose flips make another bad tetrahedron. See [`reconnect_and_smooth`] to improve them.
///
/// This is based on `Reconnect` in delfem2, where the candidates were limited by the type of the
/// bad tetrahedron (`ReconnectCap` and `ReconnectSliver`).
///
/// # Returns
/// number of the flips
pub fn reconnect<T, F>(
    tet2vtx: &mut Vec<[usize; 4]>,
    tet2tet: &mut Vec<[usize; 4]>,
    vtx2tet: &mut [usize],
    vtx2xyz: &[[T; 3]],
    cost: F,
    cost_target: f64,
) -> usize
where
    T: num_traits::Float,
    F: Fn(&[[f64; 3]; 4]) -> f64,
{
    let find = |i_tet: usize, tet2vtx: &[[usize; 4]], tet2tet: &[[usize; 4]]| {
        let face_flips =
            (0..4).filter_map(|i| find_face_flip(i_tet, i, tet2vtx, tet2tet, vtx2xyz, &cost));
        let edge_flips = del_geo_core::tet::EDGE2NODE
            .iter()
            .filter_map(|&[i, j]| find_edge_flip(i_tet, i, j, tet2vtx, tet2tet, vtx2xyz, &cost));
        best_replacement(face_flips.chain(edge_flips))
    };
    improve_from_worst(tet2vtx, tet2tet, vtx2tet, vtx2xyz, &cost, cost_target, find)
}

/// the one with the smallest `cost_new` among those that reduce the cost
fn best_replacement(candidates: impl Iterator<Item = Replacement>) -> Option<Replacement> {
    candidates
        .filter(|r| r.cost_new < r.cost_old)
        .min_by(|a, b| a.cost_new.total_cmp(&b.cost_new))
}

/// Improve the quality of a mesh by collapsing the short edges
///
/// The shortest edge of a tetrahedron whose cost is larger than `cost_target` is collapsed, if it is
/// shorter than one third of the longest edge, and if the collapse reduces the largest cost of
/// the tetrahedra around the removed vertex. Such a tetrahedron is difficult to improve by the flips.
///
/// The vertices on the boundary are not removed. The removed vertices remain in `vtx2xyz` as
/// unreferenced vertices (`usize::MAX` in `vtx2tet`).
///
/// * `cost` - badness of a tetrahedron with positive volume (see [`reconnect`])
///
/// # Returns
/// number of the removed vertices
pub fn collapse_short_edges<T, F>(
    tet2vtx: &mut Vec<[usize; 4]>,
    tet2tet: &mut Vec<[usize; 4]>,
    vtx2tet: &mut [usize],
    vtx2xyz: &[[T; 3]],
    cost: F,
    cost_target: f64,
) -> usize
where
    T: num_traits::Float,
    F: Fn(&[[f64; 3]; 4]) -> f64,
{
    use del_geo_core::tet::EDGE2NODE;
    use del_geo_core::vec3::Vec3;
    let find = |i_tet: usize, tet2vtx: &[[usize; 4]], tet2tet: &[[usize; 4]]| {
        let q = tet2vtx[i_tet].map(|i_vtx| to_f64(&vtx2xyz[i_vtx]));
        let lens = EDGE2NODE.map(|[i, j]| q[i].sub(&q[j]).norm());
        let i_edge = (0..6).min_by(|&i, &j| lens[i].total_cmp(&lens[j]))?;
        // the same ratio as `TetType_Sugi` in delfem2
        if lens[i_edge] * 3. >= lens.iter().fold(0., |a: f64, &b| a.max(b)) {
            return None;
        }
        let [i, j] = EDGE2NODE[i_edge];
        let candidates = [(i, j), (j, i)]
            .into_iter()
            .filter_map(|(i, j)| find_edge_collapse(i_tet, i, j, tet2vtx, tet2tet, vtx2xyz, &cost));
        best_replacement(candidates)
    };
    improve_from_worst(tet2vtx, tet2tet, vtx2tet, vtx2xyz, &cost, cost_target, find)
}

/// Improve the quality of a mesh by moving the vertices, without changing the topology
///
/// Each vertex is moved at most once along the line to the average of the adjacent vertices, to the
/// position where the sum of the costs of the tetrahedra around it is the smallest among several
/// candidates. It does not move if the sum does not decrease, so the tetrahedra are never inverted.
///
/// The sum is used instead of the largest cost, because the latter allows many tetrahedra to get worse
/// for a small improvement of the worst one.
///
/// The vertices on the boundary do not move.
///
/// * `cost` - badness of a tetrahedron with positive volume (see [`reconnect`])
///
/// # Returns
/// number of the vertices that are moved
pub fn smooth_vertices<T, F>(
    tet2vtx: &[[usize; 4]],
    tet2tet: &[[usize; 4]],
    vtx2xyz: &mut [[T; 3]],
    cost: F,
) -> usize
where
    T: num_traits::Float,
    F: Fn(&[[f64; 3]; 4]) -> f64,
{
    use del_geo_core::vec3::Vec3;
    let mut vtx2is_fixed = vec![false; vtx2xyz.len()];
    for (node2vtx, node2tet) in tet2vtx.iter().zip(tet2tet) {
        for i_face in (0..4).filter(|&i_face| node2tet[i_face] == usize::MAX) {
            for i_vtx in face2vtx(node2vtx, i_face) {
                vtx2is_fixed[i_vtx] = true;
            }
        }
    }
    let (vtx2idx_offset, idx2tet) = crate::vtx2elem::from_uniform_mesh(tet2vtx, vtx2xyz.len());
    let mut num_moved = 0;
    for i_vtx in 0..vtx2xyz.len() {
        let tets = &idx2tet[vtx2idx_offset[i_vtx]..vtx2idx_offset[i_vtx + 1]];
        if vtx2is_fixed[i_vtx] || tets.is_empty() {
            continue;
        }
        // faces opposite to the vertex
        let faces: Vec<[[f64; 3]; 3]> = tets
            .iter()
            .map(|&i_tet| {
                let node2vtx = &tet2vtx[i_tet];
                let i_node = node2vtx.iter().position(|&i| i == i_vtx).unwrap();
                face2vtx(node2vtx, i_node).map(|i| to_f64(&vtx2xyz[i]))
            })
            .collect();
        // `None` if there is a tetrahedron whose volume is not positive
        let cost_sum = |p: &[T; 3]| {
            let p = to_f64(p);
            faces.iter().try_fold(0., |sum, &[q0, q1, q2]| {
                let is_positive = del_geo_core::tet::orientation(&p, &q0, &q1, &q2) > 0;
                is_positive.then(|| sum + cost(&[p, q0, q1, q2]))
            })
        };
        let p_old = vtx2xyz[i_vtx];
        let Some(mut cost_min) = cost_sum(&p_old) else {
            continue;
        };
        let sum = faces.as_flattened().iter().fold([0.; 3], |s, q| s.add(q));
        let average = sum.scale(1. / (faces.len() * 3) as f64);
        let d = average.sub(&to_f64(&p_old));
        for ratio in [1., 0.5, 0.25, 0.1, -0.1, -0.25] {
            let p = std::array::from_fn(|i| p_old[i] + T::from(d[i] * ratio).unwrap());
            if let Some(cost) = cost_sum(&p).filter(|&cost| cost < cost_min) {
                cost_min = cost;
                vtx2xyz[i_vtx] = p;
            }
        }
        num_moved += (vtx2xyz[i_vtx] != p_old) as usize;
    }
    num_moved
}

/// Improve the quality of a mesh by repeating [`reconnect`] and [`smooth_vertices`]
///
/// This improves the mesh much more than [`reconnect`] alone, because moving the vertices makes other
/// flips possible. The boundary of the mesh does not change.
///
/// * `cost`, `cost_target` - see [`reconnect`]
/// * `num_iter` - number of the iterations. The improvement gets slow after about 10 iterations
pub fn reconnect_and_smooth<T, F>(
    tet2vtx: &mut Vec<[usize; 4]>,
    tet2tet: &mut Vec<[usize; 4]>,
    vtx2tet: &mut [usize],
    vtx2xyz: &mut [[T; 3]],
    cost: F,
    cost_target: f64,
    num_iter: usize,
) where
    T: num_traits::Float,
    F: Fn(&[[f64; 3]; 4]) -> f64,
{
    for _ in 0..num_iter {
        reconnect(tet2vtx, tet2tet, vtx2tet, vtx2xyz, &cost, cost_target);
        smooth_vertices(tet2vtx, tet2tet, vtx2xyz, &cost);
    }
}

/// Improve the quality of a mesh by repeating [`reconnect`], [`collapse_short_edges`] and
/// [`smooth_vertices`]
///
/// This is more effective than [`reconnect_and_smooth`], but the number of the vertices decreases. The
/// removed vertices remain in `vtx2xyz` as unreferenced vertices (`usize::MAX` in `vtx2tet`).
/// The boundary of the mesh does not change.
///
/// * `cost`, `cost_target` - see [`reconnect`]
/// * `num_iter` - number of the iterations
///
/// # Returns
/// number of the removed vertices
pub fn collapse_reconnect_and_smooth<T, F>(
    tet2vtx: &mut Vec<[usize; 4]>,
    tet2tet: &mut Vec<[usize; 4]>,
    vtx2tet: &mut [usize],
    vtx2xyz: &mut [[T; 3]],
    cost: F,
    cost_target: f64,
    num_iter: usize,
) -> usize
where
    T: num_traits::Float,
    F: Fn(&[[f64; 3]; 4]) -> f64,
{
    let mut num_removed = 0;
    for _ in 0..num_iter {
        reconnect(tet2vtx, tet2tet, vtx2tet, vtx2xyz, &cost, cost_target);
        num_removed += collapse_short_edges(tet2vtx, tet2tet, vtx2tet, vtx2xyz, &cost, cost_target);
        smooth_vertices(tet2vtx, tet2tet, vtx2xyz, &cost);
    }
    num_removed
}

#[cfg(test)]
mod tests {
    use del_geo_core::vec3::Vec3;
    use rand::{RngExt, SeedableRng};

    type Rng = rand_chacha::ChaChaRng;

    fn random_points(num: usize, rng: &mut Rng) -> Vec<[f64; 3]> {
        (0..num)
            .map(|_| std::array::from_fn(|_| rng.random::<f64>() * 2. - 1.))
            .collect()
    }

    fn grid_points(n: usize, elen: f64) -> Vec<[f64; 3]> {
        (0..n * n * n)
            .map(|i| [i % n, i / n % n, i / (n * n)].map(|j| j as f64 * elen - 0.9))
            .collect()
    }

    fn rotate(vtx2xyz: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let (s, c) = 0.7f64.sin_cos();
        let rot = |x: f64, y: f64| (c * x - s * y, s * x + c * y);
        vtx2xyz
            .iter()
            .map(|&[x, y, z]| {
                let (x, y) = rot(x, y);
                let (y, z) = rot(y, z);
                [x, y, z]
            })
            .collect()
    }

    fn volume_of_convex_hull(vtx2xyz: &[[f64; 3]]) -> f64 {
        crate::convexhull3::convex_hull3(vtx2xyz)
            .iter()
            .map(|tri| {
                let [p0, p1, p2] = tri.map(|i| vtx2xyz[i]);
                del_geo_core::tet::volume(&vtx2xyz[0], &p0, &p1, &p2)
            })
            .sum()
    }

    /// Check the topology, the volumes and the Delaunay condition
    ///
    /// * `volume_hull` - volume of the convex hull, which should be the same as the total volume
    fn check<T: num_traits::Float>(
        name: &str,
        vtx2xyz: &[[T; 3]],
        num_vtx_unique: usize,
        volume_hull: f64,
        eps: f64,
    ) -> Vec<[usize; 4]> {
        let time = std::time::Instant::now();
        let tet2vtx = super::delaunay(vtx2xyz);
        let time = time.elapsed();
        let vtx2xyz: Vec<[f64; 3]> = vtx2xyz.iter().map(super::to_f64).collect();
        // topology
        let (tet2tet, vtx2tet) = crate::tetmesh::tet2tet_and_vtx2tet(&tet2vtx, vtx2xyz.len());
        crate::tetmesh::assert_consistency(&tet2vtx, &tet2tet, &vtx2tet);
        let num_vtx = vtx2tet.iter().filter(|&&i| i != usize::MAX).count();
        assert_eq!(num_vtx, num_vtx_unique, "{name}");
        // geometry
        let mut volume = 0.;
        for (node2vtx, node2tet) in tet2vtx.iter().zip(&tet2tet) {
            let [p0, p1, p2, p3] = node2vtx.map(|i| vtx2xyz[i]);
            assert_eq!(del_geo_core::tet::orientation(&p0, &p1, &p2, &p3), 1);
            volume += del_geo_core::tet::volume(&p0, &p1, &p2, &p3);
            // the locally Delaunay mesh is globally Delaunay
            for &j_tet in node2tet.iter().filter(|&&j_tet| j_tet != usize::MAX) {
                for j_vtx in tet2vtx[j_tet] {
                    let q = &vtx2xyz[j_vtx];
                    let side = del_geo_core::tet::insphere(&p0, &p1, &p2, &p3, q);
                    assert!(side <= 0, "{name}");
                }
            }
        }
        let err = (volume - volume_hull) / volume_hull;
        println!(
            "{name}: {} vtx, {} tet, volume error {err:.2e}, {time:?}",
            vtx2xyz.len(),
            tet2vtx.len()
        );
        assert!(err.abs() < eps, "{name} {err}");
        tet2vtx
    }

    #[test]
    fn test_delaunay_random() -> anyhow::Result<()> {
        let mut rng = Rng::seed_from_u64(0);
        for num_vtx in [4, 5, 10, 100, 1000] {
            let vtx2xyz = random_points(num_vtx, &mut rng);
            let volume = volume_of_convex_hull(&vtx2xyz);
            let tet2vtx = check("random", &vtx2xyz, num_vtx, volume, 1.0e-3);
            if num_vtx == 1000 {
                let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
                std::fs::create_dir_all(path_dir_out)?;
                let path = path_dir_out.join("tetmesh_meshing__delaunay_random.vtk");
                let mut file = std::fs::File::create(path)?;
                crate::io::vtk::write_vtk_points(&mut file, "delaunay", &vtx2xyz)?;
                crate::io::vtk::write_vtk_cells(
                    &mut file,
                    crate::io::vtk::VtkElementType::TETRA,
                    tet2vtx.as_flattened(),
                )?;
            }
            let vtx2xyz: Vec<[f32; 3]> = vtx2xyz.iter().map(|p| p.map(|v| v as f32)).collect();
            check("random f32", &vtx2xyz, num_vtx, volume, 1.0e-3);
        }
        Ok(())
    }

    /// many points are on the same plane and on the same sphere
    #[test]
    fn test_delaunay_degenerate() {
        let mut rng = Rng::seed_from_u64(0);
        let grid = grid_points(6, 0.36);
        let volume = 1.8f64.powi(3);
        check("grid", &grid, 216, volume, 1.0e-10);
        check("rotated grid", &rotate(&grid), 216, volume, 1.0e-10);
        for noise in [1.0e-6, 1.0e-9, 1.0e-12, 1.0e-15] {
            let vtx2xyz: Vec<[f64; 3]> = grid
                .iter()
                .zip(random_points(216, &mut rng))
                .map(|(p, d)| p.add(&d.scale(noise)))
                .collect();
            check(
                &format!("grid with noise {noise:e}"),
                &vtx2xyz,
                216,
                volume,
                1.0e-5,
            );
        }
        let mut sphere: Vec<[f64; 3]> = random_points(500, &mut rng)
            .iter()
            .map(|p| p.scale(1. / p.norm()))
            .collect();
        let volume_sphere = volume_of_convex_hull(&sphere);
        check("sphere", &sphere, 500, volume_sphere, 1.0e-3);
        sphere.push([0.; 3]);
        check("sphere and its center", &sphere, 501, volume_sphere, 1.0e-3);
        let grid: Vec<[f32; 3]> = grid.iter().map(|p| p.map(|v| v as f32)).collect();
        check("grid f32", &grid, 216, volume, 1.0e-5);
    }

    /// Noise comparable to the rounding error is the most difficult case. This fails for some of the
    /// seeds if the signs are not exact
    #[test]
    fn test_delaunay_many_noisy_grids() {
        for seed in 0..20 {
            let mut rng = Rng::seed_from_u64(seed);
            for noise in [3.0e-15, 1.0e-14] {
                let vtx2xyz: Vec<[f64; 3]> = grid_points(6, 0.36)
                    .iter()
                    .zip(random_points(216, &mut rng))
                    .map(|(p, d)| p.add(&d.scale(noise)))
                    .collect();
                check(
                    &format!("noise {noise:e}"),
                    &vtx2xyz,
                    216,
                    1.8f64.powi(3),
                    1.0e-10,
                );
            }
        }
    }

    #[test]
    fn test_delaunay_duplicated_or_flat() {
        let mut rng = Rng::seed_from_u64(0);
        let mut vtx2xyz = random_points(100, &mut rng);
        vtx2xyz.extend_from_within(0..50);
        let tet2vtx = check(
            "duplicated",
            &vtx2xyz,
            100,
            volume_of_convex_hull(&vtx2xyz),
            1.0e-3,
        );
        assert!(!tet2vtx.is_empty());
        // no tetrahedron
        assert!(super::delaunay::<f64>(&[]).is_empty());
        assert!(super::delaunay(&[[0.5; 3]; 10]).is_empty());
        let plane: Vec<[f64; 3]> = vtx2xyz.iter().map(|p| [p[0], p[1], 0.3]).collect();
        assert!(super::delaunay(&plane).is_empty());
    }

    /// the arrays are consistent after the insertion of each point
    #[test]
    fn test_add_point_delaunay() {
        let mut rng = Rng::seed_from_u64(0);
        let mut vtx2xyz = random_points(50, &mut rng);
        vtx2xyz.extend(grid_points(4, 0.5));
        let num_vtx = vtx2xyz.len();
        let (mut tet2vtx, mut tet2tet, mut vtx2tet) =
            super::make_super_tetrahedron(&mut vtx2xyz, &[-1.; 3], &[1.; 3]);
        let volume = |tet2vtx: &[[usize; 4]]| -> f64 {
            tet2vtx
                .iter()
                .map(|node2vtx| {
                    let [p0, p1, p2, p3] = node2vtx.map(|i| vtx2xyz[i]);
                    del_geo_core::tet::volume(&p0, &p1, &p2, &p3)
                })
                .sum()
        };
        let volume0 = volume(&tet2vtx);
        for i_vtx in 0..num_vtx {
            let p = &vtx2xyz[i_vtx];
            let i_tet =
                super::find_tet_including_point(p, 0, &tet2vtx, &tet2tet, &vtx2xyz).unwrap();
            assert!(super::add_point_delaunay(
                i_vtx,
                i_tet,
                &mut tet2vtx,
                &mut tet2tet,
                &mut vtx2tet,
                &vtx2xyz,
            ));
            crate::tetmesh::assert_consistency(&tet2vtx, &tet2tet, &vtx2tet);
            assert!((volume(&tet2vtx) / volume0 - 1.).abs() < 1.0e-10);
        }
        // outside the mesh
        let p = [1.0e5, 0., 0.];
        assert!(super::find_tet_including_point(&p, 0, &tet2vtx, &tet2tet, &vtx2xyz).is_none());
    }

    fn cost(q: &[[f64; 3]; 4]) -> f64 {
        del_geo_core::tet::longest_edge_over_inradius(&q[0], &q[1], &q[2], &q[3])
    }

    fn total_volume(tet2vtx: &[[usize; 4]], vtx2xyz: &[[f64; 3]]) -> f64 {
        tet2vtx
            .iter()
            .map(|node2vtx| {
                let [p0, p1, p2, p3] = node2vtx.map(|i| vtx2xyz[i]);
                assert_eq!(del_geo_core::tet::orientation(&p0, &p1, &p2, &p3), 1);
                del_geo_core::tet::volume(&p0, &p1, &p2, &p3)
            })
            .sum()
    }

    /// the 3-2 flip is the inverse of the 2-3 flip
    #[test]
    fn test_flip_two_tets() {
        let mut vtx2xyz = vec![
            [0., 0., -1.],
            [1., 0., 0.],
            [-0.5, 0.8, 0.],
            [-0.5, -0.8, 0.],
        ];
        vtx2xyz.push([0., 0., 1.]);
        let mut tet2vtx = vec![[0, 1, 2, 3], [4, 3, 2, 1]];
        let (mut tet2tet, mut vtx2tet) = crate::tetmesh::tet2tet_and_vtx2tet(&tet2vtx, 5);
        let volume = total_volume(&tet2vtx, &vtx2xyz);
        // on the boundary
        assert!(super::find_face_flip(0, 1, &tet2vtx, &tet2tet, &vtx2xyz, cost).is_none());
        assert!(super::find_edge_flip(0, 1, 2, &tet2vtx, &tet2tet, &vtx2xyz, cost).is_none());
        let flip = super::find_face_flip(0, 0, &tet2vtx, &tet2tet, &vtx2xyz, cost).unwrap();
        assert_eq!(
            flip.apply(&mut tet2vtx, &mut tet2tet, &mut vtx2tet),
            [0, 1, 2]
        );
        assert_eq!(tet2vtx.len(), 3);
        crate::tetmesh::assert_consistency(&tet2vtx, &tet2tet, &vtx2tet);
        assert!((total_volume(&tet2vtx, &vtx2xyz) - volume).abs() < 1.0e-10);
        let i_node = tet2vtx[2].iter().position(|&i| i == 0).unwrap();
        let j_node = tet2vtx[2].iter().position(|&i| i == 4).unwrap();
        let inverse =
            super::find_edge_flip(2, i_node, j_node, &tet2vtx, &tet2tet, &vtx2xyz, cost).unwrap();
        assert!((inverse.cost_old - flip.cost_new).abs() < 1.0e-10);
        assert!((inverse.cost_new - flip.cost_old).abs() < 1.0e-10);
        inverse.apply(&mut tet2vtx, &mut tet2tet, &mut vtx2tet);
        assert_eq!(tet2vtx.len(), 2);
        crate::tetmesh::assert_consistency(&tet2vtx, &tet2tet, &vtx2tet);
        assert!((total_volume(&tet2vtx, &vtx2xyz) - volume).abs() < 1.0e-10);
        // the union of the tetrahedra is not convex
        vtx2xyz[4] = [3., 0., 1.];
        assert!(super::find_face_flip(0, 0, &tet2vtx, &tet2tet, &vtx2xyz, cost).is_none());
    }

    /// the smallest cost among all the triangulations of the polygon around the edge
    fn brute_force(poly: &[usize], ends: [usize; 2], vtx2xyz: &[[f64; 3]]) -> Option<f64> {
        if poly.len() < 3 {
            return Some(f64::NEG_INFINITY);
        }
        // the triangle with the edge between the first and the last vertices of the polygon
        let (i, k) = (poly[0], poly[poly.len() - 1]);
        (1..poly.len() - 1)
            .filter_map(|m| {
                let j = poly[m];
                let tets = [[ends[0], i, j, k], [ends[1], k, j, i]];
                let c = super::max_cost(&tets, vtx2xyz, &cost)?;
                let c0 = brute_force(&poly[..=m], ends, vtx2xyz)?;
                let c1 = brute_force(&poly[m..], ends, vtx2xyz)?;
                Some(c.max(c0).max(c1))
            })
            .min_by(f64::total_cmp)
    }

    #[test]
    fn test_find_edge_flip_optimal() {
        let mut rng = Rng::seed_from_u64(0);
        let mut num_flippable = [0; 9];
        for i in 0..3000 {
            // tetrahedra around the edge between the vertices 0 and 1
            let num = 3 + i % 6;
            let mut vtx2xyz = vec![[0., 0., -1.], [0., 0., 1.]];
            for j in 0..num {
                let t = (j as f64 + 0.6 * rng.random::<f64>()) / num as f64;
                let (s, c) = (t * std::f64::consts::TAU).sin_cos();
                let r = 0.5 + rng.random::<f64>();
                vtx2xyz.push([r * c, r * s, rng.random::<f64>() - 0.5]);
            }
            let tet2vtx: Vec<[usize; 4]> =
                (0..num).map(|j| [0, 1, j + 2, (j + 1) % num + 2]).collect();
            if super::max_cost(&tet2vtx, &vtx2xyz, &cost).is_none() {
                continue; // the angle can be larger than 180 degrees
            }
            let (tet2tet, _) = crate::tetmesh::tet2tet_and_vtx2tet(&tet2vtx, num + 2);
            let ring = crate::tetmesh::edge_ring(0, 0, 1, &tet2vtx, &tet2tet).unwrap();
            assert_eq!(ring.vtxs, (2..num + 2).collect::<Vec<_>>());
            let flip = super::find_edge_flip(0, 0, 1, &tet2vtx, &tet2tet, &vtx2xyz, cost);
            let reference = brute_force(&ring.vtxs, [0, 1], &vtx2xyz);
            assert_eq!(flip.as_ref().map(|f| f.cost_new), reference);
            if let Some(flip) = flip {
                num_flippable[num] += 1;
                assert_eq!(flip.new2vtx.len(), 2 * (num - 2));
                assert_eq!(
                    super::max_cost(&flip.new2vtx, &vtx2xyz, &cost),
                    Some(flip.cost_new)
                );
                let volume = total_volume(&tet2vtx, &vtx2xyz);
                assert!((total_volume(&flip.new2vtx, &vtx2xyz) - volume).abs() < 1.0e-10);
            }
        }
        assert!(
            num_flippable[3..].iter().all(|&n| n > 10),
            "{num_flippable:?}"
        );
    }

    /// The mesh is valid after random flips
    #[test]
    fn test_flip_random() {
        let mut rng = Rng::seed_from_u64(0);
        for vtx2xyz in [random_points(200, &mut rng), grid_points(5, 0.4)] {
            let num_vtx = vtx2xyz.len();
            let mut tet2vtx = super::delaunay(&vtx2xyz);
            let (mut tet2tet, mut vtx2tet) = crate::tetmesh::tet2tet_and_vtx2tet(&tet2vtx, num_vtx);
            let volume = total_volume(&tet2vtx, &vtx2xyz);
            let (mut num_face_flip, mut num_edge_flip) = (0, [0; 32]);
            for i in 0..4000 {
                let i_tet = rng.random_range(0..tet2vtx.len());
                let i_node = rng.random_range(0..4);
                let j_node = (i_node + rng.random_range(1..4)) % 4;
                let flip = if i % 4 == 0 {
                    super::find_face_flip(i_tet, i_node, &tet2vtx, &tet2tet, &vtx2xyz, cost)
                } else {
                    super::find_edge_flip(i_tet, i_node, j_node, &tet2vtx, &tet2tet, &vtx2xyz, cost)
                };
                let Some(flip) = flip else {
                    continue;
                };
                if i % 4 == 0 {
                    num_face_flip += 1;
                } else {
                    num_edge_flip[flip.tets.len()] += 1;
                }
                let new2tet = flip.apply(&mut tet2vtx, &mut tet2tet, &mut vtx2tet);
                for (node2vtx, &i_tet) in flip.new2vtx.iter().zip(&new2tet) {
                    assert_eq!(&tet2vtx[i_tet], node2vtx);
                }
                crate::tetmesh::assert_consistency(&tet2vtx, &tet2tet, &vtx2tet);
            }
            println!(
                "2-3 flip: {num_face_flip}, edge flip: {:?}",
                &num_edge_flip[3..10]
            );
            assert!(num_face_flip > 10);
            assert!(num_edge_flip[3..6].iter().all(|&n| n > 10));
            assert!(vtx2tet.iter().all(|&i_tet| i_tet != usize::MAX));
            assert!((total_volume(&tet2vtx, &vtx2xyz) / volume - 1.).abs() < 1.0e-10);
        }
    }

    /// costs of the tetrahedra in the descending order
    fn sorted_costs(tet2vtx: &[[usize; 4]], vtx2xyz: &[[f64; 3]]) -> Vec<f64> {
        let mut costs: Vec<f64> = tet2vtx
            .iter()
            .map(|node2vtx| cost(&node2vtx.map(|i| vtx2xyz[i])))
            .collect();
        costs.sort_by(|a, b| b.total_cmp(a));
        costs
    }

    #[test]
    fn test_reconnect() {
        let mut rng = Rng::seed_from_u64(0);
        let noisy_grid: Vec<[f64; 3]> = grid_points(8, 0.25)
            .iter()
            .zip(random_points(512, &mut rng))
            .map(|(p, d)| p.add(&d.scale(0.02)))
            .collect();
        // the quality gets worse when a Delaunay mesh is stretched
        let stretch = |p: &[f64; 3]| [p[0] * 4., p[1], p[2]];
        for (name, vtx2xyz_ini, is_stretched) in [
            ("random", random_points(1000, &mut rng), false),
            ("noisy grid", noisy_grid.clone(), false),
            ("stretched grid", noisy_grid, true),
        ] {
            let mut tet2vtx = super::delaunay(&vtx2xyz_ini);
            let vtx2xyz = match is_stretched {
                true => vtx2xyz_ini.iter().map(stretch).collect(),
                false => vtx2xyz_ini,
            };
            let (mut tet2tet, mut vtx2tet) =
                crate::tetmesh::tet2tet_and_vtx2tet(&tet2vtx, vtx2xyz.len());
            let volume = total_volume(&tet2vtx, &vtx2xyz);
            let costs_old = sorted_costs(&tet2vtx, &vtx2xyz);
            let num_flip = super::reconnect(
                &mut tet2vtx,
                &mut tet2tet,
                &mut vtx2tet,
                &vtx2xyz,
                cost,
                15.,
            );
            crate::tetmesh::assert_consistency(&tet2vtx, &tet2tet, &vtx2tet);
            assert!(vtx2tet.iter().all(|&i_tet| i_tet != usize::MAX));
            assert!((total_volume(&tet2vtx, &vtx2xyz) / volume - 1.).abs() < 1.0e-10);
            let costs_new = sorted_costs(&tet2vtx, &vtx2xyz);
            let num_bad = |costs: &[f64]| costs.iter().filter(|&&c| c > 15.).count();
            let (num_old, num_new) = (num_bad(&costs_old), num_bad(&costs_new));
            println!(
                "{name}: {num_flip} flips, {num_old}->{num_new} bad tets, {}->{} tets, worst {:.1}->{:.1}",
                costs_old.len(), costs_new.len(), costs_old[0], costs_new[0]
            );
            assert!(num_new < num_old);
            assert!(costs_new.partial_cmp(&costs_old).unwrap().is_lt());
            // there is no more flip that improves the bad tetrahedra
            for i_tet in 0..tet2vtx.len() {
                if cost(&tet2vtx[i_tet].map(|i| vtx2xyz[i])) <= 15. {
                    continue;
                }
                for i in 0..4 {
                    let flip = super::find_face_flip(i_tet, i, &tet2vtx, &tet2tet, &vtx2xyz, cost);
                    assert!(flip.is_none_or(|f| f.cost_new >= f.cost_old));
                    for j in 0..i {
                        let flip =
                            super::find_edge_flip(i_tet, i, j, &tet2vtx, &tet2tet, &vtx2xyz, cost);
                        assert!(flip.is_none_or(|f| f.cost_new >= f.cost_old));
                    }
                }
            }
        }
    }

    #[test]
    fn test_smooth_vertices() {
        // the vertex inside an octahedron moves to the center
        let mut vtx2xyz = vec![[0.3f64, -0.4, 0.2]];
        for i in 0..6 {
            let mut p = [0.; 3];
            p[i / 2] = if i % 2 == 0 { 1. } else { -1. };
            vtx2xyz.push(p);
        }
        let vtx2xyz_ini = vtx2xyz.clone();
        let tet2vtx: Vec<[usize; 4]> = (0..8)
            .map(|i| [1 + i % 2, 3 + i / 2 % 2, 5 + i / 4])
            .map(|[i, j, k]| match (i + j + k) % 2 {
                1 => [0, i, j, k],
                _ => [0, i, k, j],
            })
            .collect();
        let volume = total_volume(&tet2vtx, &vtx2xyz);
        let (tet2tet, _) = crate::tetmesh::tet2tet_and_vtx2tet(&tet2vtx, 7);
        assert_eq!(
            super::smooth_vertices(&tet2vtx, &tet2tet, &mut vtx2xyz, cost),
            1
        );
        assert!(vtx2xyz[0].norm() < 1.0e-10);
        assert_eq!(vtx2xyz[1..], vtx2xyz_ini[1..]);
        assert!((total_volume(&tet2vtx, &vtx2xyz) - volume).abs() < 1.0e-10);
    }

    fn check_reconnect_and_smooth<T: num_traits::Float + std::fmt::Debug>(
        name: &str,
        tet2vtx: &[[usize; 4]],
        vtx2xyz_ini: &[[T; 3]],
    ) {
        let to_f64 =
            |vtx2xyz: &[[T; 3]]| -> Vec<[f64; 3]> { vtx2xyz.iter().map(super::to_f64).collect() };
        let num_bad = |tet2vtx: &[[usize; 4]], vtx2xyz: &[[T; 3]]| {
            let costs = sorted_costs(tet2vtx, &to_f64(vtx2xyz));
            costs.iter().filter(|&&c| c > 15.).count()
        };
        let num_old = num_bad(tet2vtx, vtx2xyz_ini);
        let volume = total_volume(tet2vtx, &to_f64(vtx2xyz_ini));
        let (mut tet2vtx, mut vtx2xyz) = (tet2vtx.to_vec(), vtx2xyz_ini.to_vec());
        let (mut tet2tet, mut vtx2tet) =
            crate::tetmesh::tet2tet_and_vtx2tet(&tet2vtx, vtx2xyz.len());
        super::reconnect(
            &mut tet2vtx,
            &mut tet2tet,
            &mut vtx2tet,
            &vtx2xyz,
            cost,
            15.,
        );
        let num_flip_only = num_bad(&tet2vtx, &vtx2xyz);
        super::reconnect_and_smooth(
            &mut tet2vtx,
            &mut tet2tet,
            &mut vtx2tet,
            &mut vtx2xyz,
            cost,
            15.,
            10,
        );
        let num_new = num_bad(&tet2vtx, &vtx2xyz);
        assert!(num_new * 10 < num_flip_only * 9);
        assert!(vtx2tet.iter().all(|&i_tet| i_tet != usize::MAX));
        let num_removed = super::collapse_reconnect_and_smooth(
            &mut tet2vtx,
            &mut tet2tet,
            &mut vtx2tet,
            &mut vtx2xyz,
            cost,
            15.,
            5,
        );
        let num_collapse = num_bad(&tet2vtx, &vtx2xyz);
        println!(
            "{name}: {num_old} bad tets -> {num_flip_only} (flip) -> {num_new} (and smooth) -> {num_collapse} (and {num_removed} collapses)"
        );
        assert!(num_collapse < num_new);
        assert!(num_removed > 0);
        let num_unreferenced = vtx2tet.iter().filter(|&&i| i == usize::MAX).count();
        assert_eq!(num_unreferenced, num_removed);
        // `total_volume` also checks that all the volumes are positive
        crate::tetmesh::assert_consistency(&tet2vtx, &tet2tet, &vtx2tet);
        let volume_new = total_volume(&tet2vtx, &to_f64(&vtx2xyz));
        assert!((volume_new / volume - 1.).abs() < 1.0e-10);
        // the boundary does not move
        for (node2vtx, node2tet) in tet2vtx.iter().zip(&tet2tet) {
            for i_face in (0..4).filter(|&i| node2tet[i] == usize::MAX) {
                for i_vtx in super::face2vtx(node2vtx, i_face) {
                    assert_eq!(vtx2xyz[i_vtx], vtx2xyz_ini[i_vtx]);
                }
            }
        }
    }

    #[test]
    fn test_reconnect_and_smooth() {
        let mut rng = Rng::seed_from_u64(0);
        let noisy_grid: Vec<[f64; 3]> = grid_points(8, 0.25)
            .iter()
            .zip(random_points(512, &mut rng))
            .map(|(p, d)| p.add(&d.scale(0.02)))
            .collect();
        let random = random_points(1000, &mut rng);
        check_reconnect_and_smooth("random", &super::delaunay(&random), &random);
        let tet2vtx = super::delaunay(&noisy_grid);
        check_reconnect_and_smooth("noisy grid", &tet2vtx, &noisy_grid);
        let stretched: Vec<[f64; 3]> = noisy_grid.iter().map(|p| [p[0] * 2., p[1], p[2]]).collect();
        check_reconnect_and_smooth("stretched grid", &tet2vtx, &stretched);
        let noisy_grid: Vec<[f32; 3]> = noisy_grid.iter().map(|p| p.map(|v| v as f32)).collect();
        let tet2vtx = super::delaunay(&noisy_grid);
        check_reconnect_and_smooth("noisy grid f32", &tet2vtx, &noisy_grid);
    }

    /// The mesh is valid after collapsing randomly chosen edges until few interior vertices are left
    #[test]
    fn test_edge_collapse_random() {
        let mut rng = Rng::seed_from_u64(0);
        for vtx2xyz in [random_points(200, &mut rng), grid_points(5, 0.4)] {
            let mut tet2vtx = super::delaunay(&vtx2xyz);
            let (mut tet2tet, mut vtx2tet) =
                crate::tetmesh::tet2tet_and_vtx2tet(&tet2vtx, vtx2xyz.len());
            let is_boundary = |tet2vtx: &[[usize; 4]], tet2tet: &[[usize; 4]], i_vtx: usize| {
                tet2vtx.iter().zip(tet2tet).any(|(node2vtx, node2tet)| {
                    (0..4).any(|i| {
                        node2tet[i] == usize::MAX && super::face2vtx(node2vtx, i).contains(&i_vtx)
                    })
                })
            };
            let volume = total_volume(&tet2vtx, &vtx2xyz);
            let num_interior = (0..vtx2xyz.len())
                .filter(|&i_vtx| !is_boundary(&tet2vtx, &tet2tet, i_vtx))
                .count();
            let mut num_collapse = 0;
            for _ in 0..5000 {
                let i_tet = rng.random_range(0..tet2vtx.len());
                let i_node = rng.random_range(0..4);
                let j_node = (i_node + rng.random_range(1..4)) % 4;
                let i_vtx = tet2vtx[i_tet][i_node];
                let Some(collapse) = super::find_edge_collapse(
                    i_tet, i_node, j_node, &tet2vtx, &tet2tet, &vtx2xyz, cost,
                ) else {
                    continue;
                };
                assert!(!is_boundary(&tet2vtx, &tet2tet, i_vtx));
                collapse.apply(&mut tet2vtx, &mut tet2tet, &mut vtx2tet);
                num_collapse += 1;
                assert_eq!(vtx2tet[i_vtx], usize::MAX);
                crate::tetmesh::assert_consistency(&tet2vtx, &tet2tet, &vtx2tet);
                assert!((total_volume(&tet2vtx, &vtx2xyz) / volume - 1.).abs() < 1.0e-10);
            }
            println!("{num_collapse} of {num_interior} interior vertices are removed");
            // some of them may remain on the grid, where a tetrahedron made by the collapse is flat
            assert!(num_collapse * 10 > num_interior * 8);
            let num_vtx = vtx2tet.iter().filter(|&&i| i != usize::MAX).count();
            assert_eq!(num_vtx, vtx2xyz.len() - num_collapse);
        }
    }
}
