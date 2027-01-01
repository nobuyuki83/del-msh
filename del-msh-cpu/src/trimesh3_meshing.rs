//! 3D triangle mesh with dynamic topology change for re-meshing
//!
//! This is a port of `dtri3_v3dtri` in delfem2. The functions that change only the topology
//! (e.g., [`crate::trimesh_topology::collapse_edge`]) are in [`crate::trimesh_topology`].
//! [`simplify_quadric_error`] is not in delfem2.

/// Panic if there is a triangle whose area is smaller than `area_min`
pub fn assert_triangle_area<T>(tri2vtx: &[[usize; 3]], vtx2xyz: &[[T; 3]], area_min: T)
where
    T: num_traits::Float + std::fmt::Display,
{
    for (i_tri, &[i0, i1, i2]) in tri2vtx.iter().enumerate() {
        let area = del_geo_core::tri3::area(&vtx2xyz[i0], &vtx2xyz[i1], &vtx2xyz[i2]);
        assert!(area >= area_min, "area of triangle {i_tri} is {area}");
    }
}

/// Insert a vertex inside a triangle, and split the triangle into three
///
/// * `r0`, `r1` - barycentric coordinates of the inserted vertex for the first and the second nodes
///
/// # Return
/// index of the inserted vertex
pub fn insert_point_inside_triangle<T>(
    i_tri: usize,
    r0: T,
    r1: T,
    tri2vtx: &mut Vec<[usize; 3]>,
    tri2tri: &mut Vec<[usize; 3]>,
    vtx2tri: &mut Vec<usize>,
    vtx2xyz: &mut Vec<[T; 3]>,
) -> usize
where
    T: num_traits::Float,
{
    assert_eq!(vtx2tri.len(), vtx2xyz.len());
    let [i0, i1, i2] = tri2vtx[i_tri];
    let r2 = T::one() - r0 - r1;
    let (p0, p1, p2) = (vtx2xyz[i0], vtx2xyz[i1], vtx2xyz[i2]);
    let i_vtx = vtx2xyz.len();
    vtx2xyz.push(std::array::from_fn(|i| {
        r0 * p0[i] + r1 * p1[i] + r2 * p2[i]
    }));
    vtx2tri.push(usize::MAX);
    crate::trimesh_topology::insert_a_point_inside_an_element(
        i_vtx, i_tri, tri2vtx, tri2tri, vtx2tri,
    );
    i_vtx
}

/// Whether the vertex opposite to the edge is inside the sphere whose great circle is the
/// circumcircle of the triangle
fn should_flip<T>(
    i_tri0: usize,
    i_node0: usize,
    tri2vtx: &[[usize; 3]],
    tri2tri: &[[usize; 3]],
    vtx2tri: &[usize],
    vtx2xyz: &[[T; 3]],
) -> bool
where
    T: num_traits::Float,
{
    use del_geo_core::vec3::Vec3;
    let j_tri0 = tri2tri[i_tri0][i_node0];
    if j_tri0 == usize::MAX {
        return false;
    }
    let j_node0 = crate::trimesh_topology::find_adjacent_edge_index(
        &tri2vtx[i_tri0],
        &tri2tri[i_tri0],
        i_node0,
        tri2vtx,
    );
    let j_vtx0 = tri2vtx[j_tri0][j_node0];
    let [p0, p1, p2] = tri2vtx[i_tri0].map(|i_vtx| vtx2xyz[i_vtx]);
    let pj = vtx2xyz[j_vtx0];
    let squared_len_max = p1
        .sub(&p2)
        .squared_norm()
        .max(p2.sub(&p0).squared_norm())
        .max(p0.sub(&p1).squared_norm());
    if del_geo_core::tri3::area(&p0, &p1, &p2) <= squared_len_max * T::epsilon() {
        return false; // the circumcircle of a degenerate triangle is not reliable
    }
    let cc = del_geo_core::tri3::circumcenter(&p0, &p1, &p2);
    let squared_rad = cc.sub(&p0).squared_norm();
    // margin not to flip the edge of co-circular points repeatedly
    let margin = T::one() - T::epsilon().sqrt();
    if cc.sub(&pj).squared_norm() >= squared_rad * margin {
        return false;
    }
    // the mesh becomes non-manifold if the edge after the flip already exists.
    // the edge on the boundary can be found only in one of the two directions
    let i_vtx0 = tri2vtx[i_tri0][i_node0];
    let exists = |i: usize, j: usize| {
        crate::trimesh_topology::find_edge_by_looking_around_point(i, j, tri2vtx, tri2tri, vtx2tri)
            .is_some()
    };
    !exists(i_vtx0, j_vtx0) && !exists(j_vtx0, i_vtx0)
}

/// Flip the edges opposite to a vertex until they satisfy the Delaunay condition
///
/// The condition is evaluated with the distance in 3D from the circumcenter of the triangle
/// around the vertex. The edge is not flipped if the mesh becomes non-manifold.
/// The change of the shape by the flip is not checked, so this is for a smooth surface.
pub fn delaunay_around_point<T>(
    i_vtx0: usize,
    tri2vtx: &mut [[usize; 3]],
    tri2tri: &mut [[usize; 3]],
    vtx2tri: &mut [usize],
    vtx2xyz: &[[T; 3]],
) where
    T: num_traits::Float,
{
    use crate::trimesh_topology::{find_node, flip_edge, move_ccw, move_cw};
    assert_eq!(vtx2xyz.len(), vtx2tri.len());
    if vtx2tri[i_vtx0] == usize::MAX {
        return;
    }
    // ---------------------------
    // go counter-clock-wise
    let mut i_tri0 = vtx2tri[i_vtx0];
    let mut i_node0 = find_node(i_vtx0, tri2vtx.as_flattened(), i_tri0);
    loop {
        assert_eq!(tri2vtx[i_tri0][i_node0], i_vtx0);
        if should_flip(i_tri0, i_node0, tri2vtx, tri2tri, vtx2tri, vtx2xyz) {
            // `flip_edge` sets `vtx2tri[i_vtx0]` to `i_tri0`, so the loop goes around again
            flip_edge(i_tri0, i_node0, tri2vtx, tri2tri, vtx2tri);
            i_node0 = 2; // this is the rule of `flip_edge`
            continue; // need to check the flipped triangle
        }
        if !move_ccw(&mut i_tri0, &mut i_node0, usize::MAX, tri2vtx, tri2tri) {
            break; // reached the boundary
        }
        if i_tri0 == vtx2tri[i_vtx0] {
            return;
        }
    }
    // ----------------------------
    // go clock-wise
    i_tri0 = vtx2tri[i_vtx0];
    i_node0 = find_node(i_vtx0, tri2vtx.as_flattened(), i_tri0);
    loop {
        assert_eq!(tri2vtx[i_tri0][i_node0], i_vtx0);
        if should_flip(i_tri0, i_node0, tri2vtx, tri2tri, vtx2tri, vtx2xyz) {
            let j_tri0 = tri2tri[i_tri0][i_node0];
            flip_edge(i_tri0, i_node0, tri2vtx, tri2tri, vtx2tri);
            i_tri0 = j_tri0;
            i_node0 = 1; // this is the rule of `flip_edge`
            continue;
        }
        if !move_cw(&mut i_tri0, &mut i_node0, usize::MAX, tri2vtx, tri2tri) {
            return;
        }
    }
}

/// Candidate of the edge collapse, where `i_vtx1` is merged into `i_vtx0`
struct CollapseCandidate<T> {
    cost: T,
    i_vtx0: usize,
    i_vtx1: usize,
    /// `vtx2version` when the cost is computed, to ignore the outdated candidates
    version: [usize; 2],
    /// position of the merged vertex
    pos: [T; 3],
}

/// The order is reversed, such that `BinaryHeap` gives the candidate with the smallest cost
impl<T: num_traits::Float> Ord for CollapseCandidate<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // the cost is never `NaN`. the indices make the order deterministic for the same cost
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap()
            .then_with(|| (other.i_vtx0, other.i_vtx1).cmp(&(self.i_vtx0, self.i_vtx1)))
    }
}

impl<T: num_traits::Float> PartialOrd for CollapseCandidate<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T: num_traits::Float> PartialEq for CollapseCandidate<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl<T: num_traits::Float> Eq for CollapseCandidate<T> {}

impl<T: num_traits::Float> CollapseCandidate<T> {
    fn new(
        i_vtx0: usize,
        i_vtx1: usize,
        vtx2quadric: &[[T; 10]],
        vtx2version: &[usize],
        vtx2xyz: &[[T; 3]],
    ) -> Self {
        use del_geo_core::vec3::Vec3;
        let q = del_geo_core::quadric3::add(&vtx2quadric[i_vtx0], &vtx2quadric[i_vtx1]);
        let (p0, p1) = (vtx2xyz[i_vtx0], vtx2xyz[i_vtx1]);
        let mid = p0.add(&p1).scale(T::one() / (T::one() + T::one()));
        // the squared distance can be slightly negative by the rounding error
        let eval = |p: &[T; 3]| del_geo_core::quadric3::eval(&q, p).max(T::zero());
        // the minimizer can be far away if the surface is almost flat
        let minimizer = del_geo_core::quadric3::minimizer(&q)
            .filter(|p| p.sub(&mid).squared_norm() <= p0.sub(&p1).squared_norm());
        let (pos, cost) = match minimizer {
            Some(p) => (p, eval(&p)),
            None => [mid, p0, p1]
                .map(|p| (p, eval(&p)))
                .into_iter()
                .reduce(|a, b| if b.1 < a.1 { b } else { a })
                .unwrap(),
        };
        Self {
            cost,
            i_vtx0,
            i_vtx1,
            version: [vtx2version[i_vtx0], vtx2version[i_vtx1]],
            pos,
        }
    }
}

/// Triangles around a vertex as the pairs of the triangle and the node index.
/// `None` if the vertex is unreferenced or on the boundary
fn triangles_around_interior_vertex(
    i_vtx: usize,
    tri2vtx: &[[usize; 3]],
    tri2tri: &[[usize; 3]],
    vtx2tri: &[usize],
) -> Option<Vec<(usize, usize)>> {
    let i_tri_ini = vtx2tri[i_vtx];
    if i_tri_ini == usize::MAX {
        return None;
    }
    let mut i_tri = i_tri_ini;
    let mut i_node = crate::trimesh_topology::find_node(i_vtx, tri2vtx.as_flattened(), i_tri);
    let mut res = vec![];
    loop {
        res.push((i_tri, i_node));
        if !crate::trimesh_topology::move_ccw(&mut i_tri, &mut i_node, usize::MAX, tri2vtx, tri2tri)
        {
            return None;
        }
        if i_tri == i_tri_ini {
            return Some(res);
        }
    }
}

/// Simplify a mesh by collapsing the edges in the ascending order of the quadric error
///
/// Garland and Heckbert, "Surface Simplification Using Quadric Error Metrics", SIGGRAPH 1997.
/// The squared distance to the plane of each triangle is weighted by its area.
///
/// The collapse is rejected if a triangle around the edge rotates too much (e.g., flips), or if
/// [`crate::trimesh_topology::collapse_edge`] rejects it. The vertices on the boundary do not move
/// and the edges connected to them are not collapsed.
///
/// The simplification stops when the number of triangles is `num_tri_target` or less, or when no
/// more edge can be collapsed, so check `tri2vtx.len()` after the call. The vertices that are
/// merged to the others remain in `vtx2xyz` as unreferenced vertices (`usize::MAX` in `vtx2tri`).
pub fn simplify_quadric_error<T>(
    num_tri_target: usize,
    tri2vtx: &mut Vec<[usize; 3]>,
    tri2tri: &mut Vec<[usize; 3]>,
    vtx2tri: &mut [usize],
    vtx2xyz: &mut [[T; 3]],
) where
    T: num_traits::Float,
{
    assert_eq!(vtx2xyz.len(), vtx2tri.len());
    let num_vtx = vtx2xyz.len();
    let mut vtx2quadric = vec![[T::zero(); 10]; num_vtx];
    for node2vtx in tri2vtx.iter() {
        let [p0, p1, p2] = node2vtx.map(|i_vtx| vtx2xyz[i_vtx]);
        let q = del_geo_core::quadric3::from_tri3(&p0, &p1, &p2);
        for &i_vtx in node2vtx {
            vtx2quadric[i_vtx] = del_geo_core::quadric3::add(&vtx2quadric[i_vtx], &q);
        }
    }
    let mut vtx2version = vec![0usize; num_vtx];
    // A rejected edge may become collapsible after the triangles around it change.
    // Hence, try all the edges again as long as there is a progress.
    loop {
        let num_tri_before = tri2vtx.len();
        let mut heap: std::collections::BinaryHeap<_> =
            crate::edge2vtx::from_triangle_mesh(tri2vtx, num_vtx)
                .iter()
                .map(|&[i0, i1]| {
                    CollapseCandidate::new(i0, i1, &vtx2quadric, &vtx2version, vtx2xyz)
                })
                .collect();
        while tri2vtx.len() > num_tri_target {
            let Some(cand) = heap.pop() else {
                break;
            };
            let (i_vtx0, i_vtx1) = (cand.i_vtx0, cand.i_vtx1);
            if cand.version != [vtx2version[i_vtx0], vtx2version[i_vtx1]] {
                continue; // outdated
            }
            if !try_collapse(&cand, tri2vtx, tri2tri, vtx2tri, vtx2xyz) {
                continue;
            }
            vtx2xyz[i_vtx0] = cand.pos;
            vtx2quadric[i_vtx0] =
                del_geo_core::quadric3::add(&vtx2quadric[i_vtx0], &vtx2quadric[i_vtx1]);
            vtx2version[i_vtx0] += 1;
            vtx2version[i_vtx1] += 1;
            let fan = triangles_around_interior_vertex(i_vtx0, tri2vtx, tri2tri, vtx2tri).unwrap();
            for (i_tri, i_node) in fan {
                let j_vtx = tri2vtx[i_tri][(i_node + 1) % 3];
                heap.push(CollapseCandidate::new(
                    i_vtx0,
                    j_vtx,
                    &vtx2quadric,
                    &vtx2version,
                    vtx2xyz,
                ));
            }
        }
        if tri2vtx.len() <= num_tri_target || tri2vtx.len() == num_tri_before {
            return;
        }
    }
}

/// Collapse the edge if the triangles around it do not rotate too much.
/// The position of the merged vertex is not updated.
fn try_collapse<T>(
    cand: &CollapseCandidate<T>,
    tri2vtx: &mut Vec<[usize; 3]>,
    tri2tri: &mut Vec<[usize; 3]>,
    vtx2tri: &mut [usize],
    vtx2xyz: &[[T; 3]],
) -> bool
where
    T: num_traits::Float,
{
    use del_geo_core::vec3::Vec3;
    let edge = [cand.i_vtx0, cand.i_vtx1];
    // minimum cosine of the angle between the normals before and after the collapse
    let cos_min = T::from(0.2).unwrap();
    for i_vtx in edge {
        let Some(fan) = triangles_around_interior_vertex(i_vtx, tri2vtx, tri2tri, vtx2tri) else {
            return false;
        };
        for (i_tri, _) in fan {
            let node2vtx = tri2vtx[i_tri];
            if edge.iter().all(|i| node2vtx.contains(i)) {
                continue; // this triangle will be deleted
            }
            let [p0, p1, p2] = node2vtx.map(|i| vtx2xyz[i]);
            let [q0, q1, q2] = node2vtx.map(|i| if i == i_vtx { cand.pos } else { vtx2xyz[i] });
            let n_old = del_geo_core::tri3::normal(&p0, &p1, &p2);
            let n_new = del_geo_core::tri3::normal(&q0, &q1, &q2);
            let (len_old, len_new) = (n_old.norm(), n_new.norm());
            if len_new <= T::zero() || n_old.dot(&n_new) < cos_min * len_old * len_new {
                return false;
            }
        }
    }
    let Some((i_tri, i_node, _)) = crate::trimesh_topology::find_edge_by_looking_around_point(
        cand.i_vtx0,
        cand.i_vtx1,
        tri2vtx,
        tri2tri,
        vtx2tri,
    ) else {
        return false;
    };
    // the edge between the nodes `i_node` and `i_node + 1`, where the latter is deleted
    crate::trimesh_topology::collapse_edge(i_tri, (i_node + 2) % 3, tri2vtx, tri2tri, vtx2tri)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trimesh_topology::{assert_consistency, collapse_edge, tri2tri_and_vtx2tri};
    use rand::{RngExt, SeedableRng};

    fn euler_characteristic(tri2vtx: &[[usize; 3]], num_vtx: usize) -> i64 {
        let vtxs: std::collections::HashSet<_> = tri2vtx.as_flattened().iter().collect();
        let num_edge = crate::edge2vtx::from_triangle_mesh(tri2vtx, num_vtx).len();
        vtxs.len() as i64 - num_edge as i64 + tri2vtx.len() as i64
    }

    /// port of the example `203_DynTri3dEdgeCollapses` in delfem2:
    /// collapse randomly chosen edges until the number of triangles becomes about 100
    #[test]
    fn test_collapse_edge() -> anyhow::Result<()> {
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        let (mut tri2vtx, vtx2xyz) = crate::io_wavefront_obj::load_tri_mesh::<_, usize, f64>(
            "../asset/bunny_1k.obj",
            Some(2.0),
        )?;
        let num_vtx = vtx2xyz.len();
        let (mut tri2tri, mut vtx2tri) = tri2tri_and_vtx2tri(&tri2vtx, num_vtx);
        assert_consistency(&tri2vtx, &tri2tri, &vtx2tri);
        assert_triangle_area(&tri2vtx, &vtx2xyz, 1.0e-10);
        let euler = euler_characteristic(&tri2vtx, num_vtx);
        let num_boundary = tri2tri.as_flattened().iter().filter(|&&i| i == usize::MAX);
        let num_boundary = num_boundary.count();
        //
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
        for _ in 0..100_000 {
            if tri2vtx.len() <= 100 {
                break;
            }
            let i_tri = rng.random_range(0..tri2vtx.len());
            let [_, i_vtx_remain, i_vtx_delete] = tri2vtx[i_tri];
            let tri2vtx_old = tri2vtx.clone();
            if collapse_edge(i_tri, 0, &mut tri2vtx, &mut tri2tri, &mut vtx2tri) {
                assert_eq!(tri2vtx.len() + 2, tri2vtx_old.len());
                assert_eq!(vtx2tri[i_vtx_delete], usize::MAX);
                assert_ne!(vtx2tri[i_vtx_remain], usize::MAX);
                assert!(!tri2vtx.as_flattened().contains(&i_vtx_delete));
            } else {
                assert_eq!(tri2vtx, tri2vtx_old);
            }
            assert_consistency(&tri2vtx, &tri2tri, &vtx2tri);
        }
        assert!(tri2vtx.len() <= 100, "{}", tri2vtx.len());
        // the topology is preserved
        assert_eq!(euler_characteristic(&tri2vtx, num_vtx), euler);
        let num_boundary1 = tri2tri.as_flattened().iter().filter(|&&i| i == usize::MAX);
        assert_eq!(num_boundary1.count(), num_boundary);
        // the adjacency is the same as the one built from scratch, i.e., the mesh is manifold
        assert_eq!(tri2tri_and_vtx2tri(&tri2vtx, num_vtx).0, tri2tri);
        crate::io_wavefront_obj::save_tri2vtx_vtx2xyz(
            path_dir_out.join("trimesh3_meshing__collapse_edge.obj"),
            &tri2vtx,
            &vtx2xyz,
        )
    }

    /// the edges that cannot be collapsed
    #[test]
    fn test_collapse_edge_rejected() {
        let tetrahedron = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        let two_triangles = vec![[0, 1, 2], [0, 2, 3]]; // with boundary
        for tri2vtx0 in [tetrahedron, two_triangles] {
            let (tri2tri0, vtx2tri0) = tri2tri_and_vtx2tri(&tri2vtx0, 4);
            for i_tri in 0..tri2vtx0.len() {
                for i_edge in 0..3 {
                    let (mut a, mut b, mut c) =
                        (tri2vtx0.clone(), tri2tri0.clone(), vtx2tri0.clone());
                    assert!(!collapse_edge(i_tri, i_edge, &mut a, &mut b, &mut c));
                    assert_eq!((&a, &b, &c), (&tri2vtx0, &tri2tri0, &vtx2tri0));
                }
            }
        }
    }

    /// insert random points on a planar square and on a sphere
    #[test]
    fn test_insert_point_and_delaunay() -> anyhow::Result<()> {
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        let square = (
            vec![[0, 1, 2], [0, 2, 3]],
            vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
        );
        let sphere = crate::trimesh3_primitive::geodesic_polyhedron(1f64, 2);
        for (name, (mut tri2vtx, mut vtx2xyz)) in [("square", square), ("sphere", sphere)] {
            let (mut tri2tri, mut vtx2tri) = tri2tri_and_vtx2tri(&tri2vtx, vtx2xyz.len());
            let euler = euler_characteristic(&tri2vtx, vtx2xyz.len());
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
            for _ in 0..200 {
                let i_tri = rng.random_range(0..tri2vtx.len());
                let r0 = rng.random_range(0.1..0.5);
                let r1 = rng.random_range(0.1..0.4);
                let i_vtx = insert_point_inside_triangle(
                    i_tri,
                    r0,
                    r1,
                    &mut tri2vtx,
                    &mut tri2tri,
                    &mut vtx2tri,
                    &mut vtx2xyz,
                );
                if name == "sphere" {
                    use del_geo_core::vec3::Vec3;
                    vtx2xyz[i_vtx] = vtx2xyz[i_vtx].normalize();
                }
                delaunay_around_point(i_vtx, &mut tri2vtx, &mut tri2tri, &mut vtx2tri, &vtx2xyz);
                assert_consistency(&tri2vtx, &tri2tri, &vtx2tri);
            }
            assert_eq!(euler_characteristic(&tri2vtx, vtx2xyz.len()), euler);
            assert_eq!(tri2tri_and_vtx2tri(&tri2vtx, vtx2xyz.len()).0, tri2tri);
            // incremental insertion to a Delaunay triangulation makes a Delaunay triangulation
            for i_tri in 0..tri2vtx.len() {
                for i_node in 0..3 {
                    assert!(!should_flip(
                        i_tri, i_node, &tri2vtx, &tri2tri, &vtx2tri, &vtx2xyz
                    ));
                }
            }
            if name == "square" {
                assert!((crate::trimesh3::area(&tri2vtx, &vtx2xyz) - 1.).abs() < 1.0e-10);
            }
            crate::io_wavefront_obj::save_tri2vtx_vtx2xyz(
                path_dir_out.join(format!(
                    "trimesh3_meshing__insert_point_and_delaunay__{name}.obj"
                )),
                &tri2vtx,
                &vtx2xyz,
            )?;
        }
        Ok(())
    }

    #[test]
    fn test_pick() {
        use crate::trimesh3_intersection_ray::{
            intersection_ray_closest_to_point, intersections_ray_bruteforce,
            pick_triangle_by_walking,
        };
        use del_geo_core::vec3::Vec3;
        let (tri2vtx, vtx2xyz) = crate::trimesh3_primitive::geodesic_polyhedron(1f64, 3);
        let (tri2tri, _) = tri2tri_and_vtx2tri(&tri2vtx, vtx2xyz.len());
        let (org, dir) = ([0.11, 0.23, 3.], [0., 0., -0.5]);
        let hits = intersections_ray_bruteforce(&org, &dir, &tri2vtx, &vtx2xyz);
        assert_eq!(hits.len(), 2); // front and back
        let closest = |target: [f64; 3]| {
            let hit = intersection_ray_closest_to_point(&org, &dir, &tri2vtx, &vtx2xyz, &target);
            hit.unwrap()
        };
        let (t_front, i_tri_front) = closest([0., 0., 2.]);
        let (t_back, _) = closest([0., 0., -2.]);
        assert!(t_front < t_back);
        // the rays going away
        assert!(intersections_ray_bruteforce(&org, &[0., 0., 1.], &tri2vtx, &vtx2xyz).is_empty());
        // walk from a triangle near the top of the sphere
        let i_tri_start = (0..tri2vtx.len())
            .find(|&i_tri| tri2vtx[i_tri].iter().all(|&i| vtx2xyz[i][2] > 0.8))
            .unwrap();
        let (i_tri, pos, r) =
            pick_triangle_by_walking(&org, &dir, i_tri_start, &tri2vtx, &tri2tri, &vtx2xyz)
                .unwrap();
        assert_eq!(i_tri, i_tri_front);
        assert!(pos.sub(&org.add(&dir.scale(t_front))).norm() < 1.0e-10);
        assert!((r[0] + r[1] + r[2] - 1.).abs() < 1.0e-10);
    }

    /// mean and maximum distances from points to a mesh
    fn distance_from_points(
        points: &[[f64; 3]],
        tri2vtx: &[[usize; 3]],
        vtx2xyz: &[[f64; 3]],
    ) -> (f64, f64) {
        use del_geo_core::vec3::Vec3;
        let distance = |p: &[f64; 3]| {
            tri2vtx
                .iter()
                .map(|&[i0, i1, i2]| {
                    let (p0, p1, p2) = (&vtx2xyz[i0], &vtx2xyz[i1], &vtx2xyz[i2]);
                    let (q, _, _) = del_geo_core::tri3::nearest_to_point3(p0, p1, p2, p);
                    q.sub(p).norm()
                })
                .fold(f64::MAX, f64::min)
        };
        let dists: Vec<f64> = points.iter().map(distance).collect();
        let mean = dists.iter().sum::<f64>() / dists.len() as f64;
        (mean, dists.into_iter().fold(0., f64::max))
    }

    /// the shape is much closer to the original than the one by the random edge collapses
    #[test]
    fn test_simplify_quadric_error() -> anyhow::Result<()> {
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        let (tri2vtx0, vtx2xyz0) = crate::io_wavefront_obj::load_tri_mesh::<_, usize, f64>(
            "../asset/bunny_1k.obj",
            Some(2.0),
        )?;
        let num_vtx = vtx2xyz0.len();
        let (tri2tri0, vtx2tri0) = tri2tri_and_vtx2tri(&tri2vtx0, num_vtx);
        let (mean_rand, max_rand) = {
            let (mut a, mut b, mut c) = (tri2vtx0.clone(), tri2tri0.clone(), vtx2tri0.clone());
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
            while a.len() > 100 {
                collapse_edge(rng.random_range(0..a.len()), 0, &mut a, &mut b, &mut c);
            }
            distance_from_points(&vtx2xyz0, &a, &vtx2xyz0)
        };
        let (mut tri2vtx, mut tri2tri, mut vtx2tri, mut vtx2xyz) =
            (tri2vtx0.clone(), tri2tri0, vtx2tri0, vtx2xyz0.clone());
        let mut mean_prev = 0.;
        for num_tri_target in [500, 200, 100] {
            simplify_quadric_error(
                num_tri_target,
                &mut tri2vtx,
                &mut tri2tri,
                &mut vtx2tri,
                &mut vtx2xyz,
            );
            assert_eq!(tri2vtx.len(), num_tri_target);
            assert_consistency(&tri2vtx, &tri2tri, &vtx2tri);
            assert_eq!(tri2tri_and_vtx2tri(&tri2vtx, num_vtx).0, tri2tri);
            assert_eq!(
                euler_characteristic(&tri2vtx, num_vtx),
                euler_characteristic(&tri2vtx0, num_vtx)
            );
            let (mean, max) = distance_from_points(&vtx2xyz0, &tri2vtx, &vtx2xyz);
            println!("{num_tri_target} triangles: mean {mean}, max {max}");
            assert!(mean > mean_prev);
            mean_prev = mean;
            crate::io_wavefront_obj::save_tri2vtx_vtx2xyz(
                path_dir_out.join(format!(
                    "trimesh3_meshing__simplify_quadric_error__{num_tri_target}.obj"
                )),
                &tri2vtx,
                &vtx2xyz,
            )?;
        }
        let (mean, max) = distance_from_points(&vtx2xyz0, &tri2vtx, &vtx2xyz);
        println!("random collapse: mean {mean_rand}, max {max_rand}");
        assert!(mean < mean_rand * 0.4, "{mean} {mean_rand}");
        assert!(max < max_rand * 0.6, "{max} {max_rand}");
        Ok(())
    }

    /// the faces of a subdivided icosahedron are flat, so the icosahedron is restored without error
    #[test]
    fn test_simplify_quadric_error_icosahedron() {
        let (tri2vtx0, vtx2xyz0) = crate::trimesh3_primitive::icosahedron(1f64);
        let (mut tri2vtx, mut vtx2xyz) = (tri2vtx0.clone(), vtx2xyz0.clone());
        for _ in 0..3 {
            (tri2vtx, vtx2xyz) = crate::trimesh::subdivide(&tri2vtx, &vtx2xyz);
        }
        let (mut tri2tri, mut vtx2tri) = tri2tri_and_vtx2tri(&tri2vtx, vtx2xyz.len());
        simplify_quadric_error(20, &mut tri2vtx, &mut tri2tri, &mut vtx2tri, &mut vtx2xyz);
        assert_consistency(&tri2vtx, &tri2tri, &vtx2tri);
        assert_eq!(tri2vtx.len(), 20);
        let (_, max) = distance_from_points(&vtx2xyz0, &tri2vtx, &vtx2xyz);
        assert!(max < 1.0e-6, "{max}");
        let area0 = crate::trimesh3::area(&tri2vtx0, &vtx2xyz0);
        assert!((crate::trimesh3::area(&tri2vtx, &vtx2xyz) - area0).abs() < 1.0e-6);
    }

    /// the boundary is preserved and the simplification stops before the target
    #[test]
    fn test_simplify_quadric_error_boundary() {
        let (mut tri2vtx, mut vtx2xyz) = (
            vec![[0, 1, 2], [0, 2, 3]],
            vec![[0f64, 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
        );
        for _ in 0..3 {
            (tri2vtx, vtx2xyz) = crate::trimesh::subdivide(&tri2vtx, &vtx2xyz);
        }
        let num_tri0 = tri2vtx.len();
        let vtx2xyz0 = vtx2xyz.clone();
        let (mut tri2tri, mut vtx2tri) = tri2tri_and_vtx2tri(&tri2vtx, vtx2xyz.len());
        simplify_quadric_error(0, &mut tri2vtx, &mut tri2tri, &mut vtx2tri, &mut vtx2xyz);
        assert_consistency(&tri2vtx, &tri2tri, &vtx2tri);
        assert!(!tri2vtx.is_empty() && tri2vtx.len() < num_tri0 / 2);
        assert!((crate::trimesh3::area(&tri2vtx, &vtx2xyz) - 1.).abs() < 1.0e-10);
        for (p0, p1) in vtx2xyz0.iter().zip(&vtx2xyz) {
            if p0[..2].iter().any(|&v| v == 0. || v == 1.) {
                assert_eq!(p0, p1);
            }
        }
    }
}
