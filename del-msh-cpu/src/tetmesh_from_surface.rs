//! Tetrahedralization of the inside of a closed 3D triangle mesh
//!
//! 1. Make the Delaunay tetrahedralization of the vertices. Some of the edges and the triangles of the
//!    surface may be missing in it.
//! 2. Recover the missing edges, and then the missing triangles, by the flips that decrease the number
//!    of the intersections. If there is no such flip, flips that do not decrease the number are applied
//!    at random.
//! 3. If some of them cannot be recovered, split the edges of the surface there at their midpoints
//!    without changing the part that is already recovered, and go back to 2. The diagonals inside an
//!    input triangle are chosen freely, because they do not change the shape of the surface.
//! 4. Remove the tetrahedra outside the surface.
//!
//! The vertices inside the surface can be added by [`add_interior_vertices`] to improve the quality,
//! and the tetrahedra with almost zero volume can be removed by [`remove_flat_tets`].
//!
//! All the intersections are tested with the exact signs by [`del_geo_core::tet::orientation`].

use crate::tetmesh_meshing::{face2vtx, to_f64};
use del_geo_core::tet::EDGE2NODE;
use rand::{RngExt, SeedableRng};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Number of the flips to recover one edge or triangle before giving up
const MAX_FLIP: usize = 30;
/// Thresholds to add a vertex in [`add_interior_vertices`]. They are relative to the target length of
/// the edges. With this radius, the average length of the edges is close to the target length
const MIN_RADIUS: f64 = 0.8;
const MIN_DISTANCE_TO_VTX: f64 = 0.7;
const MIN_DISTANCE_TO_SURFACE: f64 = 0.4;
/// Edges with more tetrahedra around them are not flipped, because it takes long
const MAX_RING: usize = 12;

fn sorted<const N: usize>(mut vtxs: [usize; N]) -> [usize; N] {
    vtxs.sort_unstable();
    vtxs
}

fn tri2edges(&[i0, i1, i2]: &[usize; 3]) -> [[usize; 2]; 3] {
    [[i0, i1], [i1, i2], [i2, i0]]
}

/// Part of the surface to be recovered
#[derive(Clone, Copy)]
enum Target {
    Edge([usize; 2]),
    /// the three edges must be in the mesh
    Tri([usize; 3]),
}

/// Change of the topology to recover the surface
struct Flip {
    tets: Vec<usize>,
    new2vtx: Vec<[usize; 4]>,
    /// increase of the number of the intersections
    /// (plus a small random number to choose one from the flips with the same number)
    score: f64,
}

/// Mesh during the recovery of the surface
struct Recovery {
    tet2vtx: Vec<[usize; 4]>,
    tet2tet: Vec<[usize; 4]>,
    vtx2tet: Vec<usize>,
    vtx2xyz: Vec<[f64; 3]>,
    /// edges of the surface, which must not be removed by the flips
    edges: HashSet<[usize; 2]>,
    /// triangles of the surface, which must not be removed by the flips
    tris: HashSet<[usize; 3]>,
    rng: rand::rngs::StdRng,
}

impl Recovery {
    fn orientation(&self, node2vtx: [usize; 4]) -> i32 {
        let [p0, p1, p2, p3] = node2vtx.map(|i_vtx| &self.vtx2xyz[i_vtx]);
        del_geo_core::tet::orientation(p0, p1, p2, p3)
    }

    /// Whether a segment intersects a triangle including its boundary.
    /// `false` if the segment is on the plane of the triangle
    fn is_intersect(&self, [a, b]: [usize; 2], [i0, i1, i2]: [usize; 3]) -> bool {
        let sign_a = self.orientation([i0, i1, i2, a]);
        let sign_b = self.orientation([i0, i1, i2, b]);
        if sign_a * sign_b > 0 || (sign_a == 0 && sign_b == 0) {
            return false;
        }
        let signs = [[i0, i1], [i1, i2], [i2, i0]].map(|[i, j]| self.orientation([a, b, i, j]));
        signs.iter().all(|&s| s >= 0) || signs.iter().all(|&s| s <= 0)
    }

    /// Whether a tetrahedron including its boundary touches the segment between two vertices
    /// excluding its both ends. `false` if the segment is an edge of the tetrahedron
    fn is_touching(&self, node2vtx: &[usize; 4], [a, b]: [usize; 2]) -> bool {
        let node_a = node2vtx.iter().position(|&i| i == a);
        let node_b = node2vtx.iter().position(|&i| i == b);
        let (node, other) = match (node_a, node_b) {
            (Some(_), Some(_)) => return false,
            (Some(node), None) => (node, b),
            (None, Some(node)) => (node, a),
            (None, None) => {
                // if the segment is on the plane of a face, it intersects another face
                return (0..4).any(|i| self.is_intersect([a, b], face2vtx(node2vtx, i)));
            }
        };
        // the other end is inside the cone made by the three faces around the node
        (0..4).filter(|&i| i != node).all(|i| {
            let [i0, i1, i2] = face2vtx(node2vtx, i);
            self.orientation([other, i0, i1, i2]) >= 0
        })
    }

    /// whether an edge of the mesh goes through a triangle whose edges are in the mesh
    fn is_piercing(&self, edge: [usize; 2], tri: [usize; 3]) -> bool {
        !edge.iter().any(|i| tri.contains(i)) && self.is_intersect(edge, tri)
    }

    fn tets_around_vtx(&self, i_vtx: usize) -> Vec<usize> {
        let is_around = |i_tet: usize| self.tet2vtx[i_tet].contains(&i_vtx);
        self.connected_tets(vec![self.vtx2tet[i_vtx]], is_around)
    }

    /// Tetrahedra that satisfy a condition and that are connected with `seeds`
    fn connected_tets(&self, mut seeds: Vec<usize>, cond: impl Fn(usize) -> bool) -> Vec<usize> {
        seeds.retain(|&i_tet| cond(i_tet));
        let mut is_visited: HashSet<usize> = seeds.iter().cloned().collect();
        let mut i_seed = 0;
        while i_seed < seeds.len() {
            for j_tet in self.tet2tet[seeds[i_seed]] {
                if j_tet != usize::MAX && is_visited.insert(j_tet) && cond(j_tet) {
                    seeds.push(j_tet);
                }
            }
            i_seed += 1;
        }
        seeds
    }

    /// Tetrahedra that intersect the target. This is empty if the target is in the mesh
    fn obstacles(&self, target: Target) -> Vec<usize> {
        match target {
            Target::Edge([a, b]) => {
                let tets = self.tets_around_vtx(a);
                if tets.iter().any(|&i_tet| self.tet2vtx[i_tet].contains(&b)) {
                    return vec![];
                }
                self.connected_tets(tets, |i_tet| self.is_touching(&self.tet2vtx[i_tet], [a, b]))
            }
            Target::Tri(tri) => {
                let mut tets = self.tets_around_vtx(tri[0]);
                let has = |i_tet: usize, i: usize| self.tet2vtx[i_tet].contains(&i);
                tets.retain(|&i_tet| has(i_tet, tri[1]));
                if tets.iter().any(|&i_tet| has(i_tet, tri[2])) {
                    return vec![];
                }
                self.connected_tets(tets, |i_tet| {
                    EDGE2NODE
                        .iter()
                        .any(|e| self.is_piercing(e.map(|i| self.tet2vtx[i_tet][i]), tri))
                })
            }
        }
    }

    /// whether an edge of the surface goes through a triangle whose edges are in the mesh
    fn is_pierced_by_surface(&self, tri: [usize; 3]) -> bool {
        self.obstacles(Target::Tri(tri)).iter().any(|&i_tet| {
            EDGE2NODE
                .map(|e| e.map(|i| self.tet2vtx[i_tet][i]))
                .into_iter()
                .any(|e| self.edges.contains(&sorted(e)) && self.is_piercing(e, tri))
        })
    }

    /// whether a missing edge goes across an edge of the surface that is in the mesh
    fn is_crossing_surface(&self, edge: [usize; 2]) -> bool {
        self.obstacles(Target::Edge(edge)).iter().any(|&i_tet| {
            let node2vtx = &self.tet2vtx[i_tet];
            EDGE2NODE.iter().any(|&[i, j]| {
                let other = [node2vtx[i], node2vtx[j]];
                self.edges.contains(&sorted(other))
                    && !other.iter().any(|i_vtx| edge.contains(i_vtx))
                    && self.orientation([edge[0], edge[1], other[0], other[1]]) == 0
                    // as they are on a plane, this tests the intersection with the other edge
                    && (0..4)
                        .filter(|&k| k != i && k != j)
                        .any(|k| self.is_intersect(edge, [other[0], other[1], node2vtx[k]]))
            })
        })
    }

    /// number of the intersections that are counted for each tetrahedron
    fn count_tets(&self, tets: &[[usize; 4]], target: Target) -> f64 {
        match target {
            Target::Edge(edge) => tets.iter().filter(|t| self.is_touching(t, edge)).count() as f64,
            Target::Tri(_) => 0.,
        }
    }

    /// number of the intersections that are counted for each edge
    fn count_edge(&self, edge: [usize; 2], target: Target) -> f64 {
        match target {
            Target::Edge(_) => 0.,
            Target::Tri(tri) => self.is_piercing(edge, tri) as usize as f64,
        }
    }

    /// 2-3 flip
    fn face_flip(&self, i_tet: usize, i_face: usize, target: Target) -> Option<Flip> {
        let j_tet = self.tet2tet[i_tet][i_face];
        let tri = face2vtx(&self.tet2vtx[i_tet], i_face);
        if j_tet == usize::MAX || self.tris.contains(&sorted(tri)) {
            return None;
        }
        let i_vtx = self.tet2vtx[i_tet][i_face];
        let j_vtx = *self.tet2vtx[j_tet].iter().find(|i| !tri.contains(i))?;
        let new2vtx = tri2edges(&tri).map(|[k, l]| [i_vtx, j_vtx, k, l]);
        if new2vtx.iter().any(|&t| self.orientation(t) <= 0) {
            return None;
        }
        let old2vtx = [i_tet, j_tet].map(|i| self.tet2vtx[i]);
        Some(Flip {
            score: self.count_tets(&new2vtx, target) + self.count_edge([i_vtx, j_vtx], target)
                - self.count_tets(&old2vtx, target),
            tets: vec![i_tet, j_tet],
            new2vtx: new2vtx.to_vec(),
        })
    }

    /// removal of an edge
    fn edge_flip(&self, i_tet: usize, [i, j]: [usize; 2], target: Target) -> Option<Flip> {
        let ring = crate::tetmesh::edge_ring(i_tet, i, j, &self.tet2vtx, &self.tet2tet)?;
        let num = ring.vtxs.len();
        if num > MAX_RING || self.edges.contains(&sorted(ring.edge2vtx)) {
            return None;
        }
        let tets_of_triangle = |i: usize, j: usize, k: usize| {
            let [i, j, k] = [i, j, k].map(|i| ring.vtxs[i]);
            [[ring.edge2vtx[0], i, j, k], [ring.edge2vtx[1], k, j, i]]
        };
        let (count_new, triangles) = crate::tetmesh_meshing::triangulate_polygon(
            num,
            0.,
            |a, b| a + b,
            |i, j, k| {
                let tets = tets_of_triangle(i, j, k);
                if tets.iter().any(|&t| self.orientation(t) <= 0) {
                    return None;
                }
                // `(i, k)` is counted by the triangle on the other side
                let count_edges: f64 = [[i, j], [j, k]]
                    .into_iter()
                    .filter(|[i, j]| j - i > 1)
                    .map(|e| self.count_edge(e.map(|i| ring.vtxs[i]), target))
                    .sum();
                Some(self.count_tets(&tets, target) + count_edges)
            },
        )?;
        let old2vtx: Vec<[usize; 4]> = ring.tets.iter().map(|&i| self.tet2vtx[i]).collect();
        Some(Flip {
            score: count_new
                - self.count_tets(&old2vtx, target)
                - self.count_edge(ring.edge2vtx, target),
            tets: ring.tets,
            new2vtx: triangles
                .into_iter()
                .flat_map(|[i, j, k]| tets_of_triangle(i, j, k))
                .collect(),
        })
    }

    fn replace(&mut self, tets: &[usize], new2vtx: &[[usize; 4]]) {
        crate::tetmesh::replace_tets(
            tets,
            new2vtx,
            &mut self.tet2vtx,
            &mut self.tet2tet,
            &mut self.vtx2tet,
        );
    }

    /// Recover an edge or a triangle by the flips. The mesh does not change if this fails
    ///
    /// # Returns
    /// whether the target is in the mesh
    fn recover(&mut self, target: Target) -> bool {
        // vertices of the tetrahedra before and after each flip
        let mut history: Vec<[Vec<[usize; 4]>; 2]> = vec![];
        for _ in 0..MAX_FLIP {
            let tets = self.obstacles(target);
            if tets.is_empty() {
                return true;
            }
            let mut flips = vec![];
            let mut is_visited = HashSet::new();
            for i_tet in tets {
                for e in EDGE2NODE {
                    if is_visited.insert(sorted(e.map(|i| self.tet2vtx[i_tet][i]))) {
                        flips.extend(self.edge_flip(i_tet, e, target));
                    }
                }
                flips.extend((0..4).filter_map(|i| self.face_flip(i_tet, i, target)));
            }
            for flip in &mut flips {
                flip.score += self.rng.random_range(0. ..0.5);
            }
            let Some(flip) = flips.into_iter().min_by(|a, b| a.score.total_cmp(&b.score)) else {
                break;
            };
            let old2vtx = flip.tets.iter().map(|&i| self.tet2vtx[i]).collect();
            self.replace(&flip.tets, &flip.new2vtx);
            history.push([old2vtx, flip.new2vtx]);
        }
        if self.obstacles(target).is_empty() {
            return true;
        }
        // The flips that are not useful make the mesh around here worse
        while let Some([old2vtx, new2vtx]) = history.pop() {
            let tets: Vec<usize> = new2vtx
                .iter()
                .map(|node2vtx| {
                    let tets = self.tets_around_vtx(node2vtx[0]);
                    let is_same = |&&i: &&usize| sorted(self.tet2vtx[i]) == sorted(*node2vtx);
                    *tets.iter().find(is_same).unwrap()
                })
                .collect();
            self.replace(&tets, &old2vtx);
        }
        false
    }

    /// Recover edges or triangles
    ///
    /// # Returns
    /// those that cannot be recovered
    fn recover_all(&mut self, mut targets: Vec<Target>) -> Vec<Target> {
        // An edge may be recovered later, because the flips are random and the mesh around it is
        // changed for the other edges
        for _ in 0..3 {
            targets.retain(|&target| !self.recover(target));
        }
        targets
    }

    /// Insert a vertex without removing the edges and the triangles of the surface
    ///
    /// This is the Bowyer-Watson algorithm, where the cavity is reduced to keep them.
    ///
    /// # Returns
    /// error if the vertex is on a part of the surface or on another vertex
    fn add_vertex(&mut self, p: [f64; 3]) -> anyhow::Result<usize> {
        let i_vtx = self.vtx2xyz.len();
        let i_tet_in = crate::tetmesh_meshing::find_tet_including_point(
            &p,
            0,
            &self.tet2vtx,
            &self.tet2tet,
            &self.vtx2xyz,
        );
        let i_tet_in = i_tet_in.expect("the super tetrahedron includes all the vertices");
        self.vtx2xyz.push(p);
        self.vtx2tet.push(usize::MAX);
        let (cavity, faces) = self.find_cavity(i_vtx, i_tet_in)?;
        self.fill_cavity(i_vtx, &cavity, &faces);
        Ok(i_vtx)
    }

    /// connect a vertex to the faces of the cavity
    fn fill_cavity(&mut self, i_vtx: usize, cavity: &[usize], faces: &[[usize; 3]]) {
        let new2vtx: Vec<[usize; 4]> = faces
            .iter()
            .map(|&[i0, i1, i2]| [i_vtx, i0, i1, i2])
            .collect();
        self.replace(cavity, &new2vtx);
    }

    /// Tetrahedra to be removed when a vertex is inserted, and the faces around them
    ///
    /// * `i_tet_in` - tetrahedron including the vertex
    ///
    /// # Returns
    /// error if the vertex is on a part of the surface or on another vertex
    fn find_cavity(
        &self,
        i_vtx: usize,
        i_tet_in: usize,
    ) -> anyhow::Result<(Vec<usize>, Vec<[usize; 3]>)> {
        let p = self.vtx2xyz[i_vtx];
        let side = |i_tet: usize, i_face: usize| {
            let [i0, i1, i2] = face2vtx(&self.tet2vtx[i_tet], i_face);
            self.orientation([i_vtx, i0, i1, i2])
        };
        let is_locked = |i_tet: usize, i_face: usize| {
            self.tris
                .contains(&sorted(face2vtx(&self.tet2vtx[i_tet], i_face)))
        };
        // Tetrahedra including the vertex. There are more than one if it is on a face or on an edge
        let core = self.connected_tets(vec![i_tet_in], |i_tet| {
            (0..4).all(|i_face| side(i_tet, i_face) >= 0)
        });
        let is_in_sphere = |i_tet: usize| {
            let [q0, q1, q2, q3] = self.tet2vtx[i_tet].map(|i| &self.vtx2xyz[i]);
            del_geo_core::tet::insphere(q0, q1, q2, q3, &p) > 0
        };
        let edges_of = |i_tet: usize| EDGE2NODE.map(|e| sorted(e.map(|i| self.tet2vtx[i_tet][i])));
        let mut excluded = HashSet::<usize>::new();
        loop {
            let mut cavity = core.clone();
            let mut is_inside: HashSet<usize> = core.iter().cloned().collect();
            let mut i_cavity = 0;
            while i_cavity < cavity.len() {
                let i_tet = cavity[i_cavity];
                i_cavity += 1;
                for (i_face, &j_tet) in self.tet2tet[i_tet].iter().enumerate() {
                    if j_tet != usize::MAX
                        && !is_inside.contains(&j_tet)
                        && !excluded.contains(&j_tet)
                        && !is_locked(i_tet, i_face)
                        && is_in_sphere(j_tet)
                    {
                        is_inside.insert(j_tet);
                        cavity.push(j_tet);
                    }
                }
            }
            // Tetrahedra that must not be in the cavity, because a face is not visible from the
            // vertex, or because a part of the surface is removed
            let mut wrong = HashSet::new();
            let mut faces = vec![];
            let mut edges_boundary = HashSet::new();
            for &i_tet in &cavity {
                for (i_face, j_tet) in self.tet2tet[i_tet].iter().enumerate() {
                    if !is_inside.contains(j_tet) {
                        let tri = face2vtx(&self.tet2vtx[i_tet], i_face);
                        edges_boundary.extend(tri2edges(&tri).map(sorted));
                        faces.push(tri);
                        if side(i_tet, i_face) <= 0 {
                            wrong.insert(i_tet);
                        }
                    } else if is_locked(i_tet, i_face) {
                        wrong.extend([i_tet, *j_tet]);
                    }
                }
            }
            for &i_tet in &cavity {
                if edges_of(i_tet)
                    .iter()
                    .any(|e| self.edges.contains(e) && !edges_boundary.contains(e))
                {
                    wrong.insert(i_tet);
                }
            }
            if wrong.is_empty() {
                return Ok((cavity, faces));
            }
            let num_excluded = excluded.len();
            excluded.extend(wrong.into_iter().filter(|i_tet| !core.contains(i_tet)));
            // the surface goes through the tetrahedra including the vertex
            anyhow::ensure!(
                excluded.len() > num_excluded,
                "the surface intersects with itself"
            );
        }
    }

    fn squared_length(&self, [i, j]: [usize; 2]) -> f64 {
        use del_geo_core::vec3::Vec3;
        self.vtx2xyz[i].sub(&self.vtx2xyz[j]).squared_norm()
    }

    /// Target length of the edges at a point, which is interpolated from the vertices of the faces around
    /// it. `None` if the point is too close to the vertices or to the surface
    fn length_if_far(&self, p: &[f64; 3], faces: &[[usize; 3]], vtx2length: &[f64]) -> Option<f64> {
        use del_geo_core::vec3::Vec3;
        let (mut sum_weight, mut sum, mut min_distance) = (0., 0., f64::MAX);
        for &i_vtx in faces.as_flattened() {
            let distance = p.sub(&self.vtx2xyz[i_vtx]).norm();
            // the vertices far from the point are less important
            let weight = 1. / (distance * distance);
            sum_weight += weight;
            sum += weight * vtx2length[i_vtx];
            min_distance = min_distance.min(distance);
        }
        let length = sum / sum_weight;
        let is_far_from_surface = |tri: &[usize; 3]| {
            let [q0, q1, q2] = tri.map(|i| &self.vtx2xyz[i]);
            let area = del_geo_core::tri3::area(q0, q1, q2);
            let volume = del_geo_core::tet::volume(p, q0, q1, q2);
            3. * volume > MIN_DISTANCE_TO_SURFACE * length * area
        };
        let is_far = min_distance > MIN_DISTANCE_TO_VTX * length
            && faces
                .iter()
                .filter(|tri| self.tris.contains(&sorted(**tri)))
                .all(is_far_from_surface);
        is_far.then_some(length)
    }

    /// Find the tetrahedron including a point by walking from `i_tet`.
    /// `None` if it goes across the surface
    fn walk_inside(&self, p: &[f64; 3], mut i_tet: usize) -> Option<usize> {
        for i_step in 0..self.tet2vtx.len() {
            // change the order of the faces at each step to avoid walking in a loop
            let next = (0..4).map(|i| (i + i_step) % 4).find(|&i_face| {
                let [q0, q1, q2] = face2vtx(&self.tet2vtx[i_tet], i_face).map(|i| &self.vtx2xyz[i]);
                del_geo_core::tet::orientation(p, q0, q1, q2) < 0
            });
            let Some(i_face) = next else {
                return Some(i_tet);
            };
            if self
                .tris
                .contains(&sorted(face2vtx(&self.tet2vtx[i_tet], i_face)))
            {
                return None;
            }
            i_tet = self.tet2tet[i_tet][i_face];
        }
        None
    }
}

/// Split an edge of a surface. The new vertex is `i_vtx`
///
/// * `tri2parent` - index of the input triangle that includes each triangle
fn split_edge(
    tri2vtx: &mut Vec<[usize; 3]>,
    tri2parent: &mut Vec<usize>,
    [a, b]: [usize; 2],
    i_vtx: usize,
) {
    for i_tri in 0..tri2vtx.len() {
        let tri = tri2vtx[i_tri];
        if tri.contains(&a) && tri.contains(&b) {
            tri2vtx[i_tri] = tri.map(|i| if i == a { i_vtx } else { i });
            tri2vtx.push(tri.map(|i| if i == b { i_vtx } else { i }));
            tri2parent.push(tri2parent[i_tri]);
        }
    }
}

fn tris_around_edge(edge: [usize; 2], tri2vtx: &[[usize; 3]]) -> Vec<usize> {
    let is_around = |&i_tri: &usize| edge.iter().all(|i_vtx| tri2vtx[i_tri].contains(i_vtx));
    (0..tri2vtx.len()).filter(is_around).collect()
}

/// Index of the input triangle if the edge goes through the inside of it
fn parent_including(
    edge: [usize; 2],
    tri2vtx: &[[usize; 3]],
    tri2parent: &[usize],
) -> Option<usize> {
    match tris_around_edge(edge, tri2vtx)[..] {
        [i_tri, j_tri] if tri2parent[i_tri] == tri2parent[j_tri] => Some(tri2parent[i_tri]),
        _ => None,
    }
}

/// Flip of the edge between two triangles on a plane
struct FlipOnPlane {
    new2vtx: [[usize; 3]; 2],
    /// the current edge (sorted)
    edge_old: [usize; 2],
    /// the new edge (sorted)
    edge_new: [usize; 2],
    /// Sum of the cotangents of the angles opposite to the current edge.
    /// This is negative if the edge is not Delaunay
    cot_sum: f64,
}

/// `None` if the triangles do not share an edge, or if their union is not strictly convex
fn flip_on_plane(tri0: [usize; 3], tri1: [usize; 3], vtx2xyz: &[[f64; 3]]) -> Option<FlipOnPlane> {
    use del_geo_core::vec3::Vec3;
    let i = (0..3).find(|&i| !tri1.contains(&tri0[i]))?;
    let j = (0..3).find(|&j| !tri0.contains(&tri1[j]))?;
    let [a, b, c, d] = [tri0[i], tri0[(i + 1) % 3], tri0[(i + 2) % 3], tri1[j]];
    if tri1[(j + 1) % 3] != c || tri1[(j + 2) % 3] != b {
        return None;
    }
    let cot_of = |i: usize, tri: [usize; 3]| {
        let [p0, p1, p2] = tri.map(|i| &vtx2xyz[i]);
        del_geo_core::tri3::cot(p0, p1, p2)[i]
    };
    let new2vtx = [[a, b, d], [a, d, c]];
    let [n0, n1, n2] = [tri0, new2vtx[0], new2vtx[1]].map(|tri| {
        let [p0, p1, p2] = tri.map(|i| &vtx2xyz[i]);
        del_geo_core::tri3::normal(p0, p1, p2)
    });
    // the height of the new triangles must not be zero with the rounding error
    let eps = 1.0e-10 * n0.norm();
    let is_convex = n0.dot(&n1) > eps * n0.norm() && n0.dot(&n2) > eps * n0.norm();
    is_convex.then(|| FlipOnPlane {
        new2vtx,
        edge_old: sorted([b, c]),
        edge_new: sorted([a, d]),
        cot_sum: cot_of(i, tri0) + cot_of(j, tri1),
    })
}

/// Flip the edges inside each input triangle to satisfy the 2D Delaunay condition
///
/// This does not change the shape of the surface. Without this, the triangles may get thinner endlessly
/// by splitting the edges, and they are difficult to recover.
///
/// * `edges_fixed` - edges that are already in the tetrahedral mesh, which are not flipped
fn flip_edges_on_surface(
    tri2vtx: &mut [[usize; 3]],
    tri2parent: &[usize],
    vtx2xyz: &[[f64; 3]],
    edges_fixed: &HashSet<[usize; 2]>,
) {
    let mut parent2tris = BTreeMap::<usize, Vec<usize>>::new();
    for (i_tri, &i_parent) in tri2parent.iter().enumerate() {
        parent2tris.entry(i_parent).or_default().push(i_tri);
    }
    for tris in parent2tris.values().filter(|tris| tris.len() > 1) {
        // the limit is for the case where the flips do not finish by the rounding error
        for _ in 0..tris.len() * 10 {
            let mut is_changed = false;
            for (i, &i_tri) in tris.iter().enumerate() {
                for &j_tri in &tris[i + 1..] {
                    let Some(flip) = flip_on_plane(tri2vtx[i_tri], tri2vtx[j_tri], vtx2xyz) else {
                        continue;
                    };
                    // the sum of the angles opposite to the edge is larger than 180 degrees
                    if flip.cot_sum < -1.0e-10 && !edges_fixed.contains(&flip.edge_old) {
                        [tri2vtx[i_tri], tri2vtx[j_tri]] = flip.new2vtx;
                        is_changed = true;
                    }
                }
            }
            if !is_changed {
                break;
            }
        }
    }
}

/// Tetrahedra on the inner side of a closed surface, whose triangles are all in the mesh
fn tets_inside(
    tri2vtx: &[[usize; 3]],
    tet2vtx: &[[usize; 4]],
    tet2tet: &[[usize; 4]],
) -> anyhow::Result<Vec<[usize; 4]>> {
    // the vertices from the smallest one without changing the direction of the normal
    let rotated = |[i0, i1, i2]: [usize; 3]| {
        let i_min = i0.min(i1).min(i2);
        match i_min {
            _ if i_min == i0 => [i0, i1, i2],
            _ if i_min == i1 => [i1, i2, i0],
            _ => [i2, i0, i1],
        }
    };
    let tris: HashSet<[usize; 3]> = tri2vtx.iter().map(|&tri| rotated(tri)).collect();
    // `Some(true)` if the tetrahedron is on the inner side
    let side = |i_tet: usize, i_face: usize| {
        let [i0, i1, i2] = face2vtx(&tet2vtx[i_tet], i_face);
        match (
            tris.contains(&rotated([i0, i1, i2])),
            tris.contains(&rotated([i0, i2, i1])),
        ) {
            (true, _) => Some(true),
            (_, true) => Some(false),
            _ => None,
        }
    };
    let mut tet2is_inside = vec![false; tet2vtx.len()];
    let mut stack = vec![];
    for (i_tet, is_inside) in tet2is_inside.iter_mut().enumerate() {
        if (0..4).any(|i_face| side(i_tet, i_face) == Some(true)) {
            *is_inside = true;
            stack.push(i_tet);
        }
    }
    while let Some(i_tet) = stack.pop() {
        for (i_face, &j_tet) in tet2tet[i_tet].iter().enumerate() {
            match side(i_tet, i_face) {
                Some(true) => continue,
                Some(false) => anyhow::bail!("the orientation of the surface is inconsistent"),
                None => {}
            }
            if j_tet == usize::MAX {
                anyhow::bail!("the normal of the surface is not outward");
            }
            if !tet2is_inside[j_tet] {
                tet2is_inside[j_tet] = true;
                stack.push(j_tet);
            }
        }
    }
    Ok(tet2vtx
        .iter()
        .zip(tet2is_inside)
        .filter_map(|(&node2vtx, is_inside)| is_inside.then_some(node2vtx))
        .collect())
}

/// Tetrahedral mesh made by [`tetrahedralize`]
pub struct TetMeshFromSurface<T> {
    /// vertices of the tetrahedra, whose volumes are positive
    pub tet2vtx: Vec<[usize; 4]>,
    /// The input vertices come first, and the vertices added on the edges of the surface follow.
    /// The vertices added by [`add_interior_vertices`] are at the end
    pub vtx2xyz: Vec<[T; 3]>,
    /// The surface, which is the boundary of the tetrahedral mesh.
    /// The triangles are different from the input only if there are added vertices, or if
    /// [`remove_flat_tets`] is called
    pub tri2vtx: Vec<[usize; 3]>,
}

/// Tetrahedralize the inside of a closed surface
///
/// * `tri2vtx` - Triangles with outward normals. There can be multiple components, and a cavity is
///   represented by a component whose normal is toward the inside of the cavity
/// * `vtx2xyz` - Vertices. Those that are not in `tri2vtx` are used as the vertices inside the mesh.
///   They are unreferenced in the result if they are outside the surface.
/// * `max_split` - maximum number of the repetitions of splitting the edges of the surface. Ten is
///   enough in most of the cases. The surface is not changed if this is zero.
///
/// No vertex is added inside the surface, so the quality of the mesh is low if `vtx2xyz` has only
/// the vertices on the surface. To improve it, use [`remove_flat_tets`], [`add_interior_vertices`],
/// [`crate::tetmesh_meshing::reconnect_and_smooth`], and [`remove_flat_tets`] again.
///
/// # Returns
/// error if the surface is not closed, if it intersects with itself, if there are vertices at the same
/// position, or if `max_split` is not enough
pub fn tetrahedralize<T>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[T; 3]],
    max_split: usize,
) -> anyhow::Result<TetMeshFromSurface<T>>
where
    T: num_traits::Float,
{
    // number of the edges in each direction must be the same
    let mut edge2count = HashMap::<[usize; 2], i32>::new();
    for tri in tri2vtx {
        anyhow::ensure!(
            tri.iter().all(|&i_vtx| i_vtx < vtx2xyz.len()),
            "the index of a vertex is out of range"
        );
        for e in tri2edges(tri) {
            anyhow::ensure!(e[0] != e[1], "there is a degenerate triangle");
            *edge2count.entry(sorted(e)).or_default() += if e[0] < e[1] { 1 } else { -1 };
        }
    }
    anyhow::ensure!(
        !tri2vtx.is_empty() && edge2count.values().all(|&count| count == 0),
        "the surface is not closed"
    );
    anyhow::ensure!(
        vtx2xyz.as_flattened().iter().all(|v| v.is_finite()),
        "the position of a vertex is not finite"
    );
    let mut tri2vtx = tri2vtx.to_vec();
    let mut tri2parent: Vec<usize> = (0..tri2vtx.len()).collect();
    let num_vtx = vtx2xyz.len();
    let mut vtx2xyz = vtx2xyz.to_vec();
    let mut vtx2xyz_f64: Vec<[f64; 3]> = vtx2xyz.iter().map(to_f64).collect();
    let (tet2vtx, tet2tet, vtx2tet) =
        crate::tetmesh_meshing::delaunay_with_super_tetrahedron(&mut vtx2xyz_f64);
    anyhow::ensure!(
        tri2vtx
            .as_flattened()
            .iter()
            .all(|&i| vtx2tet[i] != usize::MAX),
        "there are vertices at the same position"
    );
    // sorted to make the result reproducible
    let edges: BTreeSet<[usize; 2]> = tri2vtx.iter().flat_map(tri2edges).map(sorted).collect();
    let mut mesh = Recovery {
        tet2vtx,
        tet2tet,
        vtx2tet,
        vtx2xyz: vtx2xyz_f64,
        edges: edges.iter().cloned().collect(),
        tris: tri2vtx.iter().map(|&tri| sorted(tri)).collect(),
        rng: rand::rngs::StdRng::seed_from_u64(0),
    };
    let mut targets: Vec<Target> = edges.into_iter().map(Target::Edge).collect();
    for i_split in 0..=max_split {
        targets = mesh.recover_all(targets);
        if targets.is_empty() {
            // all the edges are in the mesh, so the intersection can be found before the flips
            anyhow::ensure!(
                !tri2vtx.iter().any(|&tri| mesh.is_pierced_by_surface(tri)),
                "the surface intersects with itself"
            );
            targets = mesh.recover_all(tri2vtx.iter().cloned().map(Target::Tri).collect());
        }
        if targets.is_empty() {
            let mut tet2vtx = tets_inside(&tri2vtx, &mesh.tet2vtx, &mesh.tet2tet)?;
            // remove the four vertices of the super tetrahedron
            for i_vtx in tet2vtx.as_flattened_mut().iter_mut() {
                *i_vtx -= if *i_vtx < num_vtx { 0 } else { 4 };
            }
            for i_vtx in tri2vtx.as_flattened_mut().iter_mut() {
                *i_vtx -= if *i_vtx < num_vtx { 0 } else { 4 };
            }
            return Ok(TetMeshFromSurface {
                tet2vtx,
                vtx2xyz,
                tri2vtx,
            });
        }
        anyhow::ensure!(
            !targets
                .iter()
                .any(|target| matches!(target, Target::Edge(e) if mesh.is_crossing_surface(*e))),
            "the surface intersects with itself"
        );
        if i_split == max_split {
            break;
        }
        // If the edge is inside an input triangle, the other diagonal can be used instead
        targets.retain(|target| {
            let Target::Edge(edge) = target else {
                return true;
            };
            if parent_including(*edge, &tri2vtx, &tri2parent).is_none() {
                return true;
            }
            let tris = tris_around_edge(*edge, &tri2vtx);
            let flip = flip_on_plane(tri2vtx[tris[0]], tri2vtx[tris[1]], &mesh.vtx2xyz);
            let Some(flip) = flip.filter(|f| mesh.obstacles(Target::Edge(f.edge_new)).is_empty())
            else {
                return true;
            };
            for (i_tri, tri) in tris.into_iter().zip(flip.new2vtx) {
                mesh.tris.remove(&sorted(tri2vtx[i_tri]));
                mesh.tris.insert(sorted(tri));
                tri2vtx[i_tri] = tri;
            }
            mesh.edges.remove(edge);
            mesh.edges.insert(flip.edge_new);
            false
        });
        // split the missing edges and the longest edges of the missing triangles
        let mut edges = BTreeSet::<[usize; 2]>::new();
        // Only the longest one is split inside an input triangle, because the triangles may get thinner
        // endlessly if the edges next to each other are split at the same time
        let mut parent2edge = BTreeMap::<usize, [usize; 2]>::new();
        let longer = |a: [usize; 2], b: [usize; 2]| {
            let is_longer = mesh.squared_length(a) >= mesh.squared_length(b);
            if is_longer {
                a
            } else {
                b
            }
        };
        for target in &targets {
            let edge = match target {
                Target::Edge(edge) => *edge,
                Target::Tri(tri) => tri2edges(tri)
                    .into_iter()
                    .reduce(longer)
                    .map(sorted)
                    .unwrap(),
            };
            if let Some(i_parent) = parent_including(edge, &tri2vtx, &tri2parent) {
                let longest = parent2edge.entry(i_parent).or_insert(edge);
                *longest = longer(*longest, edge);
            } else {
                edges.insert(edge);
            }
        }
        edges.extend(parent2edge.into_values());
        // the edges that are not split are recovered again
        for target in &targets {
            if let Target::Edge(edge) = target {
                mesh.edges.remove(edge);
            }
        }
        for &edge in &edges {
            mesh.edges.remove(&edge);
            for tri in tri2vtx
                .iter()
                .filter(|t| edge.iter().all(|i| t.contains(i)))
            {
                mesh.tris.remove(&sorted(*tri));
            }
        }
        for edge in edges {
            let p: [T; 3] = std::array::from_fn(|i| {
                let [p, q] = edge.map(|i_vtx| T::from(mesh.vtx2xyz[i_vtx][i]).unwrap());
                (p + q) * T::from(0.5).unwrap()
            });
            let i_vtx = mesh.add_vertex(to_f64(&p))?;
            vtx2xyz.push(p);
            split_edge(&mut tri2vtx, &mut tri2parent, edge, i_vtx);
        }
        flip_edges_on_surface(&mut tri2vtx, &tri2parent, &mesh.vtx2xyz, &mesh.edges);
        let edges: BTreeSet<[usize; 2]> = tri2vtx.iter().flat_map(tri2edges).map(sorted).collect();
        // the other edges are already in the mesh
        targets = edges
            .iter()
            .filter(|&edge| !mesh.edges.contains(edge))
            .map(|&edge| Target::Edge(edge))
            .collect();
        mesh.edges = edges.into_iter().collect();
        mesh.tris = tri2vtx.iter().map(|&tri| sorted(tri)).collect();
    }
    anyhow::bail!("the surface cannot be recovered. It may intersect with itself")
}

/// Remove the flat tetrahedra, whose volumes are almost zero
///
/// If the vertices of the surface are almost on a plane, there may be flat tetrahedra that cannot be
/// removed by the flips because of the rounding errors. They are removed in two ways:
/// * If two faces of a flat tetrahedron are on the surface, it is peeled off from the mesh. So the
///   diagonal of the quadrilateral made by the two triangles is changed in `mesh.tri2vtx`.
/// * Otherwise, the tetrahedra around it are replaced with those around one of its vertices.
///
/// The vertices do not change, and all of them are still used. Some of the flat tetrahedra may be left,
/// especially if there is no vertex inside the surface or if the shape is very thin.
///
/// Call this before [`add_interior_vertices`], and also after improving the quality.
///
/// * `tolerance` - A tetrahedron is peeled off if the distance between the two diagonals is smaller than
///   the longest edge multiplied by this. So the surface moves only by this distance
///   (e.g., `1.0e-10` for `f64` and `1.0e-5` for `f32`).
///
/// # Returns
/// number of the operations
pub fn remove_flat_tets<T>(mesh: &mut TetMeshFromSurface<T>, tolerance: f64) -> usize
where
    T: num_traits::Float,
{
    let mut num = 0;
    loop {
        num += peel_flat_tets(mesh, tolerance);
        let num_replace = replace_flat_tets(mesh, tolerance);
        if num_replace == 0 {
            return num;
        }
        num += num_replace; // there may be new ones to be peeled off
    }
}

/// volume of a tetrahedron divided by the cube of the longest edge
fn flatness(p: &[[f64; 3]; 4]) -> f64 {
    let length = EDGE2NODE
        .iter()
        .map(|&[i, j]| del_geo_core::edge3::length(&p[i], &p[j]))
        .fold(0., f64::max);
    del_geo_core::tet::volume(&p[0], &p[1], &p[2], &p[3]) / length.powi(3)
}

/// Replace the tetrahedra around each flat tetrahedron without changing the surface
///
/// # Returns
/// number of the replacements
fn replace_flat_tets<T>(mesh: &mut TetMeshFromSurface<T>, tolerance: f64) -> usize
where
    T: num_traits::Float,
{
    let vtx2xyz: Vec<[f64; 3]> = mesh.vtx2xyz.iter().map(to_f64).collect();
    let flatness_of = |node2vtx: &[usize; 4]| flatness(&node2vtx.map(|i| vtx2xyz[i]));
    let (mut tet2tet, mut vtx2tet) =
        crate::tetmesh::tet2tet_and_vtx2tet(&mesh.tet2vtx, vtx2xyz.len());
    let mut num_replace = 0;
    let mut i_tet = 0;
    while i_tet < mesh.tet2vtx.len() {
        let node2vtx = mesh.tet2vtx[i_tet];
        // the one with the largest volume
        let best = (flatness_of(&node2vtx) < tolerance)
            .then(|| {
                node2vtx
                    .iter()
                    .filter_map(|&i_vtx| {
                        star_around_vertex(i_vtx, i_tet, &mesh.tet2vtx, &tet2tet, flatness_of)
                    })
                    .max_by(|a, b| a.2.total_cmp(&b.2))
            })
            .flatten();
        if let Some((cavity, new2vtx, _)) = best {
            crate::tetmesh::replace_tets(
                &cavity,
                &new2vtx,
                &mut mesh.tet2vtx,
                &mut tet2tet,
                &mut vtx2tet,
            );
            num_replace += 1;
            // the last tetrahedra may be moved to the indices of the removed ones
            i_tet = cavity.into_iter().min().unwrap();
        } else {
            i_tet += 1;
        }
    }
    num_replace
}

/// Tetrahedra made by connecting a vertex to the faces around a region including `i_tet`. The region is
/// extended until there is no flat tetrahedron
///
/// # Returns
/// The tetrahedra in the region, the new tetrahedra, and the smallest flatness of them.
/// `None` if there is no such region
fn star_around_vertex(
    i_vtx: usize,
    i_tet: usize,
    tet2vtx: &[[usize; 4]],
    tet2tet: &[[usize; 4]],
    flatness_of: impl Fn(&[usize; 4]) -> f64,
) -> Option<(Vec<usize>, Vec<[usize; 4]>, f64)> {
    const MAX_CAVITY: usize = 64;
    const MIN_FLATNESS: f64 = 1.0e-3;
    let mut cavity = vec![i_tet];
    let (new2vtx, flatness_min) = loop {
        let mut new2vtx = vec![];
        let mut flatness_min = f64::MAX;
        let num_cavity = cavity.len();
        for i_cavity in 0..num_cavity {
            let j_tet = cavity[i_cavity];
            for (i_face, &k_tet) in tet2tet[j_tet].iter().enumerate() {
                let tri = face2vtx(&tet2vtx[j_tet], i_face);
                if cavity.contains(&k_tet) || tri.contains(&i_vtx) {
                    continue;
                }
                let node2vtx = [i_vtx, tri[0], tri[1], tri[2]];
                let flatness = flatness_of(&node2vtx);
                if flatness > MIN_FLATNESS {
                    new2vtx.push(node2vtx);
                    flatness_min = flatness_min.min(flatness);
                } else if k_tet == usize::MAX || cavity.len() == MAX_CAVITY {
                    return None;
                } else {
                    cavity.push(k_tet);
                }
            }
        }
        if cavity.len() == num_cavity {
            break (new2vtx, flatness_min);
        }
    };
    // the faces around the region and the vertices must not change
    let faces_and_vtxs = |tets: &[[usize; 4]]| {
        let mut faces = HashSet::new();
        for node2vtx in tets {
            for i_face in 0..4 {
                let face = sorted(face2vtx(node2vtx, i_face));
                if !faces.remove(&face) {
                    faces.insert(face);
                }
            }
        }
        let vtxs: HashSet<usize> = tets.as_flattened().iter().cloned().collect();
        (faces, vtxs)
    };
    let old2vtx: Vec<[usize; 4]> = cavity.iter().map(|&i_tet| tet2vtx[i_tet]).collect();
    (faces_and_vtxs(&old2vtx) == faces_and_vtxs(&new2vtx)).then_some((
        cavity,
        new2vtx,
        flatness_min,
    ))
}

/// Remove the flat tetrahedra two of whose faces are on the surface
///
/// # Returns
/// number of the removed tetrahedra
fn peel_flat_tets<T>(mesh: &mut TetMeshFromSurface<T>, tolerance: f64) -> usize
where
    T: num_traits::Float,
{
    use del_geo_core::tri3::normal;
    use del_geo_core::vec3::Vec3;
    let vtx2xyz: Vec<[f64; 3]> = mesh.vtx2xyz.iter().map(to_f64).collect();
    let (mut tet2tet, _) = crate::tetmesh::tet2tet_and_vtx2tet(&mesh.tet2vtx, vtx2xyz.len());
    let mut edges: HashSet<[usize; 2]> = mesh
        .tri2vtx
        .iter()
        .flat_map(tri2edges)
        .map(sorted)
        .collect();
    let mut face2tri: HashMap<[usize; 3], usize> = HashMap::new();
    for (i_tri, &tri) in mesh.tri2vtx.iter().enumerate() {
        face2tri.insert(sorted(tri), i_tri);
    }
    let mut is_removed = vec![false; mesh.tet2vtx.len()];
    let mut stack: Vec<usize> = (0..mesh.tet2vtx.len()).collect();
    while let Some(i_tet) = stack.pop() {
        let is_boundary = |i_face: &usize| tet2tet[i_tet][*i_face] == usize::MAX;
        let (outer, inner): (Vec<usize>, Vec<usize>) = (0..4).partition(is_boundary);
        if is_removed[i_tet] || outer.len() != 2 {
            continue;
        }
        let node2vtx = mesh.tet2vtx[i_tet];
        // a face does not include the node with the same index
        let edge_old = [node2vtx[inner[0]], node2vtx[inner[1]]];
        let edge_new = sorted([node2vtx[outer[0]], node2vtx[outer[1]]]);
        if edges.contains(&edge_new) {
            continue; // the surface would touch itself
        }
        let length = EDGE2NODE
            .iter()
            .map(|&[i, j]| {
                del_geo_core::edge3::length(&vtx2xyz[node2vtx[i]], &vtx2xyz[node2vtx[j]])
            })
            .fold(0., f64::max);
        let normal_of = |tri: [usize; 3]| {
            let [p0, p1, p2] = tri.map(|i| &vtx2xyz[i]);
            normal(p0, p1, p2)
        };
        let tris_old = [outer[0], outer[1]].map(|i_face| face2vtx(&node2vtx, i_face));
        // the faces of the adjacent tetrahedra
        let tris_new = [inner[0], inner[1]].map(|i_face| {
            let [i0, i1, i2] = face2vtx(&node2vtx, i_face);
            [i0, i2, i1]
        });
        let normal_old = normal_of(tris_old[0]).add(&normal_of(tris_old[1]));
        let unit_normal = normal_old.scale(1. / normal_old.norm());
        // the quadrilateral must be convex, otherwise the new triangles are inverted
        let is_convex = tris_new
            .iter()
            .all(|&tri| normal_of(tri).dot(&unit_normal) > tolerance * length * length);
        let [a, b] = edge_old.map(|i| &vtx2xyz[i]);
        let [c, d] = edge_new.map(|i| &vtx2xyz[i]);
        let normal_diagonals = b.sub(a).cross(&d.sub(c));
        let distance = (c.sub(a).dot(&normal_diagonals) / normal_diagonals.norm()).abs();
        // this is false if the distance is not a number
        let is_flat = distance < tolerance * length;
        if !is_convex || !is_flat {
            continue;
        }
        is_removed[i_tet] = true;
        edges.remove(&sorted(edge_old));
        edges.insert(edge_new);
        for (tri_old, tri_new) in tris_old.into_iter().zip(tris_new) {
            let i_tri = face2tri.remove(&sorted(tri_old)).unwrap();
            mesh.tri2vtx[i_tri] = tri_new;
            face2tri.insert(sorted(tri_new), i_tri);
        }
        for i_face in inner {
            let j_tet = tet2tet[i_tet][i_face];
            let j_face = tet2tet[j_tet].iter().position(|&k| k == i_tet).unwrap();
            tet2tet[j_tet][j_face] = usize::MAX;
            stack.push(j_tet);
        }
    }
    let num_removed = is_removed.iter().filter(|&&is_removed| is_removed).count();
    let mut is_removed = is_removed.into_iter();
    mesh.tet2vtx.retain(|_| !is_removed.next().unwrap());
    num_removed
}

/// Length of the edges around each vertex on the surface.
/// For the other vertices, this is the average of the adjacent vertices
fn vtx2length(tri2vtx: &[[usize; 3]], tet2vtx: &[[usize; 4]], vtx2xyz: &[[f64; 3]]) -> Vec<f64> {
    let num_vtx = vtx2xyz.len();
    let mut vtx2sum = vec![(0., 0.); num_vtx];
    for [i, j] in tri2vtx.iter().flat_map(tri2edges) {
        let length = del_geo_core::edge3::length(&vtx2xyz[i], &vtx2xyz[j]);
        for i_vtx in [i, j] {
            vtx2sum[i_vtx].0 += length;
            vtx2sum[i_vtx].1 += 1.;
        }
    }
    loop {
        let mut vtx2add = vec![(0., 0.); num_vtx];
        for node2vtx in tet2vtx {
            for &i_vtx in node2vtx.iter().filter(|&&i| vtx2sum[i].1 == 0.) {
                for &j_vtx in node2vtx.iter().filter(|&&j| vtx2sum[j].1 > 0.) {
                    vtx2add[i_vtx].0 += vtx2sum[j_vtx].0 / vtx2sum[j_vtx].1;
                    vtx2add[i_vtx].1 += 1.;
                }
            }
        }
        if vtx2add.iter().all(|add| add.1 == 0.) {
            break;
        }
        for (sum, add) in vtx2sum.iter_mut().zip(vtx2add) {
            sum.0 += add.0;
            sum.1 += add.1;
        }
    }
    vtx2sum.into_iter().map(|(sum, num)| sum / num).collect()
}

/// Add vertices inside a tetrahedral mesh such that the edges have similar length to those on the
/// surface around there
///
/// A vertex is added at the circumcenter of a tetrahedron that is larger than the length, from the
/// largest one, unless it is too close to the surface or to another vertex. The surface does not change.
///
/// * `scale` - Ratio of the length of the edges to that on the surface. The mesh is as fine as the
///   surface if this is one, and coarser if this is larger.
///
/// The new vertices are appended to `mesh.vtx2xyz`. The quality of the mesh gets better by
/// [`crate::tetmesh_meshing::reconnect_and_smooth`] after this.
///
/// # Returns
/// number of the added vertices
pub fn add_interior_vertices<T>(mesh: &mut TetMeshFromSurface<T>, scale: f64) -> usize
where
    T: num_traits::Float,
{
    use del_geo_core::vec3::Vec3;
    assert!(scale > 0.);
    let num_vtx = mesh.vtx2xyz.len();
    let vtx2xyz: Vec<[f64; 3]> = mesh.vtx2xyz.iter().map(to_f64).collect();
    let mut vtx2length = vtx2length(&mesh.tri2vtx, &mesh.tet2vtx, &vtx2xyz);
    vtx2length.iter_mut().for_each(|length| *length *= scale);
    let (tet2tet, vtx2tet) = crate::tetmesh::tet2tet_and_vtx2tet(&mesh.tet2vtx, num_vtx);
    let edges = mesh
        .tri2vtx
        .iter()
        .flat_map(tri2edges)
        .map(sorted)
        .collect();
    let mut dynamic = Recovery {
        tet2vtx: std::mem::take(&mut mesh.tet2vtx),
        tet2tet,
        vtx2tet,
        vtx2xyz,
        edges,
        tris: mesh.tri2vtx.iter().map(|&tri| sorted(tri)).collect(),
        rng: rand::rngs::StdRng::seed_from_u64(0),
    };
    // circumradius divided by the length, if the tetrahedron is large
    let large_tet = |i_tet: usize, dynamic: &Recovery, vtx2length: &[f64]| {
        let node2vtx = dynamic.tet2vtx[i_tet];
        let [p0, p1, p2, p3] = node2vtx.map(|i| &dynamic.vtx2xyz[i]);
        let center = del_geo_core::tet::circumcenter(p0, p1, p2, p3);
        let length = node2vtx.iter().map(|&i| vtx2length[i]).sum::<f64>() / 4.;
        let ratio = center.sub(p0).norm() / length;
        let ratio = if ratio.is_finite() { ratio } else { f64::MAX };
        (ratio > MIN_RADIUS).then_some(LargeTet {
            ratio,
            i_tet,
            node2vtx,
            center,
        })
    };
    let mut queue: std::collections::BinaryHeap<LargeTet> = (0..dynamic.tet2vtx.len())
        .filter_map(|i_tet| large_tet(i_tet, &dynamic, &vtx2length))
        .collect();
    while let Some(tet) = queue.pop() {
        if dynamic.tet2vtx.get(tet.i_tet) != Some(&tet.node2vtx) {
            continue; // it is already removed
        }
        let [p0, p1, p2, p3] = tet.node2vtx.map(|i| dynamic.vtx2xyz[i]);
        let centroid = p0.add(&p1).add(&p2).add(&p3).scale(0.25);
        for p in [tet.center, centroid] {
            let Some(p) = p
                .iter()
                .all(|v| v.is_finite())
                .then(|| p.map(|v| T::from(v).unwrap()))
            else {
                continue;
            };
            let q = to_f64(&p);
            let Some(i_tet_in) = dynamic.walk_inside(&q, tet.i_tet) else {
                continue;
            };
            let i_vtx = dynamic.vtx2xyz.len();
            dynamic.vtx2xyz.push(q);
            dynamic.vtx2tet.push(usize::MAX);
            // test only the tetrahedron including the point at first, because finding the cavity is slow
            let faces: [_; 4] = std::array::from_fn(|i| face2vtx(&dynamic.tet2vtx[i_tet_in], i));
            let cavity = dynamic
                .length_if_far(&q, &faces, &vtx2length)
                .and_then(|_| dynamic.find_cavity(i_vtx, i_tet_in).ok())
                .and_then(|(cavity, faces)| {
                    let length = dynamic.length_if_far(&q, &faces, &vtx2length)?;
                    Some((cavity, faces, length))
                });
            let Some((cavity, faces, length)) = cavity else {
                dynamic.vtx2xyz.pop();
                dynamic.vtx2tet.pop();
                continue;
            };
            vtx2length.push(length);
            dynamic.fill_cavity(i_vtx, &cavity, &faces);
            mesh.vtx2xyz.push(p);
            for i_tet in dynamic.tets_around_vtx(i_vtx) {
                queue.extend(large_tet(i_tet, &dynamic, &vtx2length));
            }
            break;
        }
    }
    mesh.tet2vtx = dynamic.tet2vtx;
    mesh.vtx2xyz.len() - num_vtx
}

/// Candidate to add a vertex in [`add_interior_vertices`]
struct LargeTet {
    /// circumradius divided by the target length of the edges
    ratio: f64,
    i_tet: usize,
    /// for checking if the tetrahedron still exists
    node2vtx: [usize; 4],
    center: [f64; 3],
}

impl Ord for LargeTet {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let order = self.ratio.total_cmp(&other.ratio);
        order.then(self.node2vtx.cmp(&other.node2vtx))
    }
}

impl PartialOrd for LargeTet {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for LargeTet {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for LargeTet {}

#[cfg(test)]
mod tests {
    use super::{
        add_interior_vertices, remove_flat_tets, sorted, tetrahedralize, TetMeshFromSurface,
    };
    use crate::tetmesh_meshing::{face2vtx, to_f64};
    use std::collections::BTreeSet;

    type TriMesh = (Vec<[usize; 3]>, Vec<[f64; 3]>);

    fn sphere(radius: f64, n: usize) -> TriMesh {
        let mesh = crate::trimesh3_primitive::sphere_yup::<usize, f64>(radius, n, n * 2);
        (mesh.tri2vtx, mesh.vtx2xyz)
    }

    fn merge(a: &TriMesh, b: &TriMesh) -> TriMesh {
        let num_vtx = a.1.len();
        let tri2vtx_b = b.0.iter().map(|tri| tri.map(|i| i + num_vtx));
        (
            a.0.iter().cloned().chain(tri2vtx_b).collect(),
            [a.1.clone(), b.1.clone()].concat(),
        )
    }

    fn flip_normal(mut mesh: TriMesh) -> TriMesh {
        mesh.0.iter_mut().for_each(|tri| tri.swap(1, 2));
        mesh
    }

    /// surface of the unit cube with `n * n * 2` triangles on each face
    fn cube(n: usize) -> TriMesh {
        let mut ijk2vtx = std::collections::HashMap::new();
        let (mut tri2vtx, mut vtx2xyz) = (vec![], vec![]);
        for (axis, side, i, j) in itertools::iproduct!(0..3, [0, n], 0..n, 0..n) {
            let quad = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map(|[i, j]| {
                let mut ijk = [side; 3];
                ijk[(axis + 1) % 3] = i;
                ijk[(axis + 2) % 3] = j;
                *ijk2vtx.entry(ijk).or_insert_with(|| {
                    vtx2xyz.push(ijk.map(|i| i as f64 / n as f64));
                    vtx2xyz.len() - 1
                })
            });
            for [i, j, k] in [[0, 1, 2], [0, 2, 3]] {
                let [j, k] = if side == 0 { [k, j] } else { [j, k] };
                tri2vtx.push([quad[i], quad[j], quad[k]]);
            }
        }
        (tri2vtx, vtx2xyz)
    }

    fn tet_volume(tet2vtx: &[[usize; 4]], vtx2xyz: &[[f64; 3]]) -> f64 {
        tet2vtx
            .iter()
            .map(|t| {
                let [a, b, c, d] = t.map(|i| &vtx2xyz[i]);
                assert!(del_geo_core::tet::orientation(a, b, c, d) > 0);
                del_geo_core::tet::volume(a, b, c, d)
            })
            .sum()
    }

    /// The volumes are positive, their sum is equal to the volume inside the surface, and the boundary
    /// of the tetrahedra is the surface
    fn check<T: num_traits::Float + std::fmt::Debug>(
        name: &str,
        tri2vtx: &[[usize; 3]],
        vtx2xyz: &[[T; 3]],
        max_split: usize,
    ) -> TetMeshFromSurface<T> {
        let mesh = tetrahedralize(tri2vtx, vtx2xyz, max_split).expect(name);
        check_mesh(name, tri2vtx, vtx2xyz, &mesh);
        if mesh.vtx2xyz.len() == vtx2xyz.len() {
            assert_eq!(mesh.tri2vtx, tri2vtx);
        }
        mesh
    }

    fn check_mesh<T: num_traits::Float + std::fmt::Debug>(
        name: &str,
        tri2vtx: &[[usize; 3]],
        vtx2xyz: &[[T; 3]],
        mesh: &TetMeshFromSurface<T>,
    ) {
        let num_add = mesh.vtx2xyz.len() - vtx2xyz.len();
        println!("{name}: {} tets, {num_add} added", mesh.tet2vtx.len());
        assert_eq!(&mesh.vtx2xyz[..vtx2xyz.len()], vtx2xyz);
        let (tet2tet, _) = crate::tetmesh::tet2tet_and_vtx2tet(&mesh.tet2vtx, mesh.vtx2xyz.len());
        // directions are also compared
        let rotated = |tri: [usize; 3]| {
            let i_min = (0..3).min_by_key(|&i| tri[i]).unwrap();
            [0, 1, 2].map(|i| tri[(i + i_min) % 3])
        };
        let mut boundary = vec![];
        for (node2vtx, node2tet) in mesh.tet2vtx.iter().zip(&tet2tet) {
            for i_face in (0..4).filter(|&i| node2tet[i] == usize::MAX) {
                boundary.push(rotated(face2vtx(node2vtx, i_face)));
            }
        }
        let mut surface: Vec<[usize; 3]> = mesh.tri2vtx.iter().map(|&t| rotated(t)).collect();
        boundary.sort_unstable();
        surface.sort_unstable();
        assert_eq!(boundary, surface);
        let volume_of = |tri2vtx: &[[usize; 3]], vtx2xyz: &[[T; 3]]| -> f64 {
            use del_geo_core::vec3::Vec3;
            tri2vtx
                .iter()
                .map(|tri| tri.map(|i| to_f64(&vtx2xyz[i])))
                .map(|[a, b, c]| a.dot(&b.cross(&c)) / 6.)
                .sum()
        };
        let vtx2xyz_f64: Vec<[f64; 3]> = mesh.vtx2xyz.iter().map(to_f64).collect();
        let volume = tet_volume(&mesh.tet2vtx, &vtx2xyz_f64);
        let volume_input = volume_of(tri2vtx, vtx2xyz);
        // the midpoints of the edges are rounded
        let eps = T::epsilon().to_f64().unwrap() * 1.0e4;
        assert!((volume / volume_input - 1.).abs() < eps);
    }

    #[test]
    fn test_primitives() {
        for n in [1, 2, 8] {
            let (tri2vtx, vtx2xyz) = cube(n);
            check("cube", &tri2vtx, &vtx2xyz, 10);
        }
        // The last digits of `sin` and `cos` depend on the platform, and they decide whether the four
        // vertices of a quad are exactly on a plane. A few edges may need to be split.
        let (tri2vtx, vtx2xyz) = sphere(1., 16);
        check("sphere", &tri2vtx, &vtx2xyz, 10);
        for (minor_radius, max_split) in [(0.3, 10), (0.02, 15)] {
            let (tri2vtx, vtx2xyz) =
                crate::trimesh3_primitive::torus_zup::<usize, f64>(1., minor_radius, 32, 16);
            check("torus", &tri2vtx, &vtx2xyz, max_split);
        }
    }

    #[test]
    fn test_multiple_components() {
        // cavity whose wall is thin, and another component inside the cavity
        let shell = merge(&sphere(1., 12), &flip_normal(sphere(0.97, 12)));
        let (tri2vtx, vtx2xyz) = merge(&shell, &sphere(0.5, 8));
        check("shell", &tri2vtx, &vtx2xyz, 10);
    }

    /// the vertices of a sphere are moved a lot in the radial direction
    #[test]
    fn test_spiky() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        for _ in 0..4 {
            let (tri2vtx, mut vtx2xyz) = sphere(1., 10);
            for p in &mut vtx2xyz {
                let ratio = rng.random_range(0.3..1.);
                *p = p.map(|v| v * ratio);
            }
            check("spiky", &tri2vtx, &vtx2xyz, 20);
            let vtx2xyz: Vec<[f32; 3]> = vtx2xyz.iter().map(|p| p.map(|v| v as f32)).collect();
            check("spiky f32", &tri2vtx, &vtx2xyz, 20);
        }
    }

    /// thin blades with long triangles, where some of the edges need to be split
    #[test]
    fn test_propeller() -> anyhow::Result<()> {
        for path in ["../asset/propeller0.off", "../asset/propeller1.off"] {
            let (tri2vtx, vtx2xyz) = crate::io::off::load_as_tri_mesh::<_, usize, f64>(path)?;
            check("propeller", &tri2vtx, &vtx2xyz, 12);
            let vtx2xyz: Vec<[f32; 3]> = vtx2xyz.iter().map(|p| p.map(|v| v as f32)).collect();
            check("propeller f32", &tri2vtx, &vtx2xyz, 12);
        }
        Ok(())
    }

    #[test]
    fn test_interior_vertices() {
        let (tri2vtx, mut vtx2xyz) = sphere(1., 12);
        let num_surface = vtx2xyz.len();
        for (i, j, k) in itertools::iproduct!(0..8, 0..8, 0..8) {
            vtx2xyz.push([i, j, k].map(|i| i as f64 * 0.27 - 0.95));
        }
        let mesh = check("sphere with interior vertices", &tri2vtx, &vtx2xyz, 10);
        let used: BTreeSet<usize> = mesh.tet2vtx.as_flattened().iter().cloned().collect();
        for (i_vtx, p) in vtx2xyz.iter().enumerate().skip(num_surface) {
            let r = p.iter().map(|v| v * v).sum::<f64>().sqrt();
            // the faces of the polyhedron are slightly inside the sphere
            if !(0.95..=1.).contains(&r) {
                assert_eq!(used.contains(&i_vtx), r < 1.);
            }
        }
    }

    #[test]
    fn test_invalid_surface() {
        let message = |(tri2vtx, vtx2xyz): &TriMesh| {
            tetrahedralize(tri2vtx, vtx2xyz, 8)
                .err()
                .unwrap()
                .to_string()
        };
        let mut open = sphere(1., 8);
        open.0.pop();
        assert!(message(&open).contains("not closed"));
        assert!(message(&flip_normal(sphere(1., 8))).contains("not outward"));
        assert!(message(&merge(&cube(1), &cube(1))).contains("same position"));
        let mut moved = sphere(1., 8);
        moved.1.iter_mut().for_each(|p| p[0] += 0.7);
        assert!(message(&merge(&sphere(1., 8), &moved)).contains("intersect"));
        assert!(tetrahedralize::<f64>(&[], &[], 8).is_err());
    }

    fn cost(q: &[[f64; 3]; 4]) -> f64 {
        del_geo_core::tet::longest_edge_over_inradius(&q[0], &q[1], &q[2], &q[3])
    }

    fn num_bad<T: num_traits::Float>(tet2vtx: &[[usize; 4]], vtx2xyz: &[[T; 3]]) -> usize {
        let costs = tet2vtx
            .iter()
            .map(|t| cost(&t.map(|i| to_f64(&vtx2xyz[i]))));
        costs.filter(|&c| c > 15.).count()
    }

    /// Tetrahedralization, adding the interior vertices, and the improvement of the quality.
    /// Return the ratio of the bad tetrahedra
    fn check_interior<T: num_traits::Float + std::fmt::Debug>(
        name: &str,
        tri2vtx: &[[usize; 3]],
        vtx2xyz: &[[T; 3]],
        scale: f64,
    ) -> (TetMeshFromSurface<T>, f64) {
        let mut mesh = check(name, tri2vtx, vtx2xyz, 12);
        let (num_old, num_vtx_old) = (num_bad(&mesh.tet2vtx, &mesh.vtx2xyz), mesh.vtx2xyz.len());
        let num_tet_old = mesh.tet2vtx.len();
        let (tri2vtx_old, vtx2xyz_old) = (mesh.tri2vtx.clone(), mesh.vtx2xyz.clone());
        let num_add = add_interior_vertices(&mut mesh, scale);
        assert_eq!(mesh.tri2vtx, tri2vtx_old);
        assert_eq!(mesh.vtx2xyz[..num_vtx_old], vtx2xyz_old);
        assert_eq!(mesh.vtx2xyz.len(), num_vtx_old + num_add);
        check_mesh(name, &tri2vtx_old, &vtx2xyz_old, &mesh);
        let (mut tet2tet, mut vtx2tet) =
            crate::tetmesh::tet2tet_and_vtx2tet(&mesh.tet2vtx, mesh.vtx2xyz.len());
        // all the added vertices are used
        assert!(vtx2tet[num_vtx_old..].iter().all(|&i| i != usize::MAX));
        crate::tetmesh_meshing::reconnect_and_smooth(
            &mut mesh.tet2vtx,
            &mut tet2tet,
            &mut vtx2tet,
            &mut mesh.vtx2xyz,
            cost,
            15.,
            10,
        );
        // the improvement keeps the surface
        check_mesh(name, &tri2vtx_old, &vtx2xyz_old, &mesh);
        let (num_new, num_tet) = (num_bad(&mesh.tet2vtx, &mesh.vtx2xyz), mesh.tet2vtx.len());
        println!(
            "{name}: {num_old}/{num_tet_old} -> {num_new}/{num_tet} bad tets by {num_add} vertices"
        );
        (mesh, num_new as f64 / num_tet as f64)
    }

    #[test]
    fn test_add_interior_vertices() {
        let (tri2vtx, vtx2xyz) = cube(8);
        let (mesh, ratio_bad) = check_interior("cube", &tri2vtx, &vtx2xyz, 1.);
        assert!(ratio_bad < 0.01);
        // average length of the edges compared with that on the surface
        let mut edges = BTreeSet::new();
        for node2vtx in &mesh.tet2vtx {
            edges.extend(del_geo_core::tet::EDGE2NODE.map(|e| sorted(e.map(|i| node2vtx[i]))));
        }
        let length =
            |[i, j]: &[usize; 2]| del_geo_core::edge3::length(&mesh.vtx2xyz[*i], &mesh.vtx2xyz[*j]);
        let average = edges.iter().map(length).sum::<f64>() / edges.len() as f64;
        let average_surface = (2. + 2f64.sqrt()) / 3. / 8.;
        println!("average length: {average} (surface {average_surface})");
        assert!((average / average_surface - 1.).abs() < 0.15);
        // coarser mesh
        let (mesh_coarse, _) = check_interior("cube coarse", &tri2vtx, &vtx2xyz, 2.);
        assert!(mesh_coarse.vtx2xyz.len() < mesh.vtx2xyz.len());
        //
        let (tri2vtx, vtx2xyz) =
            crate::trimesh3_primitive::torus_zup::<usize, f64>(1., 0.3, 32, 16);
        assert!(check_interior("torus", &tri2vtx, &vtx2xyz, 1.).1 < 0.01);
        // there is no space for the vertices in a thin shape
        let (tri2vtx, vtx2xyz) = merge(&sphere(1., 12), &flip_normal(sphere(0.97, 12)));
        check_interior("shell", &tri2vtx, &vtx2xyz, 1.);
    }

    /// smallest volume of the tetrahedra relative to the cube of the longest edge
    fn min_flatness<T: num_traits::Float>(mesh: &TetMeshFromSurface<T>) -> f64 {
        mesh.tet2vtx
            .iter()
            .map(|node2vtx| super::flatness(&node2vtx.map(|i| to_f64(&mesh.vtx2xyz[i]))))
            .fold(f64::MAX, f64::min)
    }

    fn check_remove_flat_tets<T: num_traits::Float + std::fmt::Debug>(
        name: &str,
        tri2vtx: &[[usize; 3]],
        vtx2xyz: &[[T; 3]],
        tolerance: f64,
    ) {
        let mut mesh = check(name, tri2vtx, vtx2xyz, 10);
        let (num_tet, vtx2xyz_old) = (mesh.tet2vtx.len(), mesh.vtx2xyz.clone());
        let num_flat = |mesh: &TetMeshFromSurface<T>| {
            let flatness = |t: &[usize; 4]| super::flatness(&t.map(|i| to_f64(&mesh.vtx2xyz[i])));
            mesh.tet2vtx
                .iter()
                .filter(|t| flatness(t) < tolerance)
                .count()
        };
        let num_flat_old = num_flat(&mesh);
        let num_removed = remove_flat_tets(&mut mesh, tolerance);
        println!("{name}: {num_removed} operations for {num_tet} tets");
        assert!(num_removed > 0);
        // some of them may be left until the interior vertices are added
        let num_flat_new = num_flat(&mesh);
        println!("{name}: {num_flat_old} -> {num_flat_new} flat tets");
        assert!(num_flat_new < num_flat_old);
        assert_eq!(mesh.vtx2xyz, vtx2xyz_old);
        // the volume does not change, and `tri2vtx` is the boundary
        check_mesh(name, tri2vtx, vtx2xyz, &mesh);
        // all the vertices are still used
        let used: BTreeSet<usize> = mesh.tet2vtx.as_flattened().iter().cloned().collect();
        assert_eq!(used.len(), mesh.vtx2xyz.len());
        assert_eq!(remove_flat_tets(&mut mesh, tolerance), 0);
        // no flat tetrahedron is left after the improvement of the quality
        add_interior_vertices(&mut mesh, 1.);
        let (mut tet2tet, mut vtx2tet) =
            crate::tetmesh::tet2tet_and_vtx2tet(&mesh.tet2vtx, mesh.vtx2xyz.len());
        crate::tetmesh_meshing::reconnect_and_smooth(
            &mut mesh.tet2vtx,
            &mut tet2tet,
            &mut vtx2tet,
            &mut mesh.vtx2xyz,
            cost,
            15.,
            10,
        );
        remove_flat_tets(&mut mesh, tolerance);
        check_mesh(name, tri2vtx, vtx2xyz, &mesh);
        let flatness = min_flatness(&mesh);
        println!("{name}: smallest volume / length^3 = {flatness}");
        assert!(flatness > 1.0e-3);
    }

    #[test]
    fn test_remove_flat_tets() {
        // the vertices on the faces of the rotated cube are not exactly on a plane
        for n in [3, 6, 9] {
            let (tri2vtx, vtx2xyz) = cube(n);
            let vtx2xyz: Vec<[f64; 3]> = vtx2xyz
                .iter()
                .map(|p| [p[0] * 0.8 - p[1] * 0.6, p[0] * 0.6 + p[1] * 0.8, p[2]])
                .map(|p| [p[0], p[1] * 0.28 - p[2] * 0.96, p[1] * 0.96 + p[2] * 0.28])
                .collect();
            check_remove_flat_tets("rotated cube", &tri2vtx, &vtx2xyz, 1.0e-10);
            let vtx2xyz: Vec<[f32; 3]> = vtx2xyz.iter().map(|p| p.map(|v| v as f32)).collect();
            check_remove_flat_tets("rotated cube f32", &tri2vtx, &vtx2xyz, 1.0e-5);
        }
        let (tri2vtx, vtx2xyz) =
            crate::trimesh3_primitive::torus_zup::<usize, f64>(1., 0.3, 32, 16);
        check_remove_flat_tets("torus", &tri2vtx, &vtx2xyz, 1.0e-10);
        // the tetrahedra on a curved surface are not removed
        let (tri2vtx, mut vtx2xyz) = sphere(1., 10);
        use rand::{RngExt, SeedableRng};
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        for p in &mut vtx2xyz {
            let ratio = rng.random_range(0.95..1.);
            *p = p.map(|v| v * ratio);
        }
        let mut mesh = check("bumpy sphere", &tri2vtx, &vtx2xyz, 10);
        assert_eq!(remove_flat_tets(&mut mesh, 1.0e-10), 0);
        assert_eq!(mesh.tri2vtx, tri2vtx);
    }

    #[test]
    fn test_bunny() -> anyhow::Result<()> {
        let (tri2vtx, vtx2xyz) = crate::io::wavefront_obj::load_tri_mesh::<_, usize, f64>(
            "../asset/bunny_1k.obj",
            Some(1.),
        )?;
        let (mesh, ratio_bad) = check_interior("bunny", &tri2vtx, &vtx2xyz, 1.);
        assert!(ratio_bad < 0.02);
        {
            let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
            std::fs::create_dir_all(path_dir_out)?;
            let path = path_dir_out.join("tetmesh_from_surface__bunny.vtk");
            let mut file = std::fs::File::create(path)?;
            crate::io::vtk::write_vtk_points(&mut file, "bunny", &mesh.vtx2xyz)?;
            crate::io::vtk::write_vtk_cells(
                &mut file,
                crate::io::vtk::VtkElementType::TETRA,
                mesh.tet2vtx.as_flattened(),
            )?;
        }
        let vtx2xyz: Vec<[f32; 3]> = vtx2xyz.iter().map(|p| p.map(|v| v as f32)).collect();
        assert!(check_interior("bunny f32", &tri2vtx, &vtx2xyz, 1.).1 < 0.02);
        Ok(())
    }
}
