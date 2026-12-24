use num_traits::AsPrimitive;

#[allow(clippy::identity_op)]
pub fn contacting_pair<T>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[T; 3]],
    edge2vtx: &[[usize; 2]],
    threshold: T,
) -> (Vec<[usize; 3]>, Vec<[T; 4]>)
where
    T: Copy + num_traits::Float + 'static + std::fmt::Debug,
    f64: AsPrimitive<T>,
{
    use del_geo_core::vec3::Vec3;
    let mut contacting_pair = vec![[0usize; 3]; 0];
    let mut contacting_coord: Vec<[T; 4]> = vec![];
    // edge-edge
    let num_edge = edge2vtx.len();
    for i_edge in 0..num_edge {
        for j_edge in i_edge + 1..num_edge {
            let i0 = edge2vtx[i_edge][0];
            let i1 = edge2vtx[i_edge][1];
            let j0 = edge2vtx[j_edge][0];
            let j1 = edge2vtx[j_edge][1];
            if i0 == j0 || i0 == j1 || i1 == j0 || i1 == j1 {
                continue;
            };
            let a0 = &vtx2xyz[i0];
            let a1 = &vtx2xyz[i1];
            let b0 = &vtx2xyz[j0];
            let b1 = &vtx2xyz[j1];
            let (dist, ra1, rb1) = del_geo_core::edge3::nearest_to_edge3(a0, a1, b0, b1);
            if dist > threshold {
                continue;
            }
            let (ra0, rb0) = (T::one() - ra1, T::one() - rb1);
            contacting_pair.push([i_edge, j_edge, 0]);
            contacting_coord.push([ra0, ra1, rb0, rb1]);
        }
    }
    // tri-vtx
    let num_vtx = vtx2xyz.len();
    for (i_tri, node2vtx) in tri2vtx.iter().enumerate() {
        for j_vtx in 0..num_vtx {
            let i0 = node2vtx[0];
            let i1 = node2vtx[1];
            let i2 = node2vtx[2];
            if i0 == j_vtx || i1 == j_vtx || i2 == j_vtx {
                continue;
            };
            let f0 = &vtx2xyz[i0];
            let f1 = &vtx2xyz[i1];
            let f2 = &vtx2xyz[i2];
            let v0 = &vtx2xyz[j_vtx];
            let (_p, rf0, rf1) = del_geo_core::tri3::nearest_to_point3(f0, f1, f2, v0);
            let rf2 = T::one() - rf0 - rf1;
            let p0 = del_geo_core::vec3::add_three(&f0.scale(rf0), &f1.scale(rf1), &f2.scale(rf2));
            let dist = p0.sub(v0).norm();
            if dist > threshold {
                continue;
            }
            contacting_pair.push([i_tri, j_vtx, 1]);
            contacting_coord.push([rf0, rf1, rf2, T::one()]);
        }
    }
    (contacting_pair, contacting_coord)
}

// ───────── signed distance to a closed triangle mesh ─────────

/// Angle-weighted pseudonormals of a closed triangle mesh (Bærentzen & Aanæs 2005).
///
/// The sign of the distance to the nearest point is that of the dot product of
/// `query - nearest` with the pseudonormal of the feature (face, edge or vertex)
/// the nearest point lies on.
pub struct PseudoNormals<Real> {
    /// unit normal of each triangle
    pub tri2nrm: Vec<[Real; 3]>,
    /// normal of each edge of each triangle; edge `i` is the one opposite to the vertex `i`
    pub tri2edgenrm: Vec<[[Real; 3]; 3]>,
    /// angle-weighted normal of each vertex
    pub vtx2nrm: Vec<[Real; 3]>,
}

impl<Real> PseudoNormals<Real>
where
    Real: num_traits::Float + std::fmt::Debug,
{
    /// The mesh should be closed, manifold and consistently oriented (outward normals).
    pub fn new(tri2vtx: &[[usize; 3]], vtx2xyz: &[[Real; 3]]) -> Self {
        use del_geo_core::vec3;
        let tri2nrm: Vec<[Real; 3]> = tri2vtx
            .iter()
            .map(|t| {
                let n = del_geo_core::tri3::normal(&vtx2xyz[t[0]], &vtx2xyz[t[1]], &vtx2xyz[t[2]]);
                vec3::normalize(&n)
            })
            .collect();
        // vertex: sum of the face normals weighted by the corner angles
        let mut vtx2nrm = vec![[Real::zero(); 3]; vtx2xyz.len()];
        for (t, n) in tri2vtx.iter().zip(&tri2nrm) {
            for i in 0..3 {
                let (p0, p1, p2) = (
                    &vtx2xyz[t[(i + 2) % 3]],
                    &vtx2xyz[t[i]],
                    &vtx2xyz[t[(i + 1) % 3]],
                );
                let angle = del_geo_core::tri3::angle(p0, p1, p2);
                vtx2nrm[t[i]] = vec3::add(&vtx2nrm[t[i]], &vec3::scale(n, angle));
            }
        }
        // edge: sum of the normals of the two adjacent faces
        let mut edge2nrm = std::collections::HashMap::<[usize; 2], [Real; 3]>::new();
        let edge_key = |t: &[usize; 3], i: usize| {
            let (a, b) = (t[(i + 1) % 3], t[(i + 2) % 3]);
            [a.min(b), a.max(b)]
        };
        for (t, n) in tri2vtx.iter().zip(&tri2nrm) {
            for i in 0..3 {
                let e = edge2nrm.entry(edge_key(t, i)).or_insert([Real::zero(); 3]);
                *e = vec3::add(e, n);
            }
        }
        let tri2edgenrm = tri2vtx
            .iter()
            .map(|t| std::array::from_fn(|i| edge2nrm[&edge_key(t, i)]))
            .collect();
        Self {
            tri2nrm,
            tri2edgenrm,
            vtx2nrm,
        }
    }

    /// pseudonormal of the feature of the triangle `i_tri` on which a point with
    /// the barycentric weights `bc` lies. A weight below `eps` is treated as zero.
    fn at(&self, tri2vtx: &[[usize; 3]], i_tri: usize, bc: &[Real; 3], eps: Real) -> [Real; 3] {
        let on: [bool; 3] = bc.map(|w| w > eps); // weight is non-zero
        match on.iter().filter(|&&b| b).count() {
            3 => self.tri2nrm[i_tri],
            2 => {
                let i = on.iter().position(|&b| !b).unwrap(); // edge opposite to vertex i
                self.tri2edgenrm[i_tri][i]
            }
            _ => {
                let i = (0..3)
                    .max_by(|&a, &b| bc[a].partial_cmp(&bc[b]).unwrap())
                    .unwrap();
                self.vtx2nrm[tri2vtx[i_tri][i]]
            }
        }
    }
}

/// nearest point on the triangle `i_tri` and its barycentric weights
fn nearest_on_tri<Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[Real; 3]],
    i_tri: usize,
    q: &[Real; 3],
) -> ([Real; 3], [Real; 3])
where
    Real: num_traits::Float + std::fmt::Debug,
{
    let t = &tri2vtx[i_tri];
    let (pos, r0, r1) =
        del_geo_core::tri3::nearest_to_point3(&vtx2xyz[t[0]], &vtx2xyz[t[1]], &vtx2xyz[t[2]], q);
    (pos, [r0, r1, Real::one() - r0 - r1])
}

/// signed distance from the nearest triangle `i_tri` (positive inside)
fn signed_distance_from_nearest<Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[Real; 3]],
    pseudo: &PseudoNormals<Real>,
    i_tri: usize,
    q: &[Real; 3],
) -> Real
where
    Real: num_traits::Float + std::fmt::Debug,
{
    use del_geo_core::vec3;
    let (pos, bc) = nearest_on_tri(tri2vtx, vtx2xyz, i_tri, q);
    let eps = Real::epsilon().sqrt();
    let nrm = pseudo.at(tri2vtx, i_tri, &bc, eps);
    let d = vec3::sub(q, &pos);
    let dist = vec3::norm(&d);
    if vec3::dot(&d, &nrm) > Real::zero() {
        -dist // outside
    } else {
        dist
    }
}

/// Signed distance from each query point in `wtx2xyz` to a closed triangle mesh,
/// by brute force over all the triangles (`O(num_tri * num_wtx)`).
///
/// The distance is **positive inside** and negative outside, as in
/// [`crate::adaptive_distance_field3`]. See [`PseudoNormals::new`] for the requirements on the mesh.
pub fn signed_distance_bruteforce<Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[Real; 3]],
    pseudo: &PseudoNormals<Real>,
    wtx2xyz: &[[Real; 3]],
) -> Vec<Real>
where
    Real: num_traits::Float + std::fmt::Debug + Send + Sync,
{
    use rayon::prelude::*;
    assert!(!tri2vtx.is_empty());
    wtx2xyz
        .par_iter()
        .map(|q| {
            let i_tri = (0..tri2vtx.len())
                .map(|i_tri| {
                    let (pos, _) = nearest_on_tri(tri2vtx, vtx2xyz, i_tri, q);
                    (del_geo_core::edge3::squared_length(&pos, q), i_tri)
                })
                .min_by(|a, b| a.partial_cmp(b).unwrap())
                .unwrap()
                .1;
            signed_distance_from_nearest(tri2vtx, vtx2xyz, pseudo, i_tri, q)
        })
        .collect()
}

/// BVH accelerated version of [`signed_distance_bruteforce`] (branch and bound).
///
/// * `node2tri_btree` - BVH over the triangles with the root at 0 (`[parent, child0, child1]`,
///   leaf if `child1 == Index::max_value()` and then `child0` is the triangle index)
/// * `node2aabb` - AABB of each BVH node, `[x_min, y_min, z_min, x_max, y_max, z_max]`
///
/// The query points are processed in parallel, so pass as many as possible at once
/// (e.g., all the sample points of a level of [`crate::adaptive_distance_field3::make_tree_level_by_level`]).
pub fn signed_distance_with_bvh<Index, Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[Real; 3]],
    pseudo: &PseudoNormals<Real>,
    node2tri_btree: &[[Index; 3]],
    node2aabb: &[[Real; 6]],
    wtx2xyz: &[[Real; 3]],
) -> Vec<Real>
where
    Index: num_traits::PrimInt + AsPrimitive<usize> + Sync,
    Real: num_traits::Float + std::fmt::Debug + Send + Sync,
{
    use del_geo_core::aabb3::min_sq_dist_to_point3;
    use rayon::prelude::*;
    assert!(!tri2vtx.is_empty());
    assert_eq!(node2tri_btree.len(), node2aabb.len());
    let nearest_tri = |q: &[Real; 3]| {
        let mut i_tri_min = usize::MAX;
        let mut sq_dist_min = Real::infinity();
        let mut stack = vec![0usize];
        while let Some(i_node) = stack.pop() {
            if min_sq_dist_to_point3(&node2aabb[i_node], q) >= sq_dist_min {
                continue;
            }
            let [_, child0, child1] = node2tri_btree[i_node];
            if child1 == Index::max_value() {
                // leaf
                let i_tri: usize = child0.as_();
                let (pos, _) = nearest_on_tri(tri2vtx, vtx2xyz, i_tri, q);
                let sq_dist = del_geo_core::edge3::squared_length(&pos, q);
                if sq_dist < sq_dist_min {
                    sq_dist_min = sq_dist;
                    i_tri_min = i_tri;
                }
                continue;
            }
            let (i0, i1): (usize, usize) = (child0.as_(), child1.as_());
            // push the farther child first so that the nearer one is popped first
            if min_sq_dist_to_point3(&node2aabb[i0], q) < min_sq_dist_to_point3(&node2aabb[i1], q) {
                stack.push(i1);
                stack.push(i0);
            } else {
                stack.push(i0);
                stack.push(i1);
            }
        }
        i_tri_min
    };
    wtx2xyz
        .par_iter()
        .map(|q| signed_distance_from_nearest(tri2vtx, vtx2xyz, pseudo, nearest_tri(q), q))
        .collect()
}

#[test]
fn test_signed_distance_with_bvh() {
    use rand::RngExt;
    use rand::SeedableRng;
    // generalized winding number by the solid angles (Van Oosterom & Strackee), independent of the pseudonormals
    let winding_number = |tri2vtx: &[[usize; 3]], vtx2xyz: &[[f64; 3]], q: &[f64; 3]| {
        use del_geo_core::vec3;
        let mut sum = 0.;
        for t in tri2vtx {
            let [a, b, c] = t.map(|i| vec3::sub(&vtx2xyz[i], q));
            let (la, lb, lc) = (vec3::norm(&a), vec3::norm(&b), vec3::norm(&c));
            let det = vec3::dot(&a, &vec3::cross(&b, &c));
            let den = la * lb * lc
                + vec3::dot(&a, &b) * lc
                + vec3::dot(&b, &c) * la
                + vec3::dot(&c, &a) * lb;
            sum += 2. * det.atan2(den);
        }
        sum / (4. * std::f64::consts::PI)
    };
    let (tri2vtx, vtx2xyz) = crate::trimesh3_primitive::torus_zup::<usize, f64>(0.5, 0.2, 32, 12);
    let pseudo = PseudoNormals::new(&tri2vtx, &vtx2xyz);
    let node2tri_btree = crate::bvhnodes_topdown_trimesh3::from_triangle_mesh(&tri2vtx, &vtx2xyz);
    let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh::<usize, f64, 3>(
        0,
        &node2tri_btree,
        &tri2vtx,
        &vtx2xyz,
        None,
    );
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let wtx2xyz: Vec<[f64; 3]> = (0..2000)
        .map(|_| std::array::from_fn(|_| rng.random_range(-0.9..0.9)))
        .collect();
    let dist0 = signed_distance_bruteforce(&tri2vtx, &vtx2xyz, &pseudo, &wtx2xyz);
    let dist1 = signed_distance_with_bvh(
        &tri2vtx,
        &vtx2xyz,
        &pseudo,
        &node2tri_btree,
        &node2aabb,
        &wtx2xyz,
    );
    let mut num_inside = 0;
    for ((q, &d0), &d1) in wtx2xyz.iter().zip(&dist0).zip(&dist1) {
        // the BVH finds the same nearest distance as the brute force
        assert!((d0 - d1).abs() < 1.0e-12, "{d0} {d1}");
        // the sign agrees with the winding number (1 inside, 0 outside)
        let wn = winding_number(&tri2vtx, &vtx2xyz, q);
        assert!(
            (wn - if d0 > 0. { 1. } else { 0. }).abs() < 1.0e-6,
            "{q:?} {d0} {wn}"
        );
        if d0 > 0. {
            num_inside += 1;
        }
    }
    assert!(num_inside > 0);
}
