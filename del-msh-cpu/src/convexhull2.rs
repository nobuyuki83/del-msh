//! convex hull of 2D points

/// Indices of the points on the convex hull, in counterclockwise order.
///
/// The first index is the point with the smallest y (the smallest x among ties).
/// Points in the middle of a hull edge are left out, and only the smallest index is
/// used for points at the same position. If all the points are on a line, the result is
/// its two end points. It is one index if all the points coincide, and empty for no points.
///
/// The coordinates must not be NaN.
pub fn convex_hull2<Real>(vtx2xy: &[[Real; 2]]) -> Vec<usize>
where
    Real: num_traits::Float + std::fmt::Debug,
{
    use del_geo_core::vec2::Vec2;
    // Andrew's monotone chain, sweeping the points in the order of y, then x
    let mut idxs: Vec<usize> = (0..vtx2xy.len()).collect();
    idxs.sort_by(|&i, &j| {
        let (p, q) = (vtx2xy[i], vtx2xy[j]);
        [p[1], p[0]]
            .partial_cmp(&[q[1], q[0]])
            .expect("coordinates should not be NaN")
    });
    idxs.dedup_by(|i, j| vtx2xy[*i] == vtx2xy[*j]);
    if idxs.len() < 3 {
        return idxs;
    }
    let half_hull = |sorted: &mut dyn Iterator<Item = usize>| {
        let mut chain: Vec<usize> = vec![];
        for i in sorted {
            while let [.., i0, i1] = chain[..] {
                let p01 = vtx2xy[i1].sub(&vtx2xy[i0]);
                let p02 = vtx2xy[i].sub(&vtx2xy[i0]);
                if p01.cross(&p02) > Real::zero() {
                    break; // left turn
                }
                chain.pop();
            }
            chain.push(i);
        }
        chain.pop(); // this is the first point of the other half
        chain
    };
    let mut hull = half_hull(&mut idxs.iter().copied());
    hull.extend(half_hull(&mut idxs.iter().rev().copied()));
    hull
}

#[test]
fn test_convex_hull2() {
    use del_geo_core::vec2::Vec2;
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    for _iter in 0..100 {
        let vtx2xy: Vec<_> = (0..10)
            .map(|_| del_geo_core::aabb2::sample::<_, f32>(&[-2., -2., 2., 2.], &mut rng))
            .collect();
        let polyloop2vtx = convex_hull2(&vtx2xy);
        // dbg!(&polyloop2vtx);
        {
            // checks whether all angles are less than \pi
            let num_points_polygon = polyloop2vtx.len();
            for ip1 in 0..num_points_polygon {
                let ip0 = (ip1 + num_points_polygon - 1) % num_points_polygon;
                let ip2 = (ip1 + 1) % num_points_polygon;
                assert_ne!(ip0, ip1);
                assert_ne!(ip1, ip2);
                let p1p2 = vtx2xy[polyloop2vtx[ip1]].sub(&vtx2xy[polyloop2vtx[ip0]]);
                let p2p3 = vtx2xy[polyloop2vtx[ip2]].sub(&vtx2xy[polyloop2vtx[ip1]]);
                let sin_val = p1p2.cross(&p2p3);
                let v0 = p1p2.norm() * p2p3.norm();
                assert!(sin_val > 1.0e-10 * v0);
            }
        }
        {
            // checks winding number for internal points are 2 * Pi
            let boundary_point_idx =
                std::collections::BTreeSet::<usize>::from_iter(polyloop2vtx.clone());
            let polygon: Vec<[_; 2]> = polyloop2vtx.iter().map(|&i_vtx| vtx2xy[i_vtx]).collect();
            for (i_vtx, _) in vtx2xy.iter().enumerate() {
                if boundary_point_idx.contains(&i_vtx) {
                    continue;
                }
                let wn = crate::polyloop2::winding_number(&polygon, &vtx2xy[i_vtx]);
                assert!((wn - 1.0).abs() < 1.0e-5);
            }
        }
    }
}

#[test]
fn test_convex_hull2_degenerate() {
    // coincident points, including the starting point
    let vtx2xy = [[0., 0.], [0., 0.], [1., 0.], [1., 1.], [1., 1.], [0., 1.]];
    assert_eq!(convex_hull2::<f64>(&vtx2xy), [0, 2, 3, 5]);
    // points in the middle of every edge, and at the center
    let vtx2xy: Vec<[f64; 2]> = (0..9).map(|i| [(i % 3) as f64, (i / 3) as f64]).collect();
    assert_eq!(convex_hull2(&vtx2xy), [0, 2, 8, 6]);
    // all the points are on a line
    let vtx2xy = [[1., 1.], [0., 0.], [3., 3.], [2., 2.]];
    assert_eq!(convex_hull2::<f64>(&vtx2xy), [1, 2]);
    // all the points coincide
    assert_eq!(convex_hull2(&[[1f64, 2.]; 3]), [0]);
    assert!(convex_hull2::<f64>(&[]).is_empty());
}
