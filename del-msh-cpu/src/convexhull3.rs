//! convex hull of 3D points

/// Triangles of the convex hull, with the normals pointing outward.
///
/// The result is a closed triangle mesh that indexes `vtx2xyz`. Flat faces with more than
/// three points are triangulated arbitrarily, and a point in the middle of a flat face or of
/// a straight edge may or may not be used. It is empty if all the points are on a plane up to the
/// rounding error.
///
/// The points are added one by one, so the cost is the number of points times the size of the hull.
/// No point is outside the hull, because the side of a point is computed exactly.
///
/// The coordinates must not be NaN.
pub fn convex_hull3<Real>(vtx2xyz: &[[Real; 3]]) -> Vec<[usize; 3]>
where
    Real: num_traits::Float,
{
    let Some(tet) = initial_tetrahedron(vtx2xyz) else {
        return vec![];
    };
    let [i0, i1, i2, i3] = tet;
    let mut tri2vtx = vec![[i1, i2, i3], [i0, i3, i2], [i0, i1, i3], [i0, i2, i1]];
    let mut visible_edges = std::collections::HashSet::<(usize, usize)>::new();
    for (i_vtx, p) in vtx2xyz.iter().enumerate() {
        if tet.contains(&i_vtx) {
            continue;
        }
        // remove the triangles that the point is in front of
        let mut visible_tris: Vec<[usize; 3]> = vec![];
        tri2vtx.retain(|tri: &[usize; 3]| {
            let [p0, p1, p2] = tri.map(|i| vtx2xyz[i]);
            // An inconsistent sign due to the rounding error would make a hole in the hull
            let is_visible = del_geo_core::tet::orientation(&p0, &p1, &p2, p) > 0;
            if is_visible {
                visible_tris.push(*tri);
            }
            !is_visible
        });
        // connect the point to the boundary of the hole
        let edges = |tri: &[usize; 3]| [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        visible_edges.clear();
        visible_edges.extend(visible_tris.iter().flat_map(edges));
        for (j0, j1) in visible_tris.iter().flat_map(edges) {
            if !visible_edges.contains(&(j1, j0)) {
                tri2vtx.push([i_vtx, j0, j1]);
            }
        }
    }
    tri2vtx
}

/// Four points that make a large tetrahedron with a positive volume.
/// `None` if all the points are on a plane up to the rounding error.
fn initial_tetrahedron<Real>(vtx2xyz: &[[Real; 3]]) -> Option<[usize; 4]>
where
    Real: num_traits::Float,
{
    use del_geo_core::vec3::Vec3;
    let farthest = |dist: &dyn Fn(&[Real; 3]) -> Real| {
        let mut best = (0, Real::zero());
        for (i_vtx, p) in vtx2xyz.iter().enumerate() {
            let d = dist(p);
            if d > best.1 {
                best = (i_vtx, d);
            }
        }
        best
    };
    let p0 = vtx2xyz.first()?;
    // farthest from the point, then from the line, and then from the plane
    let (i1, len) = farthest(&|p| p.sub(p0).norm());
    let eps = Real::from(16).unwrap() * Real::epsilon() * len;
    if len <= Real::zero() {
        return None;
    }
    let dir = vtx2xyz[i1].sub(p0).scale(Real::one() / len);
    let (i2, height) = farthest(&|p| dir.cross(&p.sub(p0)).norm());
    if height <= eps {
        return None;
    }
    let nrm = dir.cross(&vtx2xyz[i2].sub(p0)).scale(Real::one() / height);
    let (i3, height) = farthest(&|p| p.sub(p0).dot(&nrm).abs());
    if height <= eps {
        return None;
    }
    match del_geo_core::tet::orientation(p0, &vtx2xyz[i1], &vtx2xyz[i2], &vtx2xyz[i3]) {
        1 => Some([0, i1, i2, i3]),
        -1 => Some([0, i2, i1, i3]),
        _ => None,
    }
}

/// check that the mesh is closed, is a topological sphere, and exactly has all the points
/// inside. return the volume
#[cfg(test)]
fn check_convex_hull3(tri2vtx: &[[usize; 3]], vtx2xyz: &[[f64; 3]]) -> f64 {
    use std::collections::BTreeSet;
    let edges: Vec<(usize, usize)> = tri2vtx
        .iter()
        .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
        .collect();
    let edge_set = BTreeSet::from_iter(edges.iter().copied());
    assert_eq!(edges.len(), edge_set.len());
    assert!(edges.iter().all(|&(i, j)| edge_set.contains(&(j, i))));
    let num_vtx = BTreeSet::from_iter(tri2vtx.iter().flatten()).len();
    assert_eq!(num_vtx + tri2vtx.len(), edges.len() / 2 + 2);
    let mut volume = 0.;
    for tri in tri2vtx {
        let [p0, p1, p2] = tri.map(|i| vtx2xyz[i]);
        let side = |p: &[f64; 3]| del_geo_core::tet::orientation(&p0, &p1, &p2, p);
        assert!(vtx2xyz.iter().all(|p| side(p) <= 0));
        assert!(vtx2xyz.iter().any(|p| side(p) < 0)); // the triangle is not degenerate
        volume += del_geo_core::tet::volume(&vtx2xyz[0], &p0, &p1, &p2);
    }
    volume
}

#[test]
fn test_convex_hull3() -> anyhow::Result<()> {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    for iter in 0..100 {
        let vtx2xyz: Vec<[f64; 3]> = (0..100)
            .map(|_| std::array::from_fn(|_| rng.random::<f64>() * 2. - 1.))
            .collect();
        let tri2vtx = convex_hull3(&vtx2xyz);
        let volume = check_convex_hull3(&tri2vtx, &vtx2xyz);
        assert!(volume > 0. && volume < 8.);
        if iter == 0 {
            let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
            std::fs::create_dir_all(path_dir_out)?;
            crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
                path_dir_out.join("convexhull3__convex_hull3.obj"),
                &tri2vtx,
                &vtx2xyz,
            )?;
        }
        // single precision
        let vtx2xyz: Vec<[f32; 3]> = vtx2xyz.iter().map(|p| p.map(|x| x as f32)).collect();
        let tri2vtx = convex_hull3(&vtx2xyz);
        let vtx2xyz: Vec<[f64; 3]> = vtx2xyz.iter().map(|p| p.map(|x| x as f64)).collect();
        check_convex_hull3(&tri2vtx, &vtx2xyz);
    }
    Ok(())
}

#[test]
fn test_convex_hull3_degenerate() {
    // grid points of a cube: the first points are on a line, and many points are on the faces
    let vtx2xyz: Vec<[f64; 3]> = (0..64)
        .map(|i| [(i % 4) as f64, (i / 4 % 4) as f64, (i / 16) as f64])
        .collect();
    let volume = check_convex_hull3(&convex_hull3(&vtx2xyz), &vtx2xyz);
    assert!((volume - 27.).abs() < 1.0e-10);
    // rotated grid, where the points on a face are not exactly on a plane
    let (s, c) = 0.7f64.sin_cos();
    let vtx2xyz: Vec<[f64; 3]> = vtx2xyz
        .iter()
        .map(|&[x, y, z]| [c * x - s * y, s * x + c * y, z])
        .map(|[x, y, z]| [x, c * y - s * z, s * y + c * z])
        .collect();
    let volume = check_convex_hull3(&convex_hull3(&vtx2xyz), &vtx2xyz);
    assert!((volume - 27.).abs() < 1.0e-10);
    // every point is duplicated
    let vtx2xyz: Vec<[f64; 3]> = vtx2xyz.iter().flat_map(|&p| [p, p]).collect();
    let volume = check_convex_hull3(&convex_hull3(&vtx2xyz), &vtx2xyz);
    assert!((volume - 27.).abs() < 1.0e-10);
    // on a tilted plane, on a line, coincident, and no points
    let plane: Vec<[f64; 3]> = (0..25)
        .map(|i| [(i % 5) as f64 * 0.1, (i / 5) as f64 * 0.1])
        .map(|[x, y]| [x, y, 0.3 * x + 0.7 * y])
        .collect();
    assert!(convex_hull3(&plane).is_empty());
    let line: Vec<[f64; 3]> = (0..5)
        .map(|i| [0.1, 0.3, 0.7].map(|x| x * i as f64))
        .collect();
    assert!(convex_hull3(&line).is_empty());
    assert!(convex_hull3(&[[1f64, 2., 3.]; 5]).is_empty());
    assert!(convex_hull3::<f64>(&[]).is_empty());
}

/// The points on the faces of a cube have noise comparable to the rounding error
#[test]
fn test_convex_hull3_noisy_grid() {
    use rand::{RngExt, SeedableRng};
    for seed in 0..20 {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(seed);
        for noise in [1.0e-16, 1.0e-15, 3.0e-15, 1.0e-14, 1.0e-13, 1.0e-12] {
            let vtx2xyz: Vec<[f64; 3]> = (0..216)
                .map(|i| [i % 6, i / 6 % 6, i / 36])
                .map(|p| p.map(|j| j as f64 * 0.36 - 0.9 + noise * (rng.random::<f64>() * 2. - 1.)))
                .collect();
            let volume = check_convex_hull3(&convex_hull3(&vtx2xyz), &vtx2xyz);
            assert!((volume - 1.8f64.powi(3)).abs() < 1.0e-10);
        }
    }
}
