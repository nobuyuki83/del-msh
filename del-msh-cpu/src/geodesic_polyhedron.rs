//! geodesic polyhedron: triangle mesh of a sphere made by subdividing the icosahedron
//!
//! Compared to the sphere by the longitude and latitude (see `trimesh3_primitive::sphere_yup`),
//! the triangles have similar sizes and there are no poles.

/// regular icosahedron (12 vertices and 20 triangles)
///
/// The triangles are oriented such that their normals point outward.
///
/// * `radius` - radius of the circumscribed sphere
///
/// # Return
/// `(tri2vtx, vtx2xyz)`
pub fn icosahedron<Real>(radius: Real) -> (Vec<[usize; 3]>, Vec<[Real; 3]>)
where
    Real: num_traits::Float,
{
    let (o, one) = (Real::zero(), Real::one());
    let two = one + one;
    let golden = (one + (two + two + one).sqrt()) / two;
    let i = radius / (one + golden * golden).sqrt();
    let p = golden * i;
    let vtx2xyz = vec![
        [o, -i, -p],
        [o, -i, p],
        [o, i, -p],
        [o, i, p],
        [-p, o, -i],
        [p, o, -i],
        [-p, o, i],
        [p, o, i],
        [-i, -p, o],
        [-i, p, o],
        [i, -p, o],
        [i, p, o],
    ];
    let tri2vtx = vec![
        [7, 11, 3],
        [11, 9, 3],
        [9, 6, 3],
        [6, 1, 3],
        [1, 7, 3],
        [2, 5, 0],
        [4, 2, 0],
        [8, 4, 0],
        [10, 8, 0],
        [5, 10, 0],
        [11, 7, 5],
        [9, 11, 2],
        [6, 9, 4],
        [1, 6, 8],
        [7, 1, 10],
        [5, 2, 11],
        [2, 4, 9],
        [4, 8, 6],
        [8, 10, 1],
        [10, 5, 7],
    ];
    (tri2vtx, vtx2xyz)
}

/// geodesic polyhedron by subdividing the icosahedron
///
/// Each level splits every triangle into four by adding the vertices at the middle of the edges.
/// The added vertices are projected on the sphere. The mesh has `20 * 4^num_subdiv` triangles and
/// `10 * 4^num_subdiv + 2` vertices.
///
/// This is a port of `MeshTri3D_GeodesicPolyhedron` in delfem2, which corresponds to
/// `radius = sqrt((5 + sqrt(5)) / 2)` and `num_subdiv = 1`.
///
/// * `radius` - radius of the sphere
/// * `num_subdiv` - number of the subdivisions (`0` for the icosahedron)
///
/// # Return
/// `(tri2vtx, vtx2xyz)` where the triangles are oriented such that their normals point outward.
/// The vertices of the coarser level come first, followed by one vertex per edge.
pub fn geodesic_polyhedron<Real>(
    radius: Real,
    num_subdiv: usize,
) -> (Vec<[usize; 3]>, Vec<[Real; 3]>)
where
    Real: num_traits::Float,
{
    let (mut tri2vtx, mut vtx2xyz) = icosahedron(radius);
    for _ in 0..num_subdiv {
        (tri2vtx, vtx2xyz) = subdivide_once(&tri2vtx, vtx2xyz, radius);
    }
    (tri2vtx, vtx2xyz)
}

fn subdivide_once<Real>(
    tri2vtx: &[[usize; 3]],
    mut vtx2xyz: Vec<[Real; 3]>,
    radius: Real,
) -> (Vec<[usize; 3]>, Vec<[Real; 3]>)
where
    Real: num_traits::Float,
{
    use del_geo_core::vec3::Vec3;
    let num_vtx = vtx2xyz.len();
    let edge2vtx = crate::edge2vtx::from_triangle_mesh(tri2vtx, num_vtx);
    // sorted vertex pair -> vertex at the middle of the edge
    let mut edge2mid = std::collections::HashMap::<[usize; 2], usize>::new();
    for (i_edge, &[i0, i1]) in edge2vtx.iter().enumerate() {
        edge2mid.insert([i0.min(i1), i0.max(i1)], num_vtx + i_edge);
        let mid = vtx2xyz[i0].add(&vtx2xyz[i1]);
        vtx2xyz.push(mid.scale(radius / mid.norm()));
    }
    let tri2vtx = tri2vtx
        .iter()
        .flat_map(|&[i0, i1, i2]| {
            let mid = |i: usize, j: usize| edge2mid[&[i.min(j), i.max(j)]];
            let (m01, m12, m20) = (mid(i0, i1), mid(i1, i2), mid(i2, i0));
            [
                [i0, m01, m20],
                [i1, m12, m01],
                [i2, m20, m12],
                [m01, m12, m20],
            ]
        })
        .collect();
    (tri2vtx, vtx2xyz)
}

#[cfg(test)]
mod tests {
    use super::*;
    use del_geo_core::vec3::Vec3;

    #[test]
    fn test_icosahedron() {
        let radius = 1.7f64;
        let (tri2vtx, vtx2xyz) = icosahedron(radius);
        // all the edges have the same length
        let len = radius * 4. / (10. + 2. * 5f64.sqrt()).sqrt();
        for [i0, i1] in crate::edge2vtx::from_triangle_mesh(&tri2vtx, vtx2xyz.len()) {
            assert!((vtx2xyz[i0].sub(&vtx2xyz[i1]).norm() - len).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_geodesic_polyhedron() {
        let radius = 1.7f64;
        let vol_sphere = 4. / 3. * std::f64::consts::PI * radius.powi(3);
        let mut err_prev = f64::MAX;
        for num_subdiv in 0..5 {
            let (tri2vtx, vtx2xyz) = geodesic_polyhedron(radius, num_subdiv);
            let n = 4usize.pow(num_subdiv as u32);
            assert_eq!(tri2vtx.len(), 20 * n);
            assert_eq!(vtx2xyz.len(), 10 * n + 2);
            assert!(vtx2xyz.iter().all(|p| (p.norm() - radius).abs() < 1.0e-12));
            // closed manifold with the consistent orientation: every directed edge appears once
            // together with its opposite
            let edges: std::collections::HashSet<[usize; 2]> = tri2vtx
                .iter()
                .flat_map(|&[i0, i1, i2]| [[i0, i1], [i1, i2], [i2, i0]])
                .collect();
            assert_eq!(edges.len(), 60 * n);
            assert!(edges.iter().all(|&[i, j]| edges.contains(&[j, i])));
            // the triangles face outward and the volume converges to the sphere in the 2nd order
            let mut vol = 0.;
            for &[i0, i1, i2] in &tri2vtx {
                let v = vtx2xyz[i0].dot(&vtx2xyz[i1].cross(&vtx2xyz[i2])) / 6.;
                assert!(v > 0.);
                vol += v;
            }
            let err = vol_sphere - vol;
            assert!(err > 0. && err < err_prev * 0.35);
            err_prev = err;
        }
    }

    /// the mesh generated in delfem2 (radius of the icosahedron with the edge length of two)
    #[test]
    fn test_delfem2() {
        let radius = ((5. + 5f64.sqrt()) * 0.5).sqrt();
        let (tri2vtx, vtx2xyz) = geodesic_polyhedron(radius, 1);
        assert_eq!((tri2vtx.len(), vtx2xyz.len()), (80, 42));
        let golden = (1. + 5f64.sqrt()) * 0.5;
        assert!(vtx2xyz[0].sub(&[0., -1., -golden]).norm() < 1.0e-12);
        assert!(vtx2xyz[11].sub(&[1., golden, 0.]).norm() < 1.0e-12);
    }
}
