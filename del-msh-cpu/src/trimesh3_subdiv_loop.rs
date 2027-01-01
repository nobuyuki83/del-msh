//! Loop subdivision of a 3D triangle mesh
//!
//! Each level splits every triangle into four and moves the vertices
//! by the weighted average of their neighbors (C. Loop 1987).
//! The limit surface is C2 except at the extraordinary vertices (valence != 6).

use std::collections::HashMap;

/// One level of Loop subdivision.
///
/// * even (original) vertices: interior vertices use Loop's weight
///   (`beta = 3/16` for valence 3, `3/(8n)` otherwise, as in pbrt),
///   boundary vertices use `(1/8, 3/4, 1/8)` with the two boundary neighbors,
///   corner vertices (not exactly two boundary neighbors) are fixed
/// * odd (edge) vertices: interior edges use `(3/8, 3/8, 1/8, 1/8)`, boundary edges the midpoint
///
/// Non-manifold edges (shared by more than two triangles) are treated as boundary edges.
/// The vertices are not projected to the limit surface.
///
/// # Return
/// `(tri2vtx, vtx2xyz)` of the refined mesh. The first `vtx2xyz.len()` vertices
/// correspond to the input vertices, followed by one vertex per edge.
/// Triangle `i` of the input is split into the triangles `4*i..4*i+4`.
pub fn subdivide_once<Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[Real; 3]],
) -> (Vec<[usize; 3]>, Vec<[Real; 3]>)
where
    Real: num_traits::Float,
{
    let w = |v: f64| Real::from(v).unwrap();
    let num_vtx = vtx2xyz.len();
    // edge (sorted vertex pair) -> vertices opposite to the edge
    let mut edge2opp = HashMap::<[usize; 2], Vec<usize>>::new();
    for tri in tri2vtx {
        for i in 0..3 {
            let (v0, v1, v2) = (tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]);
            edge2opp.entry(sorted(v0, v1)).or_default().push(v2);
        }
    }
    // deterministic edge ordering (the iteration order of HashMap is random)
    let mut edge2vtx: Vec<[usize; 2]> = edge2opp.keys().copied().collect();
    edge2vtx.sort();
    let edge2wtx: HashMap<[usize; 2], usize> = edge2vtx
        .iter()
        .enumerate()
        .map(|(i_edge, &e)| (e, num_vtx + i_edge))
        .collect();
    // vertex -> neighbors, vertex -> neighbors along the boundary
    let mut vtx2nbr = vec![Vec::<usize>::new(); num_vtx];
    let mut vtx2bnd = vec![Vec::<usize>::new(); num_vtx];
    for e in &edge2vtx {
        vtx2nbr[e[0]].push(e[1]);
        vtx2nbr[e[1]].push(e[0]);
        if edge2opp[e].len() != 2 {
            vtx2bnd[e[0]].push(e[1]);
            vtx2bnd[e[1]].push(e[0]);
        }
    }
    let mut wtx2xyz = Vec::<[Real; 3]>::with_capacity(num_vtx + edge2vtx.len());
    // even vertices
    for i_vtx in 0..num_vtx {
        let p = vtx2xyz[i_vtx];
        let bnd = &vtx2bnd[i_vtx];
        let nbr = &vtx2nbr[i_vtx];
        let q = if bnd.len() == 2 {
            weighted(&[
                (&p, w(0.75)),
                (&vtx2xyz[bnd[0]], w(0.125)),
                (&vtx2xyz[bnd[1]], w(0.125)),
            ])
        } else if !bnd.is_empty() || nbr.is_empty() {
            p // corner or isolated vertex: keep it fixed
        } else {
            let n = nbr.len() as f64;
            let beta = if nbr.len() == 3 {
                3. / 16.
            } else {
                3. / (8. * n)
            };
            let mut q = p.map(|v| v * w(1. - n * beta));
            for &j in nbr {
                for k in 0..3 {
                    q[k] = q[k] + w(beta) * vtx2xyz[j][k];
                }
            }
            q
        };
        wtx2xyz.push(q);
    }
    // odd vertices
    for e in &edge2vtx {
        let (a, b) = (&vtx2xyz[e[0]], &vtx2xyz[e[1]]);
        let opp = &edge2opp[e];
        let q = if opp.len() == 2 {
            weighted(&[
                (a, w(0.375)),
                (b, w(0.375)),
                (&vtx2xyz[opp[0]], w(0.125)),
                (&vtx2xyz[opp[1]], w(0.125)),
            ])
        } else {
            weighted(&[(a, w(0.5)), (b, w(0.5))])
        };
        wtx2xyz.push(q);
    }
    // four children per triangle
    let mut trin2wtx = Vec::<[usize; 3]>::with_capacity(tri2vtx.len() * 4);
    for &[v0, v1, v2] in tri2vtx {
        let e01 = edge2wtx[&sorted(v0, v1)];
        let e12 = edge2wtx[&sorted(v1, v2)];
        let e20 = edge2wtx[&sorted(v2, v0)];
        trin2wtx.push([v0, e01, e20]);
        trin2wtx.push([v1, e12, e01]);
        trin2wtx.push([v2, e20, e12]);
        trin2wtx.push([e01, e12, e20]);
    }
    (trin2wtx, wtx2xyz)
}

/// Apply `levels` levels of Loop subdivision (see [`subdivide_once`]).
pub fn subdivide<Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[Real; 3]],
    levels: usize,
) -> (Vec<[usize; 3]>, Vec<[Real; 3]>)
where
    Real: num_traits::Float,
{
    let mut tri2vtx = tri2vtx.to_vec();
    let mut vtx2xyz = vtx2xyz.to_vec();
    for _ in 0..levels {
        (tri2vtx, vtx2xyz) = subdivide_once(&tri2vtx, &vtx2xyz);
    }
    (tri2vtx, vtx2xyz)
}

fn sorted(a: usize, b: usize) -> [usize; 2] {
    if a < b {
        [a, b]
    } else {
        [b, a]
    }
}

fn weighted<Real>(pw: &[(&[Real; 3], Real)]) -> [Real; 3]
where
    Real: num_traits::Float,
{
    let mut q = [Real::zero(); 3];
    for (p, w) in pw {
        for k in 0..3 {
            q[k] = q[k] + *w * p[k];
        }
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    /// regular tetrahedron (closed, all vertices have valence 3)
    fn tetrahedron() -> (Vec<[usize; 3]>, Vec<[f64; 3]>) {
        let vtx2xyz = vec![[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]];
        let tri2vtx = vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
        (tri2vtx, vtx2xyz)
    }

    /// regular octahedron (closed, all vertices have valence 4)
    fn octahedron() -> (Vec<[usize; 3]>, Vec<[f64; 3]>) {
        let vtx2xyz = vec![
            [1., 0., 0.],
            [-1., 0., 0.],
            [0., 1., 0.],
            [0., -1., 0.],
            [0., 0., 1.],
            [0., 0., -1.],
        ];
        let tri2vtx = vec![
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        (tri2vtx, vtx2xyz)
    }

    fn num_edges(tri2vtx: &[[usize; 3]], num_vtx: usize) -> usize {
        crate::edge2vtx::from_triangle_mesh(tri2vtx, num_vtx).len()
    }

    /// every edge of a closed 2-manifold is shared by exactly two triangles
    fn is_closed_manifold(tri2vtx: &[[usize; 3]]) -> bool {
        let mut edge2cnt = HashMap::<[usize; 2], usize>::new();
        for tri in tri2vtx {
            for i in 0..3 {
                *edge2cnt
                    .entry(sorted(tri[i], tri[(i + 1) % 3]))
                    .or_default() += 1;
            }
        }
        edge2cnt.values().all(|&c| c == 2)
    }

    #[test]
    fn test_tetrahedron_weights() {
        let (tri2vtx, vtx2xyz) = tetrahedron();
        let (tri2vtx1, vtx2xyz1) = subdivide(&tri2vtx, &vtx2xyz, 1);
        assert_eq!(tri2vtx1.len(), 16);
        assert_eq!(vtx2xyz1.len(), 4 + 6);
        // even vertex with valence 3: (1 - 3*3/16) p + 3/16 (sum of the others) = p/4,
        // because the sum of all four vertices is zero
        for i_vtx in 0..4 {
            for k in 0..3 {
                assert!((vtx2xyz1[i_vtx][k] - 0.25 * vtx2xyz[i_vtx][k]).abs() < 1.0e-12);
            }
        }
        // odd vertex: 3/8 (a + b) + 1/8 (c + d) = 1/4 (a + b), since a + b + c + d = 0
        let edges = {
            let mut e: Vec<[usize; 2]> = crate::edge2vtx::from_triangle_mesh(&tri2vtx, 4)
                .iter()
                .map(|e| sorted(e[0], e[1]))
                .collect();
            e.sort();
            e
        };
        for (i_edge, [a, b]) in edges.iter().enumerate() {
            for k in 0..3 {
                let expected = 0.25 * (vtx2xyz[*a][k] + vtx2xyz[*b][k]);
                assert!((vtx2xyz1[4 + i_edge][k] - expected).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn test_topology_of_closed_mesh() {
        let (tri2vtx, vtx2xyz) = octahedron();
        let mut tri2vtx1 = tri2vtx.clone();
        let mut vtx2xyz1 = vtx2xyz.clone();
        for _level in 0..3 {
            let num_tri = tri2vtx1.len();
            let num_vtx = vtx2xyz1.len();
            let num_edge = num_edges(&tri2vtx1, num_vtx);
            (tri2vtx1, vtx2xyz1) = subdivide_once(&tri2vtx1, &vtx2xyz1);
            assert_eq!(tri2vtx1.len(), num_tri * 4);
            assert_eq!(vtx2xyz1.len(), num_vtx + num_edge);
            assert!(is_closed_manifold(&tri2vtx1));
            // Euler characteristic of a sphere is preserved
            let num_edge1 = num_edges(&tri2vtx1, vtx2xyz1.len());
            let euler = vtx2xyz1.len() as i64 - num_edge1 as i64 + tri2vtx1.len() as i64;
            assert_eq!(euler, 2);
        }
    }

    #[test]
    fn test_affine_invariance() {
        // the weights sum to one, so subdivision commutes with affine maps
        let (tri2vtx, vtx2xyz) = crate::io::wavefront_obj::load_tri_mesh::<_, usize, f64>(
            "../asset/bunny_1k.obj",
            Some(1.0),
        )
        .unwrap();
        let affine = |p: &[f64; 3]| {
            [
                2. * p[0] + 0.3 * p[1] + 1.0,
                -0.5 * p[1] + 0.2 * p[2] - 2.0,
                0.1 * p[0] + 1.5 * p[2] + 0.5,
            ]
        };
        let (tri2vtx_a, vtx2xyz_a) = subdivide(&tri2vtx, &vtx2xyz, 2);
        let vtx2xyz_mapped: Vec<[f64; 3]> = vtx2xyz.iter().map(affine).collect();
        let (tri2vtx_b, vtx2xyz_b) = subdivide(&tri2vtx, &vtx2xyz_mapped, 2);
        assert_eq!(tri2vtx_a, tri2vtx_b);
        for (pa, pb) in vtx2xyz_a.iter().zip(vtx2xyz_b.iter()) {
            let pa = affine(pa);
            for k in 0..3 {
                assert!((pa[k] - pb[k]).abs() < 1.0e-9);
            }
        }
    }

    #[test]
    fn test_planar_mesh_with_boundary() {
        // a flat open quad stays flat (the corners are rounded off: no crease rule)
        let vtx2xyz = vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        let tri2vtx = vec![[0, 1, 2], [2, 3, 0]];
        let (tri2vtx1, vtx2xyz1) = subdivide(&tri2vtx, &vtx2xyz, 3);
        assert_eq!(tri2vtx1.len(), 2 * 64);
        assert!(vtx2xyz1.iter().all(|p| p[2] == 0.));
        // the convex hull property: every vertex stays inside the unit square
        assert!(vtx2xyz1
            .iter()
            .all(|p| (0. ..=1.).contains(&p[0]) && (0. ..=1.).contains(&p[1])));
        // each of the 4 boundary edges is split into 2^3 boundary edges
        let num_bnd_edges = {
            let mut edge2cnt = HashMap::<[usize; 2], usize>::new();
            for tri in &tri2vtx1 {
                for i in 0..3 {
                    *edge2cnt
                        .entry(sorted(tri[i], tri[(i + 1) % 3]))
                        .or_default() += 1;
                }
            }
            edge2cnt.values().filter(|&&c| c == 1).count()
        };
        assert_eq!(num_bnd_edges, 4 * 8);
    }

    #[test]
    fn test_convergence_to_limit_surface() {
        // the octahedron shrinks inside its convex hull and the change between
        // successive levels decreases geometrically
        let (tri2vtx, vtx2xyz) = octahedron();
        let mut prev = vtx2xyz.clone();
        let mut tri2vtx1 = tri2vtx;
        let mut vtx2xyz1 = vtx2xyz;
        let mut prev_diff = f64::MAX;
        for _level in 0..5 {
            (tri2vtx1, vtx2xyz1) = subdivide_once(&tri2vtx1, &vtx2xyz1);
            // the original 6 vertices always come first
            let diff = (0..6)
                .map(|i| {
                    let d = [0, 1, 2].map(|k| vtx2xyz1[i][k] - prev[i][k]);
                    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                })
                .fold(0., f64::max);
            assert!(diff < prev_diff * 0.7, "{} {}", diff, prev_diff);
            prev_diff = diff;
            prev = vtx2xyz1.clone();
            // inside the convex hull |x| + |y| + |z| <= 1
            assert!(vtx2xyz1
                .iter()
                .all(|p| p[0].abs() + p[1].abs() + p[2].abs() <= 1. + 1.0e-12));
        }
        assert!(prev_diff < 1.0e-2);
    }

    #[test]
    fn test_bunny() {
        let (tri2vtx, vtx2xyz) = crate::io::wavefront_obj::load_tri_mesh::<_, usize, f32>(
            "../asset/bunny_1k.obj",
            Some(1.0),
        )
        .unwrap();
        let num_edge = num_edges(&tri2vtx, vtx2xyz.len());
        let (tri2vtx1, vtx2xyz1) = subdivide(&tri2vtx, &vtx2xyz, 1);
        assert_eq!(tri2vtx1.len(), tri2vtx.len() * 4);
        assert_eq!(vtx2xyz1.len(), vtx2xyz.len() + num_edge);
        assert!(vtx2xyz1.iter().all(|p| p.iter().all(|v| v.is_finite())));
        // smoothing shrinks the mesh slightly but keeps its size
        let area0 = crate::trimesh3::area(&tri2vtx, &vtx2xyz);
        let area1 = crate::trimesh3::area(&tri2vtx1, &vtx2xyz1);
        assert!(area1 < area0 && area1 > 0.8 * area0, "{} {}", area0, area1);
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out).unwrap();
        crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
            path_dir_out.join("trimesh3_subdiv_loop__bunny.obj"),
            &tri2vtx1,
            &vtx2xyz1,
        )
        .unwrap();
    }
}
