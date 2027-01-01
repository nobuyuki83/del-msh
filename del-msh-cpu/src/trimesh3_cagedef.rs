//! Cage-based deformation using the 3D mean value coordinates.
//!
//! The points are expressed as the weighted sums of the vertices of a cage, which is a closed
//! triangle mesh. When the vertices of the cage move, the points follow them with the same weights.
//! 1. compute the weights for the initial shape by [`mean_value_coordinates`]
//! 2. move the vertices of the cage, and compute the deformed shape by [`deform`]
//!
//! To use several cages at once, concatenate them into one mesh.
//!
//! This is a port of `cagedef.h` and the demo `104_CageDef3Mvc` of delfem2, based on
//! Tao Ju, Scott Schaefer, and Joe Warren. 2005.
//! "Mean value coordinates for closed triangular meshes". ACM Trans. Graph. 24, 3, 561-566.

/// Mean value coordinates of the point `p` with respect to a closed triangle mesh.
///
/// Returns the weight of each vertex of the cage. The weights sum to one, and they reproduce `p`
/// as the weighted sum of the vertices.
///
/// * The point can be outside the cage, and the cage can be non-convex. The weights can be
///   negative in these cases.
/// * The triangles need to be oriented consistently, either outward or inward.
///   With several disjoint cages, all of them need to have the same orientation.
/// * If `p` is on a triangle, the weights are its barycentric coordinates.
pub fn mean_value_coordinates_at_point<Real>(
    tri2vtx_cage: &[[usize; 3]],
    vtx2xyz_cage: &[[Real; 3]],
    p: &[Real; 3],
) -> Vec<Real>
where
    Real: num_traits::Float,
{
    use del_geo_core::tri3;
    let zero = Real::zero();
    let mut vtx2weight = vec![zero; vtx2xyz_cage.len()];
    for tri in tri2vtx_cage {
        let [p0, p1, p2] = tri.map(|i_vtx| &vtx2xyz_cage[i_vtx]);
        let Some(weights) = tri3::mean_value_weights(p0, p1, p2, p) else {
            vtx2weight.fill(zero);
            let bc = tri3::to_barycentric_coords(p0, p1, p2, p);
            for (&i_vtx, w) in tri.iter().zip(bc) {
                vtx2weight[i_vtx] = w;
            }
            return vtx2weight;
        };
        for (&i_vtx, w) in tri.iter().zip(weights) {
            vtx2weight[i_vtx] = vtx2weight[i_vtx] + w;
        }
    }
    let sum = vtx2weight.iter().fold(zero, |sum, &w| sum + w);
    vtx2weight.iter_mut().for_each(|w| *w = *w / sum);
    vtx2weight
}

/// Mean value coordinates of many points, see [`mean_value_coordinates_at_point`].
///
/// Returns the row-major dense matrix with the size of `vtx2xyz.len()` x `vtx2xyz_cage.len()`.
pub fn mean_value_coordinates<Real>(
    vtx2xyz: &[[Real; 3]],
    tri2vtx_cage: &[[usize; 3]],
    vtx2xyz_cage: &[[Real; 3]],
) -> Vec<Real>
where
    Real: num_traits::Float + Send + Sync,
{
    use rayon::prelude::*;
    vtx2xyz
        .par_iter()
        .flat_map(|p| mean_value_coordinates_at_point(tri2vtx_cage, vtx2xyz_cage, p))
        .collect()
}

/// Positions of the points after the deformation of the cage.
///
/// * `weights` - matrix computed by [`mean_value_coordinates`]
/// * `vtx2xyz_cage` - deformed positions of the vertices of the cage
pub fn deform<Real>(weights: &[Real], vtx2xyz_cage: &[[Real; 3]]) -> Vec<[Real; 3]>
where
    Real: num_traits::Float,
{
    use del_geo_core::vec3::Vec3;
    assert!(!vtx2xyz_cage.is_empty());
    assert_eq!(weights.len() % vtx2xyz_cage.len(), 0);
    weights
        .chunks_exact(vtx2xyz_cage.len())
        .map(|vtx2weight| {
            let mut p = [Real::zero(); 3];
            for (&w, xyz) in vtx2weight.iter().zip(vtx2xyz_cage) {
                p.add_in_place(&xyz.scale(w));
            }
            p
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{deform, mean_value_coordinates, mean_value_coordinates_at_point};
    use crate::trimesh3::{TriMesh3Owned, TriMesh3Ref};
    use del_geo_core::vec3::Vec3;

    type TriMesh = TriMesh3Owned<usize, f64>;

    const NUM_FRAME: usize = 200;

    fn cuboid_surface(pmin: [f64; 3], pmax: [f64; 3]) -> TriMesh {
        let (tri2vtx, vtx2xyz) = crate::quadmesh3::cuboid_surface(pmin, pmax);
        TriMesh { tri2vtx, vtx2xyz }
    }

    fn concatenate(mut a: TriMesh, b: TriMesh) -> TriMesh {
        let offset = a.vtx2xyz.len();
        a.tri2vtx
            .extend(b.tri2vtx.into_iter().map(|tri| tri.map(|i| i + offset)));
        a.vtx2xyz.extend(b.vtx2xyz);
        a
    }

    fn assert_near(a: &[[f64; 3]], b: &[[f64; 3]], tol: f64) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!(a.sub(b).norm() < tol, "{a:?} {b:?}");
        }
    }

    /// Animate the bunny with the cage. The initial shapes are saved as OBJ files,
    /// and the motions as PC2 files.
    /// * `time2cage` - positions of the vertices of the cage at the given time
    /// * `check` - called with the positions of the vertices of the cage and those of the bunny
    fn animate(
        name: &str,
        mesh: TriMesh3Ref<'_, usize, f64>,
        cage: TriMesh3Ref<'_, usize, f64>,
        weights: &[f64],
        time2cage: impl Fn(f64) -> Vec<[f64; 3]>,
        check: impl Fn(&[[f64; 3]], &[[f64; 3]]),
    ) -> anyhow::Result<()> {
        use crate::io::wavefront_obj::save_tri2vtx_vtx2xyz;
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out)?;
        let path = |detail: &str| path_dir_out.join(format!("trimesh3_cagedef__{name}__{detail}"));
        save_tri2vtx_vtx2xyz(path("bunny.obj"), mesh.tri2vtx, mesh.vtx2xyz)?;
        save_tri2vtx_vtx2xyz(path("cage.obj"), cage.tri2vtx, cage.vtx2xyz)?;
        let new_cache = |detail: &str, num_vtx: usize| {
            crate::io::pc2::Writer::new(path(detail), num_vtx, 0., 1.)
        };
        let mut cache = new_cache("bunny.pc2", mesh.vtx2xyz.len())?;
        let mut cache_cage = new_cache("cage.pc2", cage.vtx2xyz.len())?;
        for i_frame in 0..NUM_FRAME {
            let vtx2xyz_cage = time2cage(i_frame as f64 / 30.);
            let vtx2xyz = deform(weights, &vtx2xyz_cage);
            check(&vtx2xyz_cage, &vtx2xyz);
            cache.write_frame(vtx2xyz.as_flattened())?;
            cache_cage.write_frame(vtx2xyz_cage.as_flattened())?;
        }
        cache.finish()?;
        cache_cage.finish()
    }

    fn bunny() -> anyhow::Result<TriMesh> {
        let (tri2vtx, vtx2xyz) =
            crate::io::wavefront_obj::load_tri_mesh("../asset/bunny_1k.obj", Some(1.0))?;
        Ok(TriMesh { tri2vtx, vtx2xyz })
    }

    /// `Example1` of the demo: the bunny is inside a box, and each corner of the box moves
    #[test]
    fn test_single_cage() -> anyhow::Result<()> {
        use std::f64::consts::PI;
        let mesh = bunny()?;
        let cage = cuboid_surface([-0.6; 3], [0.6; 3]);
        let weights = mean_value_coordinates(&mesh.vtx2xyz, &cage.tri2vtx, &cage.vtx2xyz);
        // the weights are positive because all the points are inside the convex cage
        assert!(weights.iter().all(|&w| w > 0.));
        assert_near(&deform(&weights, &cage.vtx2xyz), &mesh.vtx2xyz, 1.0e-10);
        let time2cage = |time: f64| {
            let disp = |i_vtx: usize, i_dim: usize| {
                0.1 * (time * i_vtx as f64 + PI * 2. / 3. * i_dim as f64).sin()
            };
            let cage = cage.vtx2xyz.iter().enumerate();
            cage.map(|(i, p)| std::array::from_fn(|d| p[d] + disp(i, d)))
                .collect()
        };
        // the deformed shape is inside the bounding box of the cage
        let check = |vtx2xyz_cage: &[[f64; 3]], vtx2xyz: &[[f64; 3]]| {
            let aabb = crate::vtx2xyz::aabb3(vtx2xyz_cage, 0.);
            for p in vtx2xyz {
                assert!((0..3).all(|d| aabb[d] < p[d] && p[d] < aabb[d + 3]));
            }
        };
        animate(
            "single_cage",
            mesh.as_ref(),
            cage.as_ref(),
            &weights,
            time2cage,
            check,
        )
    }

    /// `Example2` of the demo: two boxes intersect with the bunny, and only one of them moves
    #[test]
    fn test_two_cages() -> anyhow::Result<()> {
        let mesh = bunny()?;
        let cage0 = cuboid_surface([-0.3, -0.3, 0.2], [0.3, 0.3, 0.4]);
        let cage1 = cuboid_surface([-0.3, -0.3, -0.4], [0.3, 0.3, -0.2]);
        let num_vtx_cage0 = cage0.vtx2xyz.len();
        let cage = concatenate(cage0, cage1);
        let weights = mean_value_coordinates(&mesh.vtx2xyz, &cage.tri2vtx, &cage.vtx2xyz);
        assert_near(&deform(&weights, &cage.vtx2xyz), &mesh.vtx2xyz, 1.0e-8);
        let time2disp = |time: f64| [1., 2., 3.].map(|a| 0.1 * (time * a).sin());
        let time2cage = |time: f64| {
            let mut vtx2xyz_cage = cage.vtx2xyz.clone();
            for p in &mut vtx2xyz_cage[..num_vtx_cage0] {
                p.add_in_place(&time2disp(time));
            }
            vtx2xyz_cage
        };
        // delfem2 moves the vertices by the displacement times the total weight of `cage0`
        let vtx2ratio: Vec<f64> = weights
            .chunks(cage.vtx2xyz.len())
            .map(|vtx2weight| vtx2weight[..num_vtx_cage0].iter().sum())
            .collect();
        let check = |vtx2xyz_cage: &[[f64; 3]], vtx2xyz: &[[f64; 3]]| {
            let disp = vtx2xyz_cage[0].sub(&cage.vtx2xyz[0]);
            let expected: Vec<_> = std::iter::zip(&mesh.vtx2xyz, &vtx2ratio)
                .map(|(p, &r)| p.add(&disp.scale(r)))
                .collect();
            assert_near(vtx2xyz, &expected, 1.0e-8);
        };
        animate(
            "two_cages",
            mesh.as_ref(),
            cage.as_ref(),
            &weights,
            time2cage,
            check,
        )
    }

    /// The weights sum to one and reproduce the point inside, outside and on the cage
    #[test]
    fn test_reproduction() {
        let (tri2vtx, vtx2xyz) = crate::trimesh3_primitive::torus_zup(1.0, 0.4, 12, 8);
        let boxes = cuboid_surface([-0.6; 3], [0.6; 3]);
        for TriMesh { tri2vtx, vtx2xyz } in [TriMesh { tri2vtx, vtx2xyz }, boxes] {
            let flipped: Vec<_> = tri2vtx.iter().map(|&[a, b, c]| [a, c, b]).collect();
            let mix = |tri: &[usize; 3], bc: [f64; 3]| {
                let [p0, p1, p2] = tri.map(|i| vtx2xyz[i]);
                del_geo_core::tri3::position_from_barycentric_coords(&p0, &p1, &p2, &bc)
            };
            let mut points = vec![[0.9, 0.1, 0.05], [0.1, 0.2, 0.3], [0.55, -0.59, 0.1]];
            points.push([1.7, 0.6, 0.6]); // on the extension of the faces of the box
            points.push([1.3, 0.2, 0.6]);
            for tri in &tri2vtx {
                points.push(mix(tri, [1., 0., 0.]));
                points.push(mix(tri, [0.25, 0.75, 0.]));
                points.push(mix(tri, [0.2, 0.3, 0.5]));
            }
            for p in &points {
                let w = mean_value_coordinates_at_point(&tri2vtx, &vtx2xyz, p);
                assert!((w.iter().sum::<f64>() - 1.).abs() < 1.0e-8);
                assert_near(&deform(&w, &vtx2xyz), &[*p], 1.0e-6);
                let w1 = mean_value_coordinates_at_point(&flipped, &vtx2xyz, p);
                assert!(std::iter::zip(&w, &w1).all(|(a, b)| (a - b).abs() < 1.0e-6));
            }
        }
    }

    /// The weights are continuous across the surface of the cage
    #[test]
    fn test_continuity_on_surface() {
        let TriMesh { tri2vtx, vtx2xyz } = cuboid_surface([-0.6; 3], [0.6; 3]);
        for (y, z) in [(0.1, 0.3), (0.2, 0.2), (0.6, 0.1), (0.6, 0.6)] {
            let weights = |x| mean_value_coordinates_at_point(&tri2vtx, &vtx2xyz, &[x, y, z]);
            let w0 = weights(0.6);
            for dx in [-1.0e-6, -1.0e-9, 1.0e-9, 1.0e-6] {
                let w1 = weights(0.6 + dx);
                let is_near = std::iter::zip(&w0, &w1).all(|(a, b)| (a - b).abs() < 1.0e-4);
                assert!(is_near, "{y} {z} {dx} {w0:?} {w1:?}");
            }
        }
    }
}
