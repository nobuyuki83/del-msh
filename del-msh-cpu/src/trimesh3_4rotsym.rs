//! Smooth 4-way rotationally symmetric direction field (cross field) on a 3D triangle mesh
//!
//! The field is optimized from coarse to fine levels of a hierarchy of clustered vertices
//! made by [`crate::trimesh3_clustering_binary`].
//!
//! Wenzel Jakob, Marco Tarini, Daniele Panozzo, and Olga Sorkine-Hornung.
//! "Instant field-aligned meshes". SIGGRAPH Asia 2015
//!
//! ported from
//! <https://github.com/nobuyuki83/delfem2/tree/master/examples_oldgl_glfw/146_4RotSymFieldMultilevel>

use crate::trimesh3_clustering_binary;
use del_geo_core::vec3::Vec3;

/// Random unit direction on the tangent plane of each vertex
pub fn random_tangent<Real, Rng>(vtx2nrm: &[[Real; 3]], rng: &mut Rng) -> Vec<[Real; 3]>
where
    Real: num_traits::Float,
    Rng: rand::Rng,
    rand::distr::StandardUniform: rand::distr::Distribution<Real>,
{
    let half = Real::one() / (Real::one() + Real::one());
    vtx2nrm
        .iter()
        .map(|nrm| {
            let r = del_geo_core::vec3::sample_unit_cube::<_, Real>(rng);
            let r = r.sub(&[half; 3]);
            let dir = r.sub(&nrm.scale(r.dot(nrm)));
            let len = dir.norm();
            if len > Real::epsilon() {
                dir.scale(Real::one() / len)
            } else {
                del_geo_core::vec3::basis_xy_from_basis_z(nrm).0
            }
        })
        .collect()
}

/// One Gauss-Seidel iteration that replaces the direction of each vertex
/// with the average of the adjacent directions up to 90-degree rotations
pub fn smooth<Real>(
    vtx2dir: &mut [[Real; 3]],
    vtx2nrm: &[[Real; 3]],
    vtx2idx: &[usize],
    idx2vtx: &[usize],
) where
    Real: num_traits::Float,
{
    assert_eq!(vtx2dir.len(), vtx2nrm.len());
    assert_eq!(vtx2dir.len() + 1, vtx2idx.len());
    for i_vtx in 0..vtx2dir.len() {
        let mut dir = vtx2dir[i_vtx];
        let mut weight = Real::zero();
        for &j_vtx in &idx2vtx[vtx2idx[i_vtx]..vtx2idx[i_vtx + 1]] {
            dir = del_geo_core::vec3_4rotsym::average(
                &dir,
                &vtx2nrm[i_vtx],
                weight,
                &vtx2dir[j_vtx],
                &vtx2nrm[j_vtx],
            );
            weight = weight + Real::one();
        }
        vtx2dir[i_vtx] = dir;
    }
}

/// Compute a smooth cross field with the multilevel approach.
///
/// The field is randomly initialized at the coarsest level, then smoothed at each level
/// while being passed to the finer level.
///
/// * `num_coarsen` - the maximum number of coarsening. Each roughly halves the number of vertices.
///
/// Returns a unit tangent direction `o` for each vertex with the unit normal `n`.
/// The cross consists of `o`, `n x o`, `-o` and `-n x o`.
pub fn vtx2dir_multilevel<Real, Rng>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[Real; 3]],
    num_coarsen: usize,
    rng: &mut Rng,
) -> Vec<[Real; 3]>
where
    Real: num_traits::Float + std::ops::AddAssign + std::ops::MulAssign,
    Rng: rand::Rng,
    rand::distr::StandardUniform: rand::distr::Distribution<Real>,
{
    let levels = trimesh3_clustering_binary::levels_from_trimesh3(tri2vtx, vtx2xyz, num_coarsen);
    let mut vtx2dir = random_tangent(&levels.last().unwrap().vtx2nrm, rng);
    for i_level in (0..levels.len()).rev() {
        let level = &levels[i_level];
        // The direction from the coarser level may be off the tangent plane.
        // It is used only to choose the representative, thus the result is on the tangent plane.
        smooth(&mut vtx2dir, &level.vtx2nrm, &level.vtx2idx, &level.idx2vtx);
        if i_level > 0 {
            vtx2dir = level.finer2vtx.iter().map(|&i| vtx2dir[i]).collect();
        }
    }
    vtx2dir
}

/// Find the singularities of the cross field. They are inside the triangles
/// because the cross is defined on the vertices.
///
/// Returns `(i_tri, index4)` for the singular triangles in the ascending order of `i_tri`.
/// `index4` is four times the index of the singularity. That is, the cross rotates by
/// `index4 * 90` degrees while going around the triangle counter-clockwise. For example,
/// the index is `+1/4` for `index4 = 1`, which is the valence-3 vertex of a quad mesh,
/// and `-1/4` for `index4 = -1`, which is the valence-5 vertex.
///
/// The sum of `index4` on a closed surface is four times the Euler characteristic
/// (Poincare-Hopf theorem) unless the vertex normals are too inconsistent with the surface.
///
/// * `vtx2nrm` - unit normals on the counter-clockwise side of the triangles
/// * `vtx2dir` - unit directions perpendicular to the normals
pub fn singular_triangles<Real>(
    tri2vtx: &[[usize; 3]],
    vtx2nrm: &[[Real; 3]],
    vtx2dir: &[[Real; 3]],
) -> Vec<(usize, i32)>
where
    Real: num_traits::Float + num_traits::FloatConst,
{
    assert_eq!(vtx2nrm.len(), vtx2dir.len());
    // The order of the vertices is fixed for each edge such that
    // the angles in the two triangles sharing the edge exactly cancel out.
    let angle = |i: usize, j: usize| {
        let (k, l) = (i.min(j), i.max(j));
        let angle =
            del_geo_core::vec3_4rotsym::angle(&vtx2dir[k], &vtx2nrm[k], &vtx2dir[l], &vtx2nrm[l]);
        if i < j {
            angle
        } else {
            -angle
        }
    };
    tri2vtx
        .iter()
        .enumerate()
        .filter_map(|(i_tri, &[i0, i1, i2])| {
            // rotation of the tangent plane by going around the triangle
            let holonomy = del_geo_core::tet::solid_angle(&vtx2nrm[i0], &vtx2nrm[i1], &vtx2nrm[i2]);
            let rotation = angle(i0, i1) + angle(i1, i2) + angle(i2, i0) + holonomy;
            let index4 = (rotation / Real::FRAC_PI_2()).round().to_i32()?;
            (index4 != 0).then_some((i_tri, index4))
        })
        .collect()
}

#[test]
fn test_singular_triangles_flat() {
    // triangle around the origin where a field with the known index is singular
    let vtx2xy = [[1f64, 0.1], [-0.6, 0.8], [-0.5, -0.9]];
    let vtx2nrm = [[0., 0., 1.]; 3];
    for index4 in [-1, 0, 1] {
        let vtx2dir: Vec<[f64; 3]> = (0..3)
            .map(|i| {
                // The representative direction is arbitrary
                let t = vtx2xy[i][1].atan2(vtx2xy[i][0]) * index4 as f64 * 0.25
                    + 0.3
                    + std::f64::consts::FRAC_PI_2 * i as f64;
                [t.cos(), t.sin(), 0.]
            })
            .collect();
        let expected = if index4 == 0 {
            vec![]
        } else {
            vec![(0, index4)]
        };
        for tri2vtx in [[[0, 1, 2]], [[1, 2, 0]]] {
            assert_eq!(singular_triangles(&tri2vtx, &vtx2nrm, &vtx2dir), expected);
        }
    }
}

#[test]
fn test_singular_triangles_euler_characteristic() -> anyhow::Result<()> {
    use rand::SeedableRng;
    let sphere = crate::trimesh3_primitive::sphere_yup::<usize, f64>(1.0, 32, 32);
    let torus = crate::trimesh3_primitive::torus_zup::<usize, f64>(1.0, 0.4, 48, 24);
    let bunny = crate::io::wavefront_obj::load_tri_mesh::<_, usize, f64>(
        "../asset/bunny_1k.obj",
        Some(1.0),
    )?;
    for (name, tri2vtx, vtx2xyz, euler) in [
        ("sphere", sphere.tri2vtx, sphere.vtx2xyz, 2),
        ("torus", torus.0, torus.1, 0),
        ("bunny", bunny.0, bunny.1, 2),
    ] {
        let num_edge = crate::edge2vtx::from_triangle_mesh(&tri2vtx, vtx2xyz.len()).len();
        assert_eq!(num_edge * 2, tri2vtx.len() * 3); // closed
        assert_eq!(vtx2xyz.len() + tri2vtx.len(), num_edge + euler);
        let vtx2nrm = trimesh3_clustering_binary::Level::from_trimesh3(&tri2vtx, &vtx2xyz).vtx2nrm;
        for seed in 0..5 {
            let mut rng = rand_chacha::ChaChaRng::seed_from_u64(seed);
            // The sum does not depend on the smoothness of the field
            let vtx2dir_random = random_tangent(&vtx2nrm, &mut rng);
            let vtx2dir = vtx2dir_multilevel(&tri2vtx, &vtx2xyz, 8, &mut rng);
            for vtx2dir in [vtx2dir_random, vtx2dir] {
                let singular = singular_triangles(&tri2vtx, &vtx2nrm, &vtx2dir);
                let sum: i32 = singular.iter().map(|(_, index4)| index4).sum();
                println!("{name} {seed}: {} singular triangles", singular.len());
                assert_eq!(sum, 4 * euler as i32, "{name}");
            }
        }
    }
    Ok(())
}

/// Put spheres on the singular triangles. Red for the positive index and blue for the negative
#[cfg(test)]
fn save_singularity_as_spheres(
    path: impl AsRef<std::path::Path>,
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f64; 3]],
    singular: &[(usize, i32)],
    radius: f64,
) -> anyhow::Result<()> {
    let sphere = crate::trimesh3_primitive::sphere_yup::<usize, f64>(radius, 8, 16);
    let (mut out_tri2vtx, mut out_vtx2xyz, mut out_vtx2rgb) = (vec![], vec![], vec![]);
    for &(i_tri, index4) in singular {
        let center = crate::trimesh3::to_tri3(tri2vtx, vtx2xyz, i_tri).cog();
        let xyz: Vec<_> = sphere.vtx2xyz.iter().map(|p| p.add(&center)).collect();
        crate::uniform_mesh::merge(&mut out_tri2vtx, &mut out_vtx2xyz, &sphere.tri2vtx, &xyz);
        let rgb = if index4 > 0 {
            [1., 0., 0.]
        } else {
            [0., 0., 1.]
        };
        out_vtx2rgb.resize(out_vtx2xyz.len(), rgb);
    }
    crate::io::wavefront_obj::save_tri2vtx_vtx2xyz_vtx2rgb(
        path,
        &out_tri2vtx,
        &out_vtx2xyz,
        &out_vtx2rgb,
    )
}

#[test]
fn test_multilevel() -> anyhow::Result<()> {
    use rand::SeedableRng;
    let path_dir = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir)?;
    let (tri2vtx, vtx2xyz) = crate::io::wavefront_obj::load_tri_mesh::<_, usize, f64>(
        "../asset/bunny_1k.obj",
        Some(1.0),
    )?;
    let level = trimesh3_clustering_binary::Level::from_trimesh3(&tri2vtx, &vtx2xyz);
    let vtx2nrm = &level.vtx2nrm;
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let vtx2dir = vtx2dir_multilevel(&tri2vtx, &vtx2xyz, 8, &mut rng);
    for (dir, nrm) in vtx2dir.iter().zip(vtx2nrm) {
        assert!((dir.norm() - 1.).abs() < 1.0e-10);
        assert!(dir.dot(nrm).abs() < 1.0e-10);
    }
    // Compare with the same number of iterations only at the finest level.
    let mut vtx2dir_single = random_tangent(vtx2nrm, &mut rng);
    for _ in 0..9 {
        smooth(&mut vtx2dir_single, vtx2nrm, &level.vtx2idx, &level.idx2vtx);
    }
    let num_singular = singular_triangles(&tri2vtx, vtx2nrm, &vtx2dir).len();
    let num_singular_single = singular_triangles(&tri2vtx, vtx2nrm, &vtx2dir_single).len();
    println!("#singular triangles: multilevel {num_singular}, single {num_singular_single}");
    assert!(num_singular < num_singular_single);

    crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir.join("trimesh3_4rotsym__multilevel__trimesh.obj"),
        &tri2vtx,
        &vtx2xyz,
    )?;
    save_singularity_as_spheres(
        path_dir.join("trimesh3_4rotsym__multilevel__singularity.obj"),
        &tri2vtx,
        &vtx2xyz,
        &singular_triangles(&tri2vtx, vtx2nrm, &vtx2dir),
        0.015,
    )?;
    // draw a cross on each vertex
    let len = 0.03;
    let mut node2xyz = Vec::with_capacity(vtx2xyz.len() * 4);
    for ((p, n), o) in vtx2xyz.iter().zip(vtx2nrm).zip(&vtx2dir) {
        for d in [*o, n.cross(o)] {
            node2xyz.push(p.sub(&d.scale(len)));
            node2xyz.push(p.add(&d.scale(len)));
        }
    }
    let edge2node: Vec<_> = (0..node2xyz.len() / 2)
        .map(|i| [i * 2, i * 2 + 1])
        .collect();
    crate::io::wavefront_obj::save_edge2vtx_vtx2xyz(
        path_dir.join("trimesh3_4rotsym__multilevel__cross.obj"),
        &edge2node,
        &node2xyz,
    )
}
