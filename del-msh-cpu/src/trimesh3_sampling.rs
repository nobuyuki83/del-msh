//! Sampling on 3D triangle meshes.

use std::collections::HashMap;

/// Poisson disk sampling on the surface of a 3D triangle mesh using simple dart throwing.
///
/// Candidate points are sampled uniformly on the surface, and a candidate is rejected if the
/// **Euclidean** (not geodesic) distance to an already accepted point is not larger than `radius`.
/// Hence, points on the opposite sides of a thin part also reject each other.
/// * `radius` - minimum distance between the sampled points (must be positive)
/// * `num_iteration` - number of candidates. The more candidates, the fewer gaps are left,
///   but the sampling is not guaranteed to be maximal.
/// # Return
/// xyz coordinates of the sampled points (empty if the mesh has no area)
pub fn sample_poisson_disk_dart_throwing_euclidean_distance<RNG>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f32; 3]],
    radius: f32,
    num_iteration: usize,
    reng: &mut RNG,
) -> Vec<[f32; 3]>
where
    RNG: rand::Rng,
{
    use rand::RngExt;
    assert!(radius > 0.);
    let tri2cumsumarea = crate::trimesh::tri2cumsumarea(tri2vtx, vtx2xyz.as_flattened(), 3);
    if tri2cumsumarea[tri2vtx.len()] <= 0. {
        return vec![];
    }
    let mut smpl2xyz: Vec<[f32; 3]> = vec![];
    // The cell width is `radius`, so conflicting points are always in the 3x3x3 neighbor cells.
    let mut cell2smpls = HashMap::<[i64; 3], Vec<usize>>::new();
    for _iter in 0..num_iteration {
        let (i_tri, r0, r1) =
            crate::trimesh::sample_uniformly(&tri2cumsumarea, reng.random(), reng.random());
        let pos = crate::trimesh3::to_tri3(tri2vtx, vtx2xyz, i_tri)
            .position_from_barycentric_coordinates(r0, r1);
        let cell = pos.map(|x| (x / radius).floor() as i64);
        let is_near = itertools::iproduct!(-1..=1, -1..=1, -1..=1)
            .filter_map(|(dx, dy, dz)| cell2smpls.get(&[cell[0] + dx, cell[1] + dy, cell[2] + dz]))
            .flatten()
            .any(|&i_smpl| del_geo_core::vec3::distance(&smpl2xyz[i_smpl], &pos) <= radius);
        if is_near {
            continue;
        }
        cell2smpls.entry(cell).or_default().push(smpl2xyz.len());
        smpl2xyz.push(pos);
    }
    smpl2xyz
}

#[test]
fn test_sample_poisson_disk_dart_throwing_euclidean_distance() {
    use rand::SeedableRng;
    let mesh = crate::trimesh3_primitive::sphere_yup::<usize, f32>(1.0, 32, 32);
    let radius = 0.1;
    let mut reng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let smpl2xyz = sample_poisson_disk_dart_throwing_euclidean_distance(
        &mesh.tri2vtx,
        &mesh.vtx2xyz,
        radius,
        50000,
        &mut reng,
    );
    // no pair of points is closer than the radius
    for (i, p) in smpl2xyz.iter().enumerate() {
        for q in &smpl2xyz[..i] {
            assert!(del_geo_core::vec3::distance(p, q) > radius);
        }
    }
    // points are on the surface
    for p in &smpl2xyz {
        assert!(crate::trimesh3::distance_to_point3(&mesh.tri2vtx, &mesh.vtx2xyz, p) < 1.0e-5);
    }
    // the surface is covered without a large gap
    for p in &mesh.vtx2xyz {
        let dist_min = smpl2xyz
            .iter()
            .map(|q| del_geo_core::vec3::distance(p, q))
            .fold(f32::MAX, f32::min);
        assert!(dist_min < 1.5 * radius, "{dist_min}");
    }
    // mesh without area
    assert!(
        sample_poisson_disk_dart_throwing_euclidean_distance(&[], &[], radius, 10, &mut reng)
            .is_empty()
    );
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    crate::io_wavefront_obj::save_edge2vtx_vtx2xyz(
        path_dir_out
            .join("trimesh3_sampling__sample_poisson_disk_dart_throwing_euclidean_distance.obj"),
        &[] as &[[usize; 2]],
        &smpl2xyz,
    )
    .unwrap();
}

#[allow(clippy::identity_op)]
fn triangles_in_sphere(
    pos: [f32; 3],
    rad: f32,
    itri0: usize,
    vtx2xyz: &[[f32; 3]],
    tri2vtx: &[[usize; 3]],
    tri2adjtri: &[usize],
) -> Vec<usize> {
    use del_geo_core::vec3;
    let mut res = Vec::<usize>::new();
    let mut searched = std::collections::BTreeSet::<usize>::new();
    let mut next0 = Vec::<usize>::new();
    next0.push(itri0);
    while let Some(iel0) = next0.pop() {
        if searched.contains(&iel0) {
            continue;
        } // already studied
        searched.insert(iel0);
        let dist_min = {
            let i0 = tri2vtx[iel0][0];
            let i1 = tri2vtx[iel0][1];
            let i2 = tri2vtx[iel0][2];
            let (pn, _r0, _r1) = del_geo_core::tri3::nearest_to_point3(
                &vtx2xyz[i0],
                &vtx2xyz[i1],
                &vtx2xyz[i2],
                &pos,
            );
            vec3::distance(&pn, &pos)
        };
        if dist_min > rad {
            continue;
        }
        res.push(iel0);
        for ie in 0..3 {
            let iel1 = tri2adjtri[iel0 * 3 + ie];
            if iel1 == usize::MAX {
                continue;
            }
            next0.push(iel1);
        }
    }
    res
}

pub fn is_point_inside_sphere(
    smpli: &(usize, f32, f32),
    rad: f32,
    samples: &[(usize, f32, f32)],
    elem2smpl: &HashMap<usize, Vec<usize>>,
    vtx2xyz: &[[f32; 3]],
    tri2vtx: &[[usize; 3]],
    tri2adjtri: &[usize],
) -> bool {
    use del_geo_core::vec3;
    let pos_i = crate::trimesh::position_from_barycentric_coordinate(
        tri2vtx, vtx2xyz, smpli.0, smpli.1, smpli.2,
    );
    let indexes_tri = triangles_in_sphere(pos_i, rad, smpli.0, vtx2xyz, tri2vtx, tri2adjtri);
    for idx_tri in indexes_tri.iter() {
        if !elem2smpl.contains_key(idx_tri) {
            continue;
        }
        for &j_smpl in elem2smpl[idx_tri].iter() {
            let smpl_j = samples[j_smpl];
            let pos_j = crate::trimesh::position_from_barycentric_coordinate(
                tri2vtx, vtx2xyz, smpl_j.0, smpl_j.1, smpl_j.2,
            );
            let dist = vec3::distance(&pos_i, &pos_j);
            if dist < rad {
                return true;
            }
        }
    }
    false
}

/// Poisson disk sampling by dart throwing with a local Euclidean distance test.
///
/// Draws `num_iteration` candidates uniformly by surface area. For each candidate,
/// the search starts at its triangle and follows shared edges through triangles
/// intersecting the sphere of radius `radius`. An accepted sample on those triangles
/// rejects the candidate if their Euclidean distance is strictly less than `radius`.
/// Disconnected sheets can therefore have samples closer than `radius`.
/// This search does not compute geodesic distances.
///
/// Returns accepted XYZ positions in insertion order, or an empty vector for zero area.
/// Panics if `radius` is not positive.
pub fn sample_poisson_disk_dart_throwing_local_euclidean_distance<RNG>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f32; 3]],
    radius: f32,
    num_iteration: usize,
    reng: &mut RNG,
) -> Vec<[f32; 3]>
where
    RNG: rand::Rng,
{
    use rand::RngExt;

    assert!(radius > 0.);
    let tri2cumsumarea = crate::trimesh::tri2cumsumarea(tri2vtx, vtx2xyz.as_flattened(), 3);
    if tri2cumsumarea[tri2vtx.len()] <= 0. || num_iteration == 0 {
        return vec![];
    }
    let tri2adjtri = crate::elem2elem::from_uniform_mesh::<_, 3, 3>(
        tri2vtx,
        &del_geo_core::tri::FACE2IDX,
        &del_geo_core::tri::IDX2NODE,
        vtx2xyz.len(),
    );
    let mut samples = Vec::new();
    let mut elem2smpl = HashMap::new();
    for _ in 0..num_iteration {
        let candidate =
            crate::trimesh::sample_uniformly(&tri2cumsumarea, reng.random(), reng.random());
        if is_point_inside_sphere(
            &candidate,
            radius,
            &samples,
            &elem2smpl,
            vtx2xyz,
            tri2vtx,
            tri2adjtri.as_flattened(),
        ) {
            continue;
        }
        elem2smpl
            .entry(candidate.0)
            .or_default()
            .push(samples.len());
        samples.push(candidate);
    }
    samples
        .into_iter()
        .map(|(i_tri, r0, r1)| {
            crate::trimesh::position_from_barycentric_coordinate(tri2vtx, vtx2xyz, i_tri, r0, r1)
        })
        .collect()
}

#[test]
fn test_sample_poisson_disk_dart_throwing_local_euclidean_distance() {
    use rand::SeedableRng;
    // A connected tuning fork in the XY plane. The tines start at y = 0
    // and are separated by a gap of 0.03, smaller than the sampling radius.
    let vtx2xyz = [
        [-0.07, -0.75, 0.],
        [0.07, -0.75, 0.],
        [-0.07, -0.25, 0.],
        [0.07, -0.25, 0.],
        [-0.16, -0.15, 0.],
        [0.16, -0.15, 0.],
        [-0.16, 0., 0.],
        [-0.015, 0., 0.],
        [0.015, 0., 0.],
        [0.16, 0., 0.],
        [-0.16, 2., 0.],
        [-0.015, 2., 0.],
        [0.015, 2., 0.],
        [0.16, 2., 0.],
    ];
    let tri2vtx = [
        [0, 1, 3],
        [0, 3, 2], // handle
        [2, 3, 5],
        [2, 5, 4],
        [4, 5, 7],
        [4, 7, 6],
        [5, 8, 7],
        [5, 9, 8], // bridge
        [6, 7, 11],
        [6, 11, 10], // left tine
        [8, 9, 13],
        [8, 13, 12], // right tine
    ];
    let radius = 0.1;
    let num_iteration = 10000;
    // Give both samplers the same sequence of candidates.
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let local = sample_poisson_disk_dart_throwing_local_euclidean_distance(
        &tri2vtx,
        &vtx2xyz,
        radius,
        num_iteration,
        &mut rng.clone(),
    );
    let global = sample_poisson_disk_dart_throwing_euclidean_distance(
        &tri2vtx,
        &vtx2xyz,
        radius,
        num_iteration,
        &mut rng,
    );

    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    crate::io_wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join("trimesh3_sampling__sample_poisson_disk_dart_throwing_local_euclidean_distance__trimesh.obj"),
        &tri2vtx,
        &vtx2xyz,
    )
    .unwrap();
    for (name, points) in [
        ("local_euclidean_distance", local),
        ("euclidean_distance", global),
    ] {
        let mut close_pairs = 0;
        for (i, p) in points.iter().enumerate() {
            assert!(crate::trimesh3::distance_to_point3(&tri2vtx, &vtx2xyz, p) < 1.0e-5);
            for q in &points[..i] {
                if del_geo_core::vec3::distance(p, q) < radius {
                    // Only points on opposite tines may be closer than the radius.
                    assert!(p[1] > 0. && q[1] > 0. && p[0] * q[0] < 0.);
                    close_pairs += 1;
                }
            }
        }
        assert_eq!(close_pairs > 0, name == "local_euclidean_distance");
        for v in &vtx2xyz {
            assert!(points
                .iter()
                .any(|p| del_geo_core::vec3::distance(v, p) < 1.5 * radius));
        }
        crate::io_wavefront_obj::save_edge2vtx_vtx2xyz(
            path_dir_out.join(format!("trimesh3_sampling__sample_poisson_disk_dart_throwing_local_euclidean_distance__{name}.obj")),
            &[] as &[[usize; 2]],
            &points,
        )
        .unwrap();
    }
}

#[test]
fn test_local_poisson_disk_on_square() {
    use rand::SeedableRng;
    let tri2vtx = [[0, 1, 2], [0, 2, 3]];
    let vtx2xyz = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let radius = 0.15;
    let points = sample_poisson_disk_dart_throwing_local_euclidean_distance(
        &tri2vtx, &vtx2xyz, radius, 1000, &mut rng,
    );
    assert!(points.iter().any(|p| p[0] > p[1]));
    assert!(points.iter().any(|p| p[0] < p[1]));
    for (i, p) in points.iter().enumerate() {
        assert!((0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]));
        assert_eq!(p[2], 0.);
        for q in &points[..i] {
            assert!(del_geo_core::vec3::distance(p, q) >= radius);
        }
    }
    assert!(sample_poisson_disk_dart_throwing_local_euclidean_distance(
        &[],
        &[],
        radius,
        10,
        &mut rng,
    )
    .is_empty());
}

#[test]
fn test_local_poisson_disk_disconnected_sheets() {
    use rand::SeedableRng;
    // The radius covers both squares. Each connected square accepts exactly one point.
    let tri2vtx = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
    let vtx2xyz = [
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0., 0., 0.01],
        [1., 0., 0.01],
        [1., 1., 0.01],
        [0., 1., 0.01],
    ];
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let points = sample_poisson_disk_dart_throwing_local_euclidean_distance(
        &tri2vtx, &vtx2xyz, 2., 100, &mut rng,
    );
    assert_eq!(points.len(), 2);
    assert!(points.iter().any(|p| p[2] == 0.));
    assert!(points.iter().any(|p| p[2] > 0.));
}
