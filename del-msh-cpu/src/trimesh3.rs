//! methods for 3D triangle mesh

use std::collections::HashMap;
// use del_geo_core::vec3;
use num_traits::AsPrimitive;

pub struct TriMesh3Owned<Index, Real> {
    pub tri2vtx: Vec<[Index; 3]>,
    pub vtx2xyz: Vec<[Real; 3]>,
}

impl<Index, Real> TriMesh3Owned<Index, Real> {
    pub fn as_ref(&self) -> TriMesh3Ref<'_, Index, Real> {
        TriMesh3Ref {
            tri2vtx: &self.tri2vtx,
            vtx2xyz: &self.vtx2xyz,
        }
    }
}

pub struct TriMesh3Ref<'a, Index, Real> {
    pub tri2vtx: &'a [[Index; 3]],
    pub vtx2xyz: &'a [[Real; 3]],
}

impl<'a, Index, Real> TriMesh3Ref<'a, Index, Real>
where
    Index: AsPrimitive<usize>,
{
    pub fn node2xyz(&self, node2vtx: &[Index; 3]) -> [&[Real; 3]; 3] {
        let [i0, i1, i2]: [usize; 3] = [node2vtx[0].as_(), node2vtx[1].as_(), node2vtx[2].as_()];
        let p0 = &self.vtx2xyz[i0];
        let p1 = &self.vtx2xyz[i1];
        let p2 = &self.vtx2xyz[i2];
        [p0, p1, p2]
    }
}

pub fn vtx2normal<Index, Real>(trimesh3: TriMesh3Ref<Index, Real>) -> Vec<[Real; 3]>
where
    Real: num_traits::Float,
    Index: num_traits::PrimInt + AsPrimitive<usize>,
{
    let mut vtx2nrm = vec![[Real::zero(); 3]; trimesh3.vtx2xyz.len()];
    for node2vtx in trimesh3.tri2vtx.iter() {
        let [p0, p1, p2] = trimesh3.node2xyz(node2vtx);
        let (un, _area) = del_geo_core::tri3::unit_normal_area(p0, p1, p2);
        for i_vtx in node2vtx {
            let i_vtx: usize = (*i_vtx).as_();
            vtx2nrm[i_vtx][0] = vtx2nrm[i_vtx][0] + un[0];
            vtx2nrm[i_vtx][1] = vtx2nrm[i_vtx][1] + un[1];
            vtx2nrm[i_vtx][2] = vtx2nrm[i_vtx][2] + un[2];
        }
    }
    for v in &mut vtx2nrm {
        del_geo_core::vec3::normalize_in_place(v);
    }
    vtx2nrm
}

pub fn vtx2normal_with_mapping<Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[Real; 3]],
    vtx2ovtx: &std::collections::HashMap<usize, usize>,
    ovtx2nrm: &mut [[Real; 3]],
) where
    Real: num_traits::Float,
{
    let num_ovtx = vtx2ovtx.len();
    assert_eq!(ovtx2nrm.len(), num_ovtx);
    ovtx2nrm.fill([Real::zero(); 3]);
    for node2vtx in tri2vtx.iter() {
        let (i0, i1, i2) = (node2vtx[0], node2vtx[1], node2vtx[2]);
        let p0 = &vtx2xyz[i0];
        let p1 = &vtx2xyz[i1];
        let p2 = &vtx2xyz[i2];
        let (un, _area) = del_geo_core::tri3::unit_normal_area(p0, p1, p2);
        for i_vtx in node2vtx {
            let &i_ovtx = vtx2ovtx.get(i_vtx).unwrap();
            assert!(i_ovtx < num_ovtx);
            ovtx2nrm[i_ovtx][0] = ovtx2nrm[i_ovtx][0] + un[0];
            ovtx2nrm[i_ovtx][1] = ovtx2nrm[i_ovtx][1] + un[1];
            ovtx2nrm[i_ovtx][2] = ovtx2nrm[i_ovtx][2] + un[2];
        }
    }
    for v in ovtx2nrm.iter_mut() {
        del_geo_core::vec3::normalize_in_place(v);
    }
}

pub fn vtx2area<Index, Real>(trimesh3: TriMesh3Ref<Index, Real>) -> Vec<Real>
where
    Index: num_traits::PrimInt + AsPrimitive<usize>,
    Real: num_traits::Float + std::ops::AddAssign + std::ops::MulAssign,
{
    let num_vtx = trimesh3.vtx2xyz.len();
    let mut areas = vec![Real::zero(); num_vtx];
    let one_third = Real::one() / (Real::one() + Real::one() + Real::one());
    for node2vtx in trimesh3.tri2vtx.iter() {
        let [p0, p1, p2] = trimesh3.node2xyz(node2vtx);
        let a0 = del_geo_core::tri3::area(p0, p1, p2) * one_third;
        areas[node2vtx[0].as_()] += a0;
        areas[node2vtx[1].as_()] += a0;
        areas[node2vtx[2].as_()] += a0;
    }
    areas
}

#[test]
fn test_vtx2area() {
    let trimesh3 = crate::trimesh3_primitive::sphere_yup::<usize, f64>(1_f64, 128, 256);
    let vtx2area = vtx2area(trimesh3.as_ref());
    let total_area: f64 = vtx2area.iter().sum();
    assert!((total_area - std::f64::consts::PI * 4.0).abs() < 1.0e-2);
}

pub fn vtx2curvature_gaussian<T>(tri2vtx: &[[usize; 3]], vtx2xyz: &[[T; 3]]) -> Vec<T>
where
    T: num_traits::Float + std::fmt::Debug + num_traits::FloatConst,
{
    let two_pi = T::PI() * (T::one() + T::one());
    let num_vtx = vtx2xyz.len();
    let (vtx2idx, idx2tri) = crate::vtx2elem::from_uniform_mesh(tri2vtx, num_vtx);
    let mut vtx2curv = vec![T::zero(); num_vtx];
    let mut total_area = T::zero();
    for i_vtx in 0..num_vtx {
        let mut sum_angle = T::zero();
        let mut sum_area = T::zero();
        for i_tri in &idx2tri[vtx2idx[i_vtx]..vtx2idx[i_vtx + 1]] {
            let i_node = crate::tri2vtx::find_node_tri(&tri2vtx[*i_tri], i_vtx);
            assert_eq!(tri2vtx[*i_tri][i_node], i_vtx);
            let i0_vtx = tri2vtx[*i_tri][(i_node + 2) % 3];
            let i1_vtx = tri2vtx[*i_tri][i_node];
            let i2_vtx = tri2vtx[*i_tri][(i_node + 1) % 3];
            let p0 = &vtx2xyz[i0_vtx];
            let p1 = &vtx2xyz[i1_vtx];
            let p2 = &vtx2xyz[i2_vtx];
            let angle = del_geo_core::tri3::angle(p0, p1, p2);
            sum_angle = sum_angle + angle;
            let area = del_geo_core::tri3::area_for_2nd_node_mixed(p0, p1, p2);
            sum_area = sum_area + area;
        }
        vtx2curv[i_vtx] = (two_pi - sum_angle) / sum_area;
        total_area = total_area + sum_area;
    }
    vtx2curv
}

#[test]
fn test_vtx2curvature_gaussian() {
    let path_dir = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir).unwrap();
    let (tri2vtx, vtx2xyz) = crate::trimesh3_primitive::torus_zup(1_f32, 0.3f32, 32, 32);
    let vtx2curv = vtx2curvature_gaussian(&tri2vtx, &vtx2xyz);
    let vtx2rgb = vtx2curv
        .iter()
        .map(|&c| [1., (c * 0.2).clamp(-1., 1.) * 0.5 + 0.5, 0.])
        .collect::<Vec<[f32; 3]>>();
    crate::io_wavefront_obj::save_tri2vtx_vtx2xyz_vtx2rgb(
        path_dir.join("curvature.obj"),
        &tri2vtx,
        &vtx2xyz,
        &vtx2rgb,
    )
    .unwrap()
}

// above: vtx2*** methods
// ----------------------------------------

pub fn to_corner_points<Index, Real>(
    tri2vtx: &[[Index; 3]],
    vtx2xyz: &[[Real; 3]],
    i_tri: usize,
) -> ([Real; 3], [Real; 3], [Real; 3])
where
    Real: Copy,
    Index: num_traits::PrimInt + AsPrimitive<usize>,
{
    let i0: usize = tri2vtx[i_tri][0].as_();
    let i1: usize = tri2vtx[i_tri][1].as_();
    let i2: usize = tri2vtx[i_tri][2].as_();
    (vtx2xyz[i0], vtx2xyz[i1], vtx2xyz[i2])
}

// above: to*** methods
// -------------------------

pub fn tri2normal<T, INDEX>(tri2vtx: &[[INDEX; 3]], vtx2xyz: &[[T; 3]], tri2normal: &mut [[T; 3]])
where
    T: num_traits::Float,
    INDEX: AsPrimitive<usize>,
{
    assert_eq!(tri2vtx.len(), tri2normal.len());
    for (i_tri, node2vtx) in tri2vtx.iter().enumerate() {
        let (i0, i1, i2) = (node2vtx[0].as_(), node2vtx[1].as_(), node2vtx[2].as_());
        let n = del_geo_core::tri3::normal(&vtx2xyz[i0], &vtx2xyz[i1], &vtx2xyz[i2]);
        tri2normal[i_tri][0] = n[0];
        tri2normal[i_tri][1] = n[1];
        tri2normal[i_tri][2] = n[2];
    }
}

pub fn bwd_tri2normal<INDEX>(
    tri2vtx: &[[INDEX; 3]],
    vtx2xyz: &[[f32; 3]],
    dw_tri2nrm: &[[f32; 3]],
    dw_vtx2xyz: &mut [[f32; 3]],
) where
    INDEX: num_traits::AsPrimitive<usize>,
{
    assert_eq!(vtx2xyz.len(), dw_vtx2xyz.len());
    assert_eq!(tri2vtx.len(), dw_tri2nrm.len());
    dw_vtx2xyz.fill([0.0, 0.0, 0.0]);
    for (i_tri, node2vtx) in tri2vtx.iter().enumerate() {
        let (i0, i1, i2) = (node2vtx[0].as_(), node2vtx[1].as_(), node2vtx[2].as_());
        let p0 = &vtx2xyz[i0];
        let p1 = &vtx2xyz[i1];
        let p2 = &vtx2xyz[i2];
        let dw = del_geo_core::tri3::dw_normal(p0, p1, p2);
        let dw_nrm = dw_tri2nrm[i_tri];
        use del_geo_core::vec3;
        let q0 = vec3::mult_mat3_col_major(&dw_nrm, &dw[0]);
        let q1 = vec3::mult_mat3_col_major(&dw_nrm, &dw[1]);
        let q2 = vec3::mult_mat3_col_major(&dw_nrm, &dw[2]);
        for i in 0..3 {
            dw_vtx2xyz[i0][i] += q0[i];
            dw_vtx2xyz[i1][i] += q1[i];
            dw_vtx2xyz[i2][i] += q2[i];
        }
    }
}

/// Circumcenter of each triangle
pub fn tri2circumcenter<Index>(tri2vtx: &[[Index; 3]], vtx2xyz: &[[f32; 3]]) -> Vec<[f32; 3]>
where
    Index: AsPrimitive<usize>,
{
    tri2vtx
        .iter()
        .map(|t| {
            del_geo_core::tri3::circumcenter(
                &vtx2xyz[t[0].as_()],
                &vtx2xyz[t[1].as_()],
                &vtx2xyz[t[2].as_()],
            )
        })
        .collect()
}

pub fn tri2area(tri2vtx: &[[usize; 3]], vtx2xyz: &[[f32; 3]]) -> Vec<f32> {
    let num_tri = tri2vtx.len();
    let mut tri2area = Vec::<f32>::with_capacity(num_tri);
    for i_tri in 0..num_tri {
        let area = to_tri3(tri2vtx, vtx2xyz, i_tri).area();
        tri2area.push(area);
    }
    tri2area
}

// above: elem2*** methods
// ---------------------------

pub fn mean_edge_length(tri2vtx: &[[usize; 3]], vtx2xyz: &[[f32; 3]]) -> f32 {
    let num_tri = tri2vtx.len();
    let mut sum = 0_f32;
    for node2vtx in tri2vtx.iter() {
        let (i0, i1, i2) = (node2vtx[0], node2vtx[1], node2vtx[2]);
        let p0 = &vtx2xyz[i0];
        let p1 = &vtx2xyz[i1];
        let p2 = &vtx2xyz[i2];
        sum += del_geo_core::vec3::distance(p0, p1);
        sum += del_geo_core::vec3::distance(p1, p2);
        sum += del_geo_core::vec3::distance(p2, p0);
    }
    sum / (num_tri * 3) as f32
}

// --------------

/// find the nearest point on the 3D triangle mesh (`tri2vtx`, `vtx2xyz`) from input point (`q`)
pub fn distance_to_point3(tri2vtx: &[[usize; 3]], vtx2xyz: &[[f32; 3]], q: &[f32; 3]) -> f32 {
    use del_geo_core::vec3::Vec3;
    let mut dist_min = f32::MAX;
    for node2vtx in tri2vtx.iter() {
        let (i0, i1, i2) = (node2vtx[0], node2vtx[1], node2vtx[2]);
        let p0 = &vtx2xyz[i0];
        let p1 = &vtx2xyz[i1];
        let p2 = &vtx2xyz[i2];
        let (p012, _r0, _r1) = del_geo_core::tri3::nearest_to_point3(p0, p1, p2, q);
        let dist = p012.sub(q).norm();
        if dist < dist_min {
            dist_min = dist;
        }
    }
    dist_min
}

pub fn distance_to_points3(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f32; 3]],
    hv2xyz: &[[f32; 3]],
) -> f32 {
    let mut max_dist = 0f32;
    for xyz in hv2xyz {
        let min_dist = crate::trimesh3::distance_to_point3(tri2vtx, vtx2xyz, xyz);
        if max_dist < min_dist {
            max_dist = min_dist;
        }
    }
    max_dist
}

pub fn area<T>(tri2vtx: &[[usize; 3]], vtx2xyz: &[[T; 3]]) -> T
where
    T: num_traits::Float,
{
    let mut sum_area = T::zero();
    for i_tri in 0..tri2vtx.len() {
        sum_area = sum_area + to_tri3(tri2vtx, vtx2xyz, i_tri).area();
    }
    sum_area
}

pub fn cog_and_area(tri2vtx: &[[usize; 3]], vtx2xyz: &[[f32; 3]]) -> Option<([f32; 3], f32)> {
    use del_geo_core::vec3;
    let mut sum_area = 0f32;
    let mut sum_cg = [0f32; 3];
    for i_tri in 0..tri2vtx.len() {
        let tri = to_tri3(tri2vtx, vtx2xyz, i_tri);
        let area = tri.area();
        sum_area += area;
        sum_cg = vec3::add(&sum_cg, &vec3::scale(&tri.cog(), area));
    }
    if sum_area == 0f32 {
        return None;
    }
    let sum_cog = vec3::scale(&sum_cg, 1.0 / sum_area);
    Some((sum_cog, sum_area))
}

// ---------------------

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
        let pos = to_tri3(tri2vtx, vtx2xyz, i_tri).position_from_barycentric_coordinates(r0, r1);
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
        assert!(distance_to_point3(&mesh.tri2vtx, &mesh.vtx2xyz, p) < 1.0e-5);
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
        path_dir_out.join("trimesh3_poisson_disk_dart_throwing_euclidean_distance.obj"),
        &[] as &[[usize; 2]],
        &smpl2xyz,
    )
    .unwrap();
}

pub fn to_tri3<'a, Index, Real>(
    tri2vtx: &'a [[Index; 3]],
    vtx2xyz: &'a [[Real; 3]],
    i_tri: usize,
) -> del_geo_core::tri3::Tri3<'a, Real>
where
    Index: AsPrimitive<usize>,
{
    let i0: usize = tri2vtx[i_tri][0].as_();
    let i1: usize = tri2vtx[i_tri][1].as_();
    let i2: usize = tri2vtx[i_tri][2].as_();
    del_geo_core::tri3::Tri3 {
        p0: &vtx2xyz[i0],
        p1: &vtx2xyz[i1],
        p2: &vtx2xyz[i2],
    }
}

pub fn cotangent_laplacian<Index, Real>(
    tri2vtx: &[[Index; 3]],
    vtx2xyz: &[[Real; 3]],
) -> crate::sparse_solver::sparse_square::MatrixOwned<Real, Index>
where
    Index: num_traits::PrimInt + AsPrimitive<usize>,
    usize: AsPrimitive<Index>,
    Real: num_traits::Float,
{
    let num_vtx = vtx2xyz.len();
    let (vtx2idx, idx2tri) = crate::uniform_mesh::vtx2elem(tri2vtx, num_vtx);
    let (vtx2jdx, jdx2vtx) = crate::vtx2vtx::from_uniform_mesh_with_vtx2elem(
        tri2vtx, num_vtx, &vtx2idx, &idx2tri, false,
    );
    // cotangent of the angle at `a` in triangle (a, b, c)
    let cot = |a: &[Real; 3], b: &[Real; 3], c: &[Real; 3]| -> Real {
        use del_geo_core::vec3::Vec3;
        let e_ab = b.sub(a);
        let e_ac = c.sub(a);
        //
        let l2_max = b
            .sub(c)
            .squared_norm()
            .max(e_ab.squared_norm())
            .max(e_ac.squared_norm());
        if l2_max == Real::zero() {
            return Real::zero();
        }
        let eps = Real::from(1.0e-6).unwrap();
        let denominator = e_ab.cross(&e_ac).norm().max(eps * l2_max);
        e_ab.dot(&e_ac) / denominator
    };
    let half = Real::one() / (Real::one() + Real::one());
    let mut jdx2val = vec![Real::zero(); jdx2vtx.len()];
    let mut row2val = vec![Real::zero(); num_vtx];
    for i0_vtx in 0..num_vtx {
        let map_vtx2jdx: HashMap<usize, usize> = (vtx2jdx[i0_vtx].as_()..vtx2jdx[i0_vtx + 1].as_())
            .map(|jdx| (jdx2vtx[jdx].as_(), jdx))
            .collect();
        for i_tri in &idx2tri[vtx2idx[i0_vtx].as_()..vtx2idx[i0_vtx + 1].as_()] {
            let i_tri: usize = i_tri.as_();
            let i_node = (0..3)
                .find(|&i_node| tri2vtx[i_tri][i_node].as_() == i0_vtx)
                .unwrap();
            let i1_vtx: usize = tri2vtx[i_tri][(i_node + 1) % 3].as_();
            let i2_vtx: usize = tri2vtx[i_tri][(i_node + 2) % 3].as_();
            let p0 = &vtx2xyz[i0_vtx];
            let p1 = &vtx2xyz[i1_vtx];
            let p2 = &vtx2xyz[i2_vtx];
            // edge (i0, i1) is opposite to the angle at i2, and edge (i0, i2) to the angle at i1
            let i1_jdx = *map_vtx2jdx.get(&i1_vtx).unwrap();
            let i2_jdx = *map_vtx2jdx.get(&i2_vtx).unwrap();
            let cot201 = cot(p2, p0, p1) * half;
            let cot120 = cot(p1, p2, p0) * half;
            jdx2val[i1_jdx] = jdx2val[i1_jdx] - cot201;
            jdx2val[i2_jdx] = jdx2val[i2_jdx] - cot120;
            row2val[i0_vtx] = row2val[i0_vtx] + cot201 + cot120;
        }
    }
    crate::sparse_solver::sparse_square::MatrixOwned::<Real, Index> {
        num_blk: num_vtx,
        row2idx: vtx2jdx,
        idx2col: jdx2vtx,
        idx2val: jdx2val,
        row2val,
    }
}
