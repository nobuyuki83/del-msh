//! Sampling on 3D triangle meshes.

use crate::trimesh::PointOnTriMesh;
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
        let point = crate::trimesh::sample_uniformly(&tri2cumsumarea, reng.random(), reng.random());
        let pos = point.position(tri2vtx, vtx2xyz);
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
    crate::io::wavefront_obj::save_edge2vtx_vtx2xyz(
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
    candidate: &PointOnTriMesh<f32>,
    rad: f32,
    samples: &[PointOnTriMesh<f32>],
    elem2smpl: &HashMap<usize, Vec<usize>>,
    vtx2xyz: &[[f32; 3]],
    tri2vtx: &[[usize; 3]],
    tri2adjtri: &[usize],
) -> bool {
    use del_geo_core::vec3;
    let pos_i = candidate.position(tri2vtx, vtx2xyz);
    let indexes_tri =
        triangles_in_sphere(pos_i, rad, candidate.i_tri, vtx2xyz, tri2vtx, tri2adjtri);
    for idx_tri in &indexes_tri {
        let Some(indices) = elem2smpl.get(idx_tri) else {
            continue;
        };
        for &j_smpl in indices {
            let pos_j = samples[j_smpl].position(tri2vtx, vtx2xyz);
            let dist = vec3::distance(&pos_i, &pos_j);
            if dist < rad {
                return true;
            }
        }
    }
    false
}

/// Accepted samples and the scratch buffers to search them along the mesh connectivity.
///
/// The search gives the same result as [`is_point_inside_sphere`] without memory allocation.
/// Each triangle is divided into bins by the barycentric coordinates of its 2nd and 3rd vertices,
/// so that the search stays fast for a triangle with many samples.
struct LocalSampleSearch<'a> {
    tri2vtx: &'a [[usize; 3]],
    vtx2xyz: &'a [[f32; 3]],
    tri2adjtri: Vec<[usize; 3]>,
    tri2bins: Vec<TriBins>,
    /// The first sample in the bin (`usize::MAX` if the bin is empty)
    bin2smpl: Vec<usize>,
    /// The next sample in the same bin (`usize::MAX` for the last one)
    smpl2next: Vec<usize>,
    smpl2xyz: Vec<[f32; 3]>,
    /// The last search that reached the triangle
    tri2search: Vec<usize>,
    i_search: usize,
    stack: Vec<usize>,
}

/// Bins of the samples in a triangle
struct TriBins {
    /// Index of the first bin of this triangle
    bin0: usize,
    num: [usize; 2],
    /// Gradients of the barycentric coordinates of the 2nd and 3rd vertices
    grad: [[f32; 3]; 2],
}

impl TriBins {
    fn new(tri: &[[f32; 3]; 3], bin_width: f32, bin0: usize) -> Self {
        use del_geo_core::vec3::Vec3;
        let e1 = tri[1].sub(&tri[0]);
        let e2 = tri[2].sub(&tri[0]);
        let nrm = e1.cross(&e2);
        let sqnrm = nrm.dot(&nrm);
        if sqnrm > 0. {
            let grad = [
                e2.cross(&nrm).scale(1. / sqnrm),
                nrm.cross(&e1).scale(1. / sqnrm),
            ];
            // the inverse of the gradient norm is the height of the triangle
            let num = grad.map(|g| ((1. / (g.norm() * bin_width)) as usize).max(1));
            Self { bin0, num, grad }
        } else {
            let (num, grad) = ([1; 2], [[0.; 3]; 2]);
            Self { bin0, num, grad }
        }
    }

    /// Range of the bins along the axis `k` for the points within `radius` from `pos`
    fn range(
        &self,
        k: usize,
        org: &[f32; 3],
        pos: &[f32; 3],
        radius: f32,
    ) -> std::ops::RangeInclusive<usize> {
        use del_geo_core::vec3::Vec3;
        let num = self.num[k];
        if num == 1 {
            return 0..=0;
        }
        let center = self.grad[k].dot(&pos.sub(org));
        let half = self.grad[k].norm() * radius;
        // the conversion to `usize` saturates
        let to_bin = |r: f32| ((r * num as f32) as usize).min(num - 1);
        to_bin(center - half)..=to_bin(center + half)
    }
}

impl<'a> LocalSampleSearch<'a> {
    fn new(tri2vtx: &'a [[usize; 3]], vtx2xyz: &'a [[f32; 3]], bin_width: f32) -> Self {
        let tri2adjtri = crate::elem2elem::from_uniform_mesh::<_, 3, 3>(
            tri2vtx,
            &del_geo_core::tri::FACE2IDX,
            &del_geo_core::tri::IDX2NODE,
            vtx2xyz.len(),
        );
        let mut num_bin = 0;
        let tri2bins = tri2vtx
            .iter()
            .map(|node2vtx| {
                let bins = TriBins::new(&node2vtx.map(|i_vtx| vtx2xyz[i_vtx]), bin_width, num_bin);
                num_bin += bins.num[0] * bins.num[1];
                bins
            })
            .collect();
        Self {
            tri2vtx,
            vtx2xyz,
            tri2adjtri,
            tri2bins,
            bin2smpl: vec![usize::MAX; num_bin],
            smpl2next: vec![],
            smpl2xyz: vec![],
            tri2search: vec![0; tri2vtx.len()],
            i_search: 0,
            stack: vec![],
        }
    }

    fn push(&mut self, i_tri: usize, pos: [f32; 3]) {
        let bins = &self.tri2bins[i_tri];
        let org = &self.vtx2xyz[self.tri2vtx[i_tri][0]];
        let [i, j] = [0, 1].map(|k| *bins.range(k, org, &pos, 0.).start());
        let i_bin = bins.bin0 + i * bins.num[1] + j;
        self.smpl2next.push(self.bin2smpl[i_bin]);
        self.bin2smpl[i_bin] = self.smpl2xyz.len();
        self.smpl2xyz.push(pos);
    }

    /// Follow the shared edges from `i_tri` through the triangles whose distance to `pos`
    /// is not larger than `radius_tri`, and return `true` if `pred` is `true` for a sample on them.
    /// `pred` must be `false` for the samples whose distance to `pos` is `radius_smpl` or larger,
    /// because not all of them are tested.
    fn any(
        &mut self,
        i_tri: usize,
        pos: &[f32; 3],
        radius_tri: f32,
        radius_smpl: f32,
        pred: impl Fn(&[f32; 3]) -> bool,
    ) -> bool {
        self.i_search += 1;
        self.tri2search[i_tri] = self.i_search;
        self.stack.clear();
        self.stack.push(i_tri);
        while let Some(j_tri) = self.stack.pop() {
            let [p0, p1, p2] = self.tri2vtx[j_tri].map(|i_vtx| &self.vtx2xyz[i_vtx]);
            if j_tri != i_tri {
                let (q, _, _) = del_geo_core::tri3::nearest_to_point3(p0, p1, p2, pos);
                if del_geo_core::vec3::distance(&q, pos) > radius_tri {
                    continue;
                }
            }
            let bins = &self.tri2bins[j_tri];
            // slightly larger radius for the rounding error
            let range1 = bins.range(1, p0, pos, radius_smpl * 1.01);
            for i in bins.range(0, p0, pos, radius_smpl * 1.01) {
                for j in range1.clone() {
                    let mut i_smpl = self.bin2smpl[bins.bin0 + i * bins.num[1] + j];
                    while i_smpl != usize::MAX {
                        if pred(&self.smpl2xyz[i_smpl]) {
                            return true;
                        }
                        i_smpl = self.smpl2next[i_smpl];
                    }
                }
            }
            for &k_tri in &self.tri2adjtri[j_tri] {
                if k_tri != usize::MAX && self.tri2search[k_tri] != self.i_search {
                    self.tri2search[k_tri] = self.i_search;
                    self.stack.push(k_tri);
                }
            }
        }
        false
    }

    /// Whether a sample rejects the point `pos` on the triangle `i_tri`
    fn is_near(&mut self, i_tri: usize, pos: &[f32; 3], radius: f32) -> bool {
        self.any(i_tri, pos, radius, radius, |q| {
            del_geo_core::vec3::distance(q, pos) < radius
        })
    }

    /// Whether a single sample rejects all the points in the fragment.
    ///
    /// This is a sufficient condition. `false` does not mean that there is an uncovered point.
    fn is_covered(&mut self, frag: &Fragment, radius: f32) -> bool {
        use del_geo_core::vec3::distance;
        if frag.edge_length_max >= 2. * radius {
            return false;
        }
        let [p0, p1, p2] = &frag.node2xyz;
        let center: [f32; 3] = std::array::from_fn(|i| (p0[i] + p1[i] + p2[i]) / 3.);
        let rad_frag = frag
            .node2xyz
            .iter()
            .map(|p| distance(p, &center))
            .fold(0., f32::max);
        // A triangle within `radius - rad_frag` from the center is within `radius` from any point
        // in the fragment. Hence, the samples found here are also found from any of these points.
        // The fragment is convex, so it is enough to test the distances at its corners.
        self.any(
            frag.i_tri,
            &center,
            (radius - rad_frag).max(0.),
            radius,
            |q| frag.node2xyz.iter().all(|p| distance(p, q) < radius),
        )
    }
}

/// A part of a mesh triangle made by the recursive midpoint subdivision
struct Fragment {
    i_tri: usize,
    node2xyz: [[f32; 3]; 3],
    /// Halved at each subdivision instead of being measured, so that the subdivision always ends.
    edge_length_max: f32,
}

impl Fragment {
    fn new(i_tri: usize, node2xyz: [[f32; 3]; 3]) -> Self {
        use del_geo_core::vec3::distance;
        let [p0, p1, p2] = &node2xyz;
        let edge_length_max = distance(p0, p1).max(distance(p1, p2)).max(distance(p2, p0));
        Self {
            i_tri,
            node2xyz,
            edge_length_max,
        }
    }

    fn area(&self) -> f32 {
        let [p0, p1, p2] = &self.node2xyz;
        del_geo_core::tri3::area(p0, p1, p2)
    }

    fn sample_uniformly<RNG: rand::Rng>(&self, reng: &mut RNG) -> [f32; 3] {
        use rand::RngExt;
        let (r1, r2) = (reng.random::<f32>(), reng.random::<f32>());
        let (r1, r2) = if r1 + r2 > 1. {
            (1. - r1, 1. - r2)
        } else {
            (r1, r2)
        };
        let [p0, p1, p2] = &self.node2xyz;
        del_geo_core::tri3::position_from_barycentric_coords(p0, p1, p2, &[1. - r1 - r2, r1, r2])
    }

    fn subdivide(&self) -> [Self; 4] {
        let [p0, p1, p2] = self.node2xyz;
        let mid = |p: [f32; 3], q: [f32; 3]| std::array::from_fn(|i| 0.5 * (p[i] + q[i]));
        let (p01, p12, p20) = (mid(p0, p1), mid(p1, p2), mid(p2, p0));
        [
            [p0, p01, p20],
            [p01, p1, p12],
            [p20, p12, p2],
            [p01, p12, p20],
        ]
        .map(|node2xyz| Self {
            i_tri: self.i_tri,
            node2xyz,
            edge_length_max: 0.5 * self.edge_length_max,
        })
    }
}

/// Fragments that may have room for a new sample.
///
/// Fragments are grouped by area such that the areas in a level differ by a factor of two at most.
/// This makes the random selection proportional to the area fast.
struct ActiveFragments {
    log2_area_max: f32,
    level2frags: Vec<Vec<(f32, Fragment)>>,
    level2area: Vec<f64>,
}

impl ActiveFragments {
    fn new(area_max: f32) -> Self {
        Self {
            log2_area_max: area_max.log2(),
            level2frags: vec![],
            level2area: vec![],
        }
    }

    /// The fragment is ignored if it has no area.
    fn push(&mut self, frag: Fragment) {
        let area = frag.area();
        if area > 0. {
            let level = (self.log2_area_max - area.log2()) as usize;
            if level >= self.level2frags.len() {
                self.level2frags.resize_with(level + 1, Vec::new);
                self.level2area.resize(level + 1, 0.);
            }
            self.level2area[level] += area as f64;
            self.level2frags[level].push((area, frag));
        }
    }

    /// Remove a fragment randomly with the probability proportional to its area.
    fn pop<RNG: rand::Rng>(&mut self, reng: &mut RNG) -> Option<Fragment> {
        use rand::RngExt;
        let mut val = reng.random::<f64>() * self.level2area.iter().sum::<f64>();
        let mut level = None;
        for (i_level, frags) in self.level2frags.iter().enumerate() {
            if frags.is_empty() {
                continue;
            }
            level = Some(i_level);
            val -= self.level2area[i_level];
            if val < 0. {
                break;
            }
        }
        let level = level?;
        let frags = &mut self.level2frags[level];
        let area_max = (self.log2_area_max - level as f32).exp2();
        loop {
            // accepted with the probability of about 1/2 or higher
            let i_frag = reng.random_range(0..frags.len());
            if reng.random::<f32>() * area_max > frags[i_frag].0 {
                continue;
            }
            let (area, frag) = frags.swap_remove(i_frag);
            self.level2area[level] = if frags.is_empty() {
                0. // remove the rounding error
            } else {
                (self.level2area[level] - area as f64).max(0.)
            };
            return Some(frag);
        }
    }
}

/// Fast and dense Poisson disk sampling with a local Euclidean distance test.
///
/// The distance test is the same as
/// [`sample_poisson_disk_dart_throwing_local_euclidean_distance`], but there is no need to
/// specify the number of candidates. Like the active list of Bridson's method, this function keeps
/// a list of the triangles that may have room for a new sample:
/// 1. Choose a triangle in the list with the probability proportional to its area,
///    and throw one dart in it.
/// 2. Remove the triangle if a single sample covers it entirely. Otherwise, replace it with
///    the uncovered ones of its four subdivided triangles.
/// 3. Finish when the list is empty.
///
/// Hence, no more sample can be added to the result, except in the tiny gaps ignored to finish
/// the subdivision (triangles whose longest edge is shorter than `radius / 1000`).
///
/// The active list with the triangle subdivision follows:
/// David Cline, Stefan Jeschke, Kenric White, Anshuman Razdan, and Peter Wonka. 2009.
/// "Dart Throwing on Surfaces". Computer Graphics Forum 28(4), 1217-1226.
/// <https://doi.org/10.1111/j.1467-8659.2009.01499.x>
///
/// Returns accepted XYZ positions in insertion order, or an empty vector for zero area.
/// The number of samples is roughly `0.7 * area / radius^2` when `radius` is small enough.
/// Panics if `radius` is not positive.
pub fn sample_poisson_disk_triangle_subdivision_local_euclidean_distance<RNG>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f32; 3]],
    radius: f32,
    reng: &mut RNG,
) -> Vec<[f32; 3]>
where
    RNG: rand::Rng,
{
    assert!(radius > 0.);
    let to_frag = |(i_tri, node2vtx): (usize, &[usize; 3])| {
        Fragment::new(i_tri, node2vtx.map(|i_vtx| vtx2xyz[i_vtx]))
    };
    let area_max = tri2vtx
        .iter()
        .enumerate()
        .map(|x| to_frag(x).area())
        .fold(0., f32::max);
    if area_max <= 0. {
        return vec![];
    }
    let mut active = ActiveFragments::new(area_max);
    tri2vtx
        .iter()
        .enumerate()
        .for_each(|x| active.push(to_frag(x)));
    let mut search = LocalSampleSearch::new(tri2vtx, vtx2xyz, radius);
    while let Some(frag) = active.pop(reng) {
        // samples may have been added since the fragment was put in the list
        if search.is_covered(&frag, radius) {
            continue;
        }
        let pos = frag.sample_uniformly(reng);
        if !search.is_near(frag.i_tri, &pos, radius) {
            search.push(frag.i_tri, pos);
            if search.is_covered(&frag, radius) {
                continue;
            }
        }
        if frag.edge_length_max < radius * 1.0e-3 {
            continue;
        }
        for child in frag.subdivide() {
            if !search.is_covered(&child, radius) {
                active.push(child);
            }
        }
    }
    search.smpl2xyz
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
    // The number of bins should not be much larger than the number of candidates.
    let bin_width = radius.max((tri2cumsumarea[tri2vtx.len()] / num_iteration as f32).sqrt());
    let mut search = LocalSampleSearch::new(tri2vtx, vtx2xyz, bin_width);
    for _ in 0..num_iteration {
        let candidate =
            crate::trimesh::sample_uniformly(&tri2cumsumarea, reng.random(), reng.random());
        let pos = candidate.position(tri2vtx, vtx2xyz);
        if !search.is_near(candidate.i_tri, &pos, radius) {
            search.push(candidate.i_tri, pos);
        }
    }
    search.smpl2xyz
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
        &mut rng.clone(),
    );
    let subdivision = sample_poisson_disk_triangle_subdivision_local_euclidean_distance(
        &tri2vtx, &vtx2xyz, radius, &mut rng,
    );

    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join("trimesh3_sampling__sample_poisson_disk_dart_throwing_local_euclidean_distance__trimesh.obj"),
        &tri2vtx,
        &vtx2xyz,
    )
    .unwrap();
    for (name, points) in [
        ("local_euclidean_distance", local),
        ("euclidean_distance", global),
        ("triangle_subdivision", subdivision),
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
        assert_eq!(close_pairs > 0, name != "euclidean_distance");
        for v in &vtx2xyz {
            assert!(points
                .iter()
                .any(|p| del_geo_core::vec3::distance(v, p) < 1.5 * radius));
        }
        crate::io::wavefront_obj::save_edge2vtx_vtx2xyz(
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

#[test]
fn test_sample_poisson_disk_triangle_subdivision_local_euclidean_distance() {
    use del_geo_core::vec3::distance;
    use rand::{RngExt, SeedableRng};
    let sphere = crate::trimesh3_primitive::sphere_yup::<usize, f32>(1., 64, 64);
    let square = (
        vec![[0, 1, 2], [0, 2, 3]],
        vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
    );
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    // triangles much smaller and much larger than the radius
    for (name, tri2vtx, vtx2xyz, radius) in [
        ("sphere", sphere.tri2vtx, sphere.vtx2xyz, 0.3),
        ("square", square.0, square.1, 0.03),
    ] {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        let points = sample_poisson_disk_triangle_subdivision_local_euclidean_distance(
            &tri2vtx, &vtx2xyz, radius, &mut rng,
        );
        for (i, p) in points.iter().enumerate() {
            assert!(crate::trimesh3::distance_to_point3(&tri2vtx, &vtx2xyz, p) < 1.0e-5);
            for q in &points[..i] {
                assert!(distance(p, q) >= radius);
            }
        }
        // no more sample can be added
        let tri2cumsumarea = crate::trimesh::tri2cumsumarea(&tri2vtx, vtx2xyz.as_flattened(), 3);
        for _ in 0..20000 {
            let p = crate::trimesh::sample_uniformly(&tri2cumsumarea, rng.random(), rng.random())
                .position(&tri2vtx, &vtx2xyz);
            assert!(points.iter().any(|q| distance(&p, q) < radius * 1.001));
        }
        crate::io::wavefront_obj::save_edge2vtx_vtx2xyz(
            path_dir_out.join(format!("trimesh3_sampling__sample_poisson_disk_triangle_subdivision_local_euclidean_distance__{name}.obj")),
            &[] as &[[usize; 2]],
            &points,
        )
        .unwrap();
    }
}

#[test]
fn test_triangle_subdivision_special_meshes() {
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let mut sample = |tri2vtx: &[[usize; 3]], vtx2xyz: &[[f32; 3]], radius: f32| {
        sample_poisson_disk_triangle_subdivision_local_euclidean_distance(
            tri2vtx, vtx2xyz, radius, &mut rng,
        )
    };
    let mut vtx2xyz = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0., 0., 0.01],
        [1., 0., 0.01],
        [1., 1., 0.01],
        [0., 1., 0.01],
    ];
    // each of the disconnected sheets accepts exactly one point
    let points = sample(&[[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], &vtx2xyz, 2.);
    assert_eq!(points.len(), 2);
    assert_ne!(points[0][2], points[1][2]);
    // no triangle, and only a triangle without area
    assert!(sample(&[], &[], 0.1).is_empty());
    assert!(sample(&[[0, 1, 1]], &vtx2xyz, 0.1).is_empty());
    // a triangle without area among the others
    assert!(!sample(&[[0, 1, 1], [0, 1, 2]], &vtx2xyz, 0.1).is_empty());
    // Far from the origin, the subdivision ends even if it reaches the resolution of `f32`.
    vtx2xyz.iter_mut().for_each(|p| p[0] += 1000.);
    assert!(!sample(&[[0, 1, 2], [0, 2, 3]], &vtx2xyz, 0.05).is_empty());
}

#[test]
fn test_local_sample_search() {
    use rand::{RngExt, SeedableRng};
    // compare against the search without the bins on a folded strip with thin gaps
    let vtx2xyz: Vec<[f32; 3]> = (0..12)
        .map(|i| {
            [
                (i / 2 % 2) as f32,
                (i % 2) as f32 * 0.7,
                (i / 2) as f32 * 0.04,
            ]
        })
        .collect();
    let tri2vtx: Vec<[usize; 3]> = (0..10).map(|i| [i, i + 1, i + 2]).collect();
    let tri2cumsumarea = crate::trimesh::tri2cumsumarea(&tri2vtx, vtx2xyz.as_flattened(), 3);
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let radius = 0.05;
    let mut search = LocalSampleSearch::new(&tri2vtx, &vtx2xyz, radius);
    assert!(search.bin2smpl.len() > 10 * tri2vtx.len());
    let tri2adjtri = search.tri2adjtri.clone();
    let mut samples = vec![];
    let mut elem2smpl = HashMap::<usize, Vec<usize>>::new();
    let mut num_near = 0;
    for _ in 0..5000 {
        let point = crate::trimesh::sample_uniformly(&tri2cumsumarea, rng.random(), rng.random());
        let pos = point.position(&tri2vtx, &vtx2xyz);
        let is_near = is_point_inside_sphere(
            &point,
            radius,
            &samples,
            &elem2smpl,
            &vtx2xyz,
            &tri2vtx,
            tri2adjtri.as_flattened(),
        );
        assert_eq!(search.is_near(point.i_tri, &pos, radius), is_near);
        num_near += is_near as usize;
        if !is_near {
            elem2smpl
                .entry(point.i_tri)
                .or_default()
                .push(samples.len());
            samples.push(point);
            search.push(point.i_tri, pos);
        }
    }
    assert!(num_near > 500 && samples.len() > 500);
}
