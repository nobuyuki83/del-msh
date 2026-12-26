//! methods for 2D poly loop

use num_traits::AsPrimitive;
use rand::RngExt;

pub fn winding_number<Real>(vtx2xy: &[[Real; 2]], p: &[Real; 2]) -> Real
where
    Real: num_traits::Float + num_traits::FloatConst,
{
    let num_vtx = vtx2xy.len();
    let mut wn: Real = Real::zero();
    for i in 0..num_vtx {
        let j = (i + 1) % num_vtx;
        wn = wn + del_geo_core::edge2::winding_number(&vtx2xy[i], &vtx2xy[j], p);
    }
    wn
}

pub fn is_include_a_point<Real>(vtx2xy: &[[Real; 2]], p: &[Real; 2]) -> bool
where
    Real: num_traits::Float + num_traits::FloatConst,
{
    let wn = winding_number(vtx2xy, p);
    let one = Real::one();
    let thres = one / (one + one + one + one + one);
    (wn - one).abs() < thres
}

/// Returns `true` if every vertex of `vtx2xy_inside` is inside the counterclockwise
/// polyloop `vtx2xy_outside`.
///
/// Only the vertices are tested, so an edge of the inner polyloop may still cross
/// a non-convex outer polyloop.
pub fn is_include_polyloop2<Real>(vtx2xy_outside: &[[Real; 2]], vtx2xy_inside: &[[Real; 2]]) -> bool
where
    Real: num_traits::Float + num_traits::FloatConst + std::fmt::Debug,
{
    vtx2xy_inside
        .iter()
        .all(|xy_in| is_include_a_point(vtx2xy_outside, xy_in))
}

#[test]
fn test_is_include_polyloop2() {
    let square = [[0f64, 0.], [1., 0.], [1., 1.], [0., 1.]];
    let inside = [[0.4, 0.4], [0.6, 0.4], [0.5, 0.6]];
    let outside = [[5., 5.], [6., 5.], [5., 6.]];
    let partial = [[0.5, 0.5], [2., 0.5], [0.5, 0.6]];
    assert!(is_include_polyloop2(&square, &inside));
    assert!(!is_include_polyloop2(&square, &outside));
    assert!(!is_include_polyloop2(&square, &partial));
    assert!(!is_include_polyloop2(&inside, &square));
}

pub fn maximum_penetration_of_included_point2s<Real>(
    vtx2xy_outside: &[[Real; 2]],
    vtx2xy_inside: &[[Real; 2]],
) -> Option<([Real; 2], [Real; 2])>
where
    Real: num_traits::Float + num_traits::FloatConst + 'static + std::fmt::Debug,
    usize: AsPrimitive<Real>,
{
    let zero = Real::zero();
    let one = Real::one();
    let thres = one / (one + one + one + one + one);
    let mut dist_min: Option<Real> = None;
    let mut pos_outside_min = [zero; 2];
    let mut pos_inside_min = [zero; 2];
    for xy_in in vtx2xy_inside {
        let wn = winding_number(vtx2xy_outside, xy_in);
        if (wn - one).abs() < thres {
            continue;
        }
        let (_lcoord, po) = nearest_to_point(vtx2xy_outside, xy_in).unwrap();
        let dist = del_geo_core::edge2::length(xy_in, &po);
        let is_update = if let Some(dist_min) = dist_min {
            dist > dist_min
        } else {
            true
        };
        if is_update {
            dist_min = Some(dist);
            pos_outside_min = po;
            pos_inside_min = *xy_in;
        }
    }
    let _dist_min = dist_min?;
    Some((pos_outside_min, pos_inside_min))
}

#[test]
fn test_maximum_penetration_of_included_point2s() {
    use del_geo_core::edge2::length;

    let outside = from_circle(0.8, 32);
    let inside = [[0., 0.], [0.5, 0.], [0.5, 0.1], [0., 0.1]];
    assert_eq!(
        maximum_penetration_of_included_point2s(&outside, &inside),
        None
    );

    // Drag the rectangle to the right. Both right corners protrude, the upper one farther.
    let mut moved = inside.map(|[x, y]| [x + 0.4, y]);
    let (boundary, point) = maximum_penetration_of_included_point2s(&outside, &moved).unwrap();
    assert_eq!(point, moved[2]);
    // The first polygon edge has outward normal at half the angular step.
    let (sin, cos) = (std::f32::consts::PI / 32.).sin_cos();
    let depth = (point[0] - 0.8) * cos + point[1] * sin;
    let expected = [point[0] - depth * cos, point[1] - depth * sin];
    assert!(length(&boundary, &expected) < 1.0e-6);

    // Drag just the lower corner farther out. Its nearest point is now a polygon vertex.
    moved[1] = [1., 0.];
    let (boundary, point) = maximum_penetration_of_included_point2s(&outside, &moved).unwrap();
    assert_eq!(point, moved[1]);
    assert!(length(&boundary, &[0.8, 0.]) < 1.0e-6);
    assert!((length(&boundary, &point) - 0.2).abs() < 1.0e-6);
}

/// area
pub fn area<T>(vtx2xy: &[[T; 2]]) -> T
where
    T: num_traits::Float,
{
    let num_vtx = vtx2xy.len();
    let zero = [T::zero(), T::zero()];
    let mut area = T::zero();
    for i_edge in 0..num_vtx {
        let i0 = i_edge;
        let i1 = (i_edge + 1) % num_vtx;
        area = area + del_geo_core::tri2::area(&zero, &vtx2xy[i0], &vtx2xy[i1]);
    }
    area
}

/// center of the gravity of a area bounded by this polyloop
pub fn cog_as_face<T>(vtx2xy: &[[T; 2]]) -> [T; 2]
where
    T: num_traits::Float + std::ops::AddAssign + std::ops::DivAssign,
{
    let frac_three = T::one() / (T::one() + T::one() + T::one());
    let num_vtx = vtx2xy.len();
    let zero = [T::zero(); 2];
    let mut area = T::zero();
    let mut cog = [T::zero(); 2];
    for i_edge in 0..num_vtx {
        let i0 = i_edge;
        let i1 = (i_edge + 1) % num_vtx;
        let p0 = &vtx2xy[i0];
        let p1 = &vtx2xy[i1];
        let area0 = del_geo_core::tri2::area(&zero, p0, p1);
        area += area0;
        cog[0] += (p0[0] + p1[0]) * frac_three * area0;
        cog[1] += (p0[1] + p1[1]) * frac_three * area0;
    }
    cog[0] /= area;
    cog[1] /= area;
    cog
}

#[test]
fn test_cog_() {
    let vtx2xy: Vec<[f32; 2]> = vec![
        [-1.0, -5.0],
        [-0.5, -5.0],
        [0.5, -5.0],
        [1.0, -5.0],
        [1.0, 5.0],
        [-1.0, 5.0],
    ];
    let cog = cog_as_face(&vtx2xy);
    assert!(cog[0].abs() < 1.0e-8);
    assert!(cog[1].abs() < 1.0e-8);
}

/// star shape
pub fn from_pentagram<Real>(center: &[Real], scale: Real) -> Vec<[Real; 2]>
where
    Real: num_traits::Float + num_traits::FloatConst,
{
    let one = Real::one();
    let two = one + one;
    let three = two + one;
    let five = two + three;
    let dt: Real = Real::PI() / five;
    let hp: Real = Real::FRAC_PI_2();
    let ratio = two / (three + five.sqrt());
    let mut xys = Vec::<[Real; 2]>::new();
    for i in 0..10usize {
        let rad = if i % 2 == 0 { scale } else { ratio * scale };
        let i = Real::from(rad).unwrap();
        xys.push([
            (dt * i + hp).cos() * rad + center[0],
            (dt * i + hp).sin() * rad + center[1],
        ]);
    }
    xys
}

pub fn from_circle(rad: f32, n: usize) -> Vec<[f32; 2]> {
    let mut vtx2xy = vec![[0f32; 2]; n];
    for (i, xy) in vtx2xy.iter_mut().enumerate() {
        let theta = std::f32::consts::PI * 2_f32 * i as f32 / n as f32;
        xy[0] = rad * f32::cos(theta);
        xy[1] = rad * f32::sin(theta);
    }
    vtx2xy
}

pub fn distance_to_point<Real>(vtx2xy: &[[Real; 2]], g: &[Real; 2]) -> Option<Real>
where
    Real: num_traits::Float + std::fmt::Debug + 'static,
    usize: AsPrimitive<Real>,
{
    let (_local_coord, pos) = nearest_to_point(vtx2xy, g)?;
    let dist = del_geo_core::edge2::length(&pos, g);
    Some(dist)
}

pub fn nearest_to_point<Real>(vtx2xy: &[[Real; 2]], g: &[Real; 2]) -> Option<(Real, [Real; 2])>
where
    Real: num_traits::Float + std::fmt::Debug + 'static,
    usize: AsPrimitive<Real>,
{
    // visit all the boudnary
    let np = vtx2xy.len();
    let mut dist_min: Option<Real> = None;
    let mut p_near = [Real::zero(), Real::zero()];
    let mut i_edge_min = usize::MAX;
    let mut ratio_min = Real::zero();
    for ip in 0..np {
        let jp = (ip + 1) % np;
        let pi = &vtx2xy[ip];
        let pj = &vtx2xy[jp];
        let (ratio, pos) = del_geo_core::edge2::nearest_to_point(pi, pj, g);
        let dist = del_geo_core::edge2::length(&pos, g);
        let is_update = if let Some(dist_min) = dist_min {
            dist < dist_min
        } else {
            true
        };
        if is_update {
            dist_min = Some(dist);
            p_near = pos;
            i_edge_min = ip;
            ratio_min = ratio;
        };
    }
    dist_min.map(|_dist_min| (i_edge_min.as_() + ratio_min, p_near))
}

pub fn moment_of_inertia(vtx2xy: &[[f32; 2]], pivot: &[f32; 2]) -> f32 {
    use del_geo_core::vec2;
    let ne = vtx2xy.len();
    let mut sum_i = 0.0;
    for ie in 0..ne {
        let ip0 = ie;
        let ip1 = (ie + 1) % ne;
        let p0 = [vtx2xy[ip0][0] - pivot[0], vtx2xy[ip0][1] - pivot[1]];
        let p1 = [vtx2xy[ip1][0] - pivot[0], vtx2xy[ip1][1] - pivot[1]];
        let a0 = vec2::area_quadrilateral(&p0, &p1) * 0.5;
        sum_i += a0 * (vec2::dot(&p0, &p0) + vec2::dot(&p0, &p1) + vec2::dot(&p1, &p1));
    }
    sum_i * (1.0 / 6.0)
}

/// signed distance function
/// * `vtx2xy` - flat array of coordinates
/// * `q` - pont to be evaluated
pub fn wdw_sdf(vtx2xy: &[[f32; 2]], q: &[f32; 2]) -> (f32, [f32; 2]) {
    use del_geo_core::vec2;
    let nej = vtx2xy.len();
    let mut min_dist = -1.0;
    let mut winding_number = 0f32;
    let mut pos_near = [0f32; 2];
    let mut ie_near = 0;
    for iej in 0..nej {
        let ps = &vtx2xy[iej % nej];
        let pe = &vtx2xy[(iej + 1) % nej];
        winding_number += del_geo_core::edge2::winding_number(ps, pe, q);
        let (_rm, pm) = del_geo_core::edge2::nearest_to_point(ps, pe, q);
        let dist0 = del_geo_core::edge2::length(&pm, q);
        if min_dist > 0. && dist0 > min_dist {
            continue;
        }
        min_dist = dist0;
        pos_near = pm;
        ie_near = iej;
    }
    //
    let normal_out = {
        // if distance is small use edge's normal
        let ps = &vtx2xy[ie_near % nej];
        let pe = &vtx2xy[(ie_near + 1) % nej];
        let ne = vec2::sub(pe, ps);
        let ne = vec2::rotate(&ne, -std::f32::consts::PI * 0.5);
        vec2::normalize(&ne)
    };
    //
    // dbg!(winding_number);
    if (winding_number - 1.0).abs() < 0.5 {
        // inside
        let normal = if min_dist < 1.0e-5 {
            normal_out
        } else {
            vec2::normalize(&vec2::sub(&pos_near, q))
        };
        (-min_dist, normal)
    } else {
        let normal = if min_dist < 1.0e-5 {
            normal_out
        } else {
            vec2::normalize(&vec2::sub(q, &pos_near))
        };
        (min_dist, normal)
    }
}

#[test]
fn test_polygon2_sdf() {
    let vtx2xy: Vec<[f32; 2]> = vec![[0., 0.], [1.0, 0.0], [1.0, 0.2], [0.0, 0.2]];
    use del_geo_core::vec2;
    {
        let (sdf, normal) = wdw_sdf(&vtx2xy, &[0.01, 0.1]);
        assert!((sdf + 0.01).abs() < 1.0e-5);
        assert!(vec2::length(&vec2::sub(&normal, &[-1., 0.])) < 1.0e-5);
    }
    {
        let (sdf, normal) = wdw_sdf(&vtx2xy, &[-0.01, 0.1]);
        assert!((sdf - 0.01).abs() < 1.0e-5);
        assert!(vec2::length(&vec2::sub(&normal, &[-1., 0.])) < 1.0e-5);
    }
}

pub fn to_uniform_density_random_points<Real>(
    vtx2xy: &[[Real; 2]],
    cell_len: Real,
    rng: &mut rand::rngs::StdRng,
) -> Vec<[Real; 2]>
where
    Real: num_traits::Float + num_traits::FloatConst + AsPrimitive<usize>,
    rand::distr::StandardUniform: rand::distr::Distribution<Real>,
    usize: AsPrimitive<Real>,
{
    let aabb = crate::vtx2xy::aabb2(vtx2xy);
    use rand::RngExt;
    let base_pos = [
        aabb[0] - cell_len * rng.random::<Real>(),
        aabb[1] - cell_len * rng.random::<Real>(),
    ];
    let nx = ((aabb[2] - base_pos[0]) / cell_len).as_() + 1;
    let ny = ((aabb[3] - base_pos[1]) / cell_len).as_() + 1;
    let mut res = vec![];
    for ix in 0..nx {
        for iy in 0..ny {
            let x = base_pos[0] + (ix.as_() + rng.random::<Real>()) * cell_len;
            let y = base_pos[1] + (iy.as_() + rng.random::<Real>()) * cell_len;
            let is_inside = is_include_a_point(vtx2xy, &[x, y]);
            if !is_inside {
                continue;
            }
            res.push([x, y]);
        }
    }
    res
}

#[allow(clippy::identity_op)]
pub fn to_svg<Real>(vtx2xy: &[[Real; 2]], transform: &[Real; 9]) -> String
where
    Real: std::fmt::Display + Copy + num_traits::Float,
{
    let mut res = String::new();
    let num_vtx = vtx2xy.len();
    for (ivtx, xy) in vtx2xy.iter().enumerate() {
        let a = del_geo_core::mat3_col_major::transform_homogeneous(transform, xy).unwrap();
        res += format!("{} {}", a[0], a[1]).as_str();
        if ivtx != num_vtx - 1 {
            res += ",";
        }
    }
    res
}

#[test]
fn test_circle() {
    let vtx2xy0 = from_circle(1.0, 300);
    let arclen0 = crate::polyloop::arclength::<f32, 2>(&vtx2xy0);
    assert!((arclen0 - 2. * std::f32::consts::PI).abs() < 1.0e-3);
    //
    {
        let ndiv1 = 330;
        let vtx2xy1 = crate::polyloop::resample::<f32, 2>(&vtx2xy0, ndiv1);
        assert_eq!(vtx2xy1.len(), ndiv1);
        let arclen1 = crate::polyloop::arclength::<f32, 2>(&vtx2xy1);
        assert!((arclen0 - arclen1).abs() < 1.0e-3);
        let edge2length1 = crate::polyloop::edge2length::<f32, 2>(&vtx2xy1);
        let min_edge_len1 = edge2length1
            .iter()
            .min_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        assert!((min_edge_len1 - arclen1 / ndiv1 as f32).abs() < 1.0e-3);
    }
    {
        let ndiv2 = 156;
        let vtx2xy2 = crate::polyloop::resample::<f32, 2>(&vtx2xy0, ndiv2);
        assert_eq!(vtx2xy2.len(), ndiv2);
        let arclen2 = crate::polyloop::arclength::<f32, 2>(&vtx2xy2);
        assert!((arclen0 - arclen2).abs() < 1.0e-3);
        let edge2length2 = crate::polyloop::edge2length::<f32, 2>(&vtx2xy2);
        let min_edge_len2 = edge2length2
            .iter()
            .min_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        assert!((min_edge_len2 - arclen2 / ndiv2 as f32).abs() < 1.0e-3);
    }
}

pub fn meshing_to_trimesh2<Index, Real>(
    vtxl2xy: &[[Real; 2]],
    edge_length_boundary: Real,
    edge_length_internal: Real,
) -> (Vec<Index>, Vec<Real>)
where
    Real: Copy
        + 'static
        + num_traits::Float
        + AsPrimitive<usize>
        + std::fmt::Display
        + std::fmt::Debug,
    Index: Copy + 'static,
    f64: AsPrimitive<Real>,
    usize: AsPrimitive<Real> + AsPrimitive<Index>,
{
    let (tri2vtx, vtx2xy) = crate::trimesh2_dynamic::meshing_from_polyloop2::<Index, Real>(
        vtxl2xy,
        edge_length_boundary,
        edge_length_internal,
    );
    (tri2vtx.into_flattened(), vtx2xy.into_flattened())
}

pub fn sample_poisson_disk<RNG>(
    vtxl2xy: &[[f32; 2]],
    radius: f32,
    num_iteration: usize,
    reng: &mut RNG,
) -> Vec<[f32; 2]>
where
    RNG: rand::Rng,
{
    use del_geo_core::vec2::Vec2;
    let (tri2vtx, vtx2xyz) =
        crate::trimesh2_dynamic::meshing_from_polyloop2::<usize, f32>(vtxl2xy, -1., -1.);
    let tri2cumarea = crate::trimesh::tri2cumsumarea(&tri2vtx, vtx2xyz.as_flattened(), 2);
    let mut vtx2vectwo: Vec<[f32; 2]> = vec![];
    for _iter in 0..num_iteration {
        let (i_tri, r0, r1) =
            crate::trimesh::sample_uniformly(&tri2cumarea, reng.random(), reng.random());
        let pos = crate::trimesh::position_from_barycentric_coordinate::<f32, 2>(
            &tri2vtx, &vtx2xyz, i_tri, r0, r1,
        );
        let mut is_near = false;
        for pos0 in &vtx2vectwo {
            // TODO: use kd-tree to accelerate this process
            if pos0.sub(&pos).norm() > radius {
                continue;
            }
            is_near = true;
            break;
        }
        if is_near {
            continue;
        }
        vtx2vectwo.push(pos);
    }
    vtx2vectwo
}

#[test]
fn test_sample_poisson_disk() {
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    //
    let mut reng = rand::rng();
    let vtxl2xy: Vec<[f32; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let vtx2xy = sample_poisson_disk(&vtxl2xy, 0.1, 2000, &mut reng);
    {
        // write boundary and
        let mut flat = vtxl2xy.as_flattened().to_vec();
        flat.extend(vtx2xy.as_flattened());
        let flat3: Vec<[f32; 3]> = flat
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[x, y]| [x, y, 0.])
            .collect();
        crate::io_wavefront_obj::save_edge2vtx_vtx2xyz(
            path_dir_out.join("polyloop2__sample_poisson_disk.obj"),
            &[[0usize, 1], [1, 2], [2, 3], [3, 0]],
            &flat3,
        )
        .unwrap();
    }
}
