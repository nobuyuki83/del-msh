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

/// weights of the vertices for the point `p` on the edge between `i_vtx` and the next vertex
fn linear_weights_on_edge<Real>(vtx2xy: &[[Real; 2]], i_vtx: usize, p: &[Real; 2]) -> Vec<Real>
where
    Real: num_traits::Float,
{
    let j_vtx = (i_vtx + 1) % vtx2xy.len();
    let l0 = del_geo_core::edge2::length(&vtx2xy[i_vtx], p);
    let l1 = del_geo_core::edge2::length(&vtx2xy[j_vtx], p);
    let ratio = if l0.is_zero() { l0 } else { l0 / (l0 + l1) };
    let mut vtx2weight = vec![Real::zero(); vtx2xy.len()];
    vtx2weight[i_vtx] = Real::one() - ratio;
    vtx2weight[j_vtx] = ratio;
    vtx2weight
}

/// Mean value coordinates of the point `p` with respect to the polyloop.
///
/// Returns the weight of each vertex. The weights sum to one, and they reproduce `p`
/// as the weighted sum of the vertices. A value on the vertices is interpolated by
/// summing it up with these weights.
///
/// * The polyloop can be non-convex, where the weights can be negative.
///   The result does not depend on the orientation of the polyloop.
/// * If `p` is on an edge, the weights are the linear interpolation on that edge.
///
/// For the weights that are non-negative also for a non-convex polyloop,
/// see [`positive_mean_value_coordinates`].
///
/// This is a port of `MeanValueCoordinate_Polygon2` in delfem2.
pub fn mean_value_coordinates<Real>(vtx2xy: &[[Real; 2]], p: &[Real; 2]) -> Vec<Real>
where
    Real: num_traits::Float,
{
    use del_geo_core::edge2;
    let num_vtx = vtx2xy.len();
    let zero = Real::zero();
    let mut vtx2weight = vec![zero; num_vtx];
    let mut sum = zero;
    for i0 in 0..num_vtx {
        let i1 = (i0 + 1) % num_vtx;
        let (p0, p1) = (&vtx2xy[i0], &vtx2xy[i1]);
        let Some([w0, w1]) = edge2::mean_value_weights(p0, p1, p) else {
            return linear_weights_on_edge(vtx2xy, i0, p);
        };
        vtx2weight[i0] = vtx2weight[i0] + w0;
        vtx2weight[i1] = vtx2weight[i1] + w1;
        sum = sum + w0 + w1;
    }
    vtx2weight.iter_mut().for_each(|w| *w = *w / sum);
    vtx2weight
}

/// Positive mean value coordinates of the point `p` with respect to the polyloop.
///
/// Only the parts of the edges visible from `p` contribute to the weights. Thus, the weights are
/// non-negative even if the polyloop is non-convex. The weights sum to one, and they reproduce `p`
/// as the weighted sum of the vertices. For a convex polyloop, they are the same as
/// [`mean_value_coordinates`].
///
/// * Returns `None` if `p` is outside the polyloop, where the coordinates are not defined.
/// * The result does not depend on the orientation of the polyloop.
/// * If `p` is on an edge (up to the rounding error), the weights are the linear interpolation on that edge.
/// * The computational cost is quadratic to the number of vertices.
///
/// Yaron Lipman, Johannes Kopf, Daniel Cohen-Or, and David Levin. 2007.
/// "GPU-assisted positive mean value coordinates for mesh deformations". SGP 2007.
pub fn positive_mean_value_coordinates<Real>(
    vtx2xy: &[[Real; 2]],
    p: &[Real; 2],
) -> Option<Vec<Real>>
where
    Real: num_traits::Float + num_traits::FloatConst,
{
    use del_geo_core::{edge2, vec2};
    let num_vtx = vtx2xy.len();
    let zero = Real::zero();
    let one = Real::one();
    let half = one / (one + one);
    // `p` is regarded as on an edge if the distance is within the rounding error of the coordinates.
    // Otherwise, a point sampled on an edge may be classified as outside.
    let tol = {
        let scale = vtx2xy
            .as_flattened()
            .iter()
            .fold(zero, |a, &b| a.max(b.abs()));
        Real::from(8).unwrap() * Real::epsilon() * scale
    };
    if let Some(i_vtx) = (0..num_vtx).find(|&i0| {
        let (_, q) = edge2::nearest_to_point(&vtx2xy[i0], &vtx2xy[(i0 + 1) % num_vtx], p);
        edge2::length(&q, p) <= tol
    }) {
        return Some(linear_weights_on_edge(vtx2xy, i_vtx, p));
    }
    if winding_number(vtx2xy, p).abs() < half {
        return None;
    }
    // Directions from `p` to the vertices, sorted by the angle.
    // A single edge is visible between two consecutive directions.
    let mut dirs: Vec<(Real, [Real; 2])> = vtx2xy
        .iter()
        .map(|q| {
            let d = vec2::sub(q, p);
            (d[1].atan2(d[0]), d)
        })
        .collect();
    dirs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut vtx2weight = vec![zero; num_vtx];
    let mut sum = zero;
    for i_dir in 0..num_vtx {
        let (angle_a, dir_a) = dirs[i_dir];
        let (angle_b, dir_b) = if i_dir + 1 < num_vtx {
            dirs[i_dir + 1]
        } else {
            (dirs[0].0 + Real::TAU(), dirs[0].1)
        };
        if angle_b - angle_a <= Real::TAU() * Real::epsilon() {
            continue; // the same direction
        }
        // find the edge that the ray in the middle of the two directions hits first
        let (sin, cos) = ((angle_a + angle_b) * half).sin_cos();
        let mut hit: Option<(Real, usize)> = None;
        for i0 in 0..num_vtx {
            let i1 = (i0 + 1) % num_vtx;
            let Some((ratio, depth)) =
                edge2::intersection_line(&vtx2xy[i0], &vtx2xy[i1], p, &[cos, sin])
            else {
                continue;
            };
            let is_hit = ratio >= zero && ratio <= one && depth > zero;
            if is_hit && hit.is_none_or(|(depth_min, _)| depth < depth_min) {
                hit = Some((depth, i0));
            }
        }
        let Some((_, i0)) = hit else {
            continue;
        };
        let i1 = (i0 + 1) % num_vtx;
        let (p0, p1) = (&vtx2xy[i0], &vtx2xy[i1]);
        // the visible part of the edge is between `ratio_a` and `ratio_b`
        let clip = |dir: &[Real; 2]| {
            edge2::intersection_line(p0, p1, p, dir).map(|(ratio, _)| ratio.max(zero).min(one))
        };
        let (Some(ratio_a), Some(ratio_b)) = (clip(&dir_a), clip(&dir_b)) else {
            continue;
        };
        let pa = edge2::position_from_ratio(p0, p1, ratio_a);
        let pb = edge2::position_from_ratio(p0, p1, ratio_b);
        let Some([wa, wb]) = edge2::mean_value_weights(&pa, &pb, p) else {
            return Some(linear_weights_on_edge(vtx2xy, i0, p));
        };
        // distribute the weights to the end points of the edge
        vtx2weight[i0] = vtx2weight[i0] + wa * (one - ratio_a) + wb * (one - ratio_b);
        vtx2weight[i1] = vtx2weight[i1] + wa * ratio_a + wb * ratio_b;
        sum = sum + wa + wb;
    }
    vtx2weight.iter_mut().for_each(|w| *w = *w / sum);
    Some(vtx2weight)
}

#[test]
fn test_positive_mean_value_coordinates() {
    let convex = vec![[0., 0.], [1., 0.], [1.5, 0.7], [0.8, 1.3], [-0.2, 0.9]];
    let concave = vec![[0., 0.], [2., 0.], [2., 2.], [1., 0.5], [0., 2.]];
    // "U" shape, which has collinear edges
    let u_shape = vec![
        [0., 0.],
        [2.1, 0.],
        [2.1, 2.],
        [1.4, 2.],
        [1.4, 0.6],
        [0.7, 0.6],
        [0.7, 2.],
        [0., 2.],
    ];
    let star = from_pentagram(&[1., 1.], 1f64);
    let mut num_negative = 0; // number of points where the ordinary coordinates are negative
    for (i_shape, vtx2xy) in [convex, concave, u_shape.clone(), star].iter().enumerate() {
        let mut reversed = vtx2xy.clone();
        reversed.reverse();
        for (ix, iy) in itertools::iproduct!(-5..26, -5..26) {
            let p = [ix as f64 * 0.1, iy as f64 * 0.1];
            let Some(weight0) = positive_mean_value_coordinates(vtx2xy, &p) else {
                assert!(!is_include_a_point(vtx2xy, &p));
                assert!(positive_mean_value_coordinates(&reversed, &p).is_none());
                continue;
            };
            assert!(weight0.iter().all(|&w| w >= 0.));
            assert!((weight0.iter().sum::<f64>() - 1.).abs() < 1.0e-10);
            for i_dim in 0..2 {
                let q: f64 = std::iter::zip(&weight0, vtx2xy)
                    .map(|(w, xy)| w * xy[i_dim])
                    .sum();
                assert!((q - p[i_dim]).abs() < 1.0e-10);
            }
            let weight1 = positive_mean_value_coordinates(&reversed, &p).unwrap();
            for (w0, w1) in weight0.iter().zip(weight1.iter().rev()) {
                assert!((w0 - w1).abs() < 1.0e-10);
            }
            let weight2 = mean_value_coordinates(vtx2xy, &p);
            num_negative += weight2.iter().any(|&w| w < -1.0e-3) as usize;
            if i_shape == 0 {
                for (w0, w2) in weight0.iter().zip(&weight2) {
                    assert!((w0 - w2).abs() < 1.0e-10);
                }
            }
        }
    }
    assert!(num_negative > 0);
    {
        // Compare with the definition: the average over the directions of the linear interpolation
        // at the first hit point, weighted by the inverse of the distance.
        let p = [0.31, 1.23];
        let num_dir = 100_000;
        let mut expected = vec![0.; u_shape.len()];
        for i_dir in 0..num_dir {
            let theta = (i_dir as f64 + 0.5) / num_dir as f64 * std::f64::consts::TAU;
            let dir = [theta.cos(), theta.sin()];
            let (depth, i0, ratio) = (0..u_shape.len())
                .filter_map(|i0| {
                    let i1 = (i0 + 1) % u_shape.len();
                    let (ratio, depth) = del_geo_core::edge2::intersection_line(
                        &u_shape[i0],
                        &u_shape[i1],
                        &p,
                        &dir,
                    )?;
                    ((0. ..=1.).contains(&ratio) && depth > 0.).then_some((depth, i0, ratio))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            expected[i0] += (1. - ratio) / depth;
            expected[(i0 + 1) % u_shape.len()] += ratio / depth;
        }
        let sum: f64 = expected.iter().sum();
        let vtx2weight = positive_mean_value_coordinates(&u_shape, &p).unwrap();
        for (w, e) in vtx2weight.iter().zip(&expected) {
            assert!((w - e / sum).abs() < 1.0e-4, "{w} {}", e / sum);
        }
        // the tip of the other arm is invisible
        assert_eq!(vtx2weight[3], 0.);
    }
    {
        let square = [[0f32, 0.], [1., 0.], [1., 1.], [0., 1.]];
        let vtx2weight = positive_mean_value_coordinates(&square, &[0.5, 0.5]).unwrap();
        assert!(vtx2weight.iter().all(|w| (w - 0.25).abs() < 1.0e-6));
    }
}

#[test]
fn test_mean_value_coordinates() {
    // check partition of unity and linear precision
    let check = |vtx2xy: &[[f64; 2]], p: &[f64; 2]| {
        let vtx2weight = mean_value_coordinates(vtx2xy, p);
        assert_eq!(vtx2weight.len(), vtx2xy.len());
        assert!((vtx2weight.iter().sum::<f64>() - 1.).abs() < 1.0e-10);
        for i_dim in 0..2 {
            let q: f64 = std::iter::zip(&vtx2weight, vtx2xy)
                .map(|(w, xy)| w * xy[i_dim])
                .sum();
            assert!((q - p[i_dim]).abs() < 1.0e-10, "{p:?} {q}");
        }
        vtx2weight
    };
    let convex = [[0., 0.], [1., 0.], [1.5, 0.7], [0.8, 1.3], [-0.2, 0.9]];
    let concave = [[0., 0.], [2., 0.], [2., 2.], [1., 0.5], [0., 2.]];
    for vtx2xy in [convex, concave] {
        let mut reversed = vtx2xy;
        reversed.reverse();
        // the grid includes points inside, outside, on the edges, and on the vertices
        for (ix, iy) in itertools::iproduct!(-5..26, -5..26) {
            let p = [ix as f64 * 0.1, iy as f64 * 0.1];
            let weight0 = check(&vtx2xy, &p);
            let weight1 = check(&reversed, &p);
            for (w0, w1) in weight0.iter().zip(weight1.iter().rev()) {
                assert!((w0 - w1).abs() < 1.0e-10);
            }
            if vtx2xy == convex && is_include_a_point(&vtx2xy, &p) {
                assert!(weight0.iter().all(|&w| w > -1.0e-10));
            }
        }
        for i0 in 0..5 {
            let i1 = (i0 + 1) % 5;
            let mut expected = [0.; 5];
            expected[i0] = 1.;
            assert_eq!(check(&vtx2xy, &vtx2xy[i0]), expected);
            // on the edge, and very close to the edge
            let (p0, p1) = (vtx2xy[i0], vtx2xy[i1]);
            expected[i0] = 0.7;
            expected[i1] = 0.3;
            for eps in [0., 1.0e-15, 1.0e-13, -1.0e-13] {
                let p = [
                    p0[0] * 0.7 + p1[0] * 0.3 - eps * (p1[1] - p0[1]),
                    p0[1] * 0.7 + p1[1] * 0.3 + eps * (p1[0] - p0[0]),
                ];
                for (w, e) in check(&vtx2xy, &p).iter().zip(&expected) {
                    assert!((w - e).abs() < 1.0e-10);
                }
            }
        }
    }
    {
        // the center of a square, in single precision
        let square = [[0f32, 0.], [1., 0.], [1., 1.], [0., 1.]];
        let vtx2weight = mean_value_coordinates(&square, &[0.5, 0.5]);
        assert!(vtx2weight.iter().all(|w| (w - 0.25).abs() < 1.0e-6));
    }
}

/// Save the coordinate functions for the tip of an arm of the "U" shape as colored meshes
#[test]
fn test_mean_value_coordinates_contour() {
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    let vtxl2xy = [
        [0f64, 0.],
        [2.1, 0.],
        [2.1, 2.],
        [1.4, 2.],
        [1.4, 0.6],
        [0.7, 0.6],
        [0.7, 2.],
        [0., 2.],
    ];
    // the value is one on this vertex (inner side of the tip of the right arm) and zero on the others
    let i_vtxl = 3;
    let (tri2vtx, vtx2xy) =
        crate::trimesh2_meshing::meshing_from_polyloop2::<usize, f64>(&vtxl2xy, 0.03, 0.03);
    let vtx2xyz: Vec<[f64; 3]> = vtx2xy.iter().map(|&[x, y]| [x, y, 0.]).collect();
    let save = |name: &str, vtx2val: &[f64]| {
        let min = vtx2val.iter().copied().fold(f64::INFINITY, f64::min);
        let max = vtx2val.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        println!("{name}: min={min} max={max}");
        // blue: negative, white: zero, red: positive.
        // The range is narrow (i.e., saturated) to visualize the small negative values.
        let vtx2rgb: Vec<[f32; 3]> = vtx2val
            .iter()
            .map(|&v| {
                del_canvas::colormap::apply_colormap(
                    v as f32,
                    -0.05,
                    0.05,
                    del_canvas::colormap::COLORMAP_BWR,
                )
            })
            .collect();
        crate::io::wavefront_obj::save_tri2vtx_vtx2xyz_vtx2rgb(
            path_dir_out.join(format!(
                "polyloop2__mean_value_coordinates_contour__{name}.obj"
            )),
            &tri2vtx,
            &vtx2xyz,
            &vtx2rgb,
        )
        .unwrap();
        (min, max)
    };
    let vtx2val: Vec<f64> = vtx2xy
        .iter()
        .map(|p| mean_value_coordinates(&vtxl2xy, p)[i_vtxl])
        .collect();
    let (min, max) = save("ordinary", &vtx2val);
    assert!(min < 0. && (max - 1.).abs() < 1.0e-10);
    let vtx2val: Vec<f64> = vtx2xy
        .iter()
        .map(|p| positive_mean_value_coordinates(&vtxl2xy, p).unwrap()[i_vtxl])
        .collect();
    let (min, max) = save("positive", &vtx2val);
    assert!(min >= 0. && (max - 1.).abs() < 1.0e-10);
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

/// Signed distance and outward normal at `q` for a counterclockwise polygon.
/// The distance is negative inside, zero on the boundary, and positive outside.
pub fn wdw_sdf(vtx2xy: &[[f32; 2]], q: &[f32; 2]) -> (f32, [f32; 2]) {
    use del_geo_core::vec2;
    let nej = vtx2xy.len();
    let mut min_dist = f32::INFINITY;
    let mut winding_number = 0f32;
    let mut pos_near = [0f32; 2];
    let mut ie_near = 0;
    for iej in 0..nej {
        let ps = &vtx2xy[iej % nej];
        let pe = &vtx2xy[(iej + 1) % nej];
        winding_number += del_geo_core::edge2::winding_number(ps, pe, q);
        let (_rm, pm) = del_geo_core::edge2::nearest_to_point(ps, pe, q);
        let dist0 = del_geo_core::edge2::length(&pm, q);
        if dist0 > min_dist {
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

#[test]
fn test_wdw_sdf_u_shape() -> anyhow::Result<()> {
    use del_canvas::colormap::{apply_colormap, COLORMAP_BWR};
    let u_shape = [
        [-3., -3.],
        [3., -3.],
        [3., 3.],
        [1., 3.],
        [1., -1.],
        [-1., -1.],
        [-1., 3.],
        [-3., 3.],
    ];
    // By symmetry, the nearest boundary is on one of the five segments at x >= 0.
    let expected_sdf = |[x, y]: [f32; 2]| {
        let x = x.abs();
        let bottom = (y + 3.).hypot((x - 3.).max(0.));
        let outer = (x - 3.).hypot(y - y.clamp(-3., 3.));
        let tip = (y - 3.).hypot(x - x.clamp(1., 3.));
        let inner = (x - 1.).hypot(y - y.clamp(-1., 3.));
        let notch = (y + 1.).hypot((x - 1.).max(0.));
        let d = bottom.min(outer).min(tip).min(inner).min(notch);
        if x < 3. && y.abs() < 3. && (x > 1. || y < -1.) {
            -d
        } else {
            d
        }
    };
    // The grid covers [-4, 4]^2 and includes every corner and edge of the U.
    const N: usize = 257;
    let tri2vtx = crate::tri2vtx::from_grid(N, N);
    let mut vtx2xyz = Vec::with_capacity(N * N);
    let mut vtx2rgb = Vec::with_capacity(N * N);
    let step = 8. / (N - 1) as f32;
    for (iy, ix) in itertools::iproduct!(0..N, 0..N) {
        let p = [ix as f32 * step - 4., iy as f32 * step - 4.];
        let (sdf, _) = wdw_sdf(&u_shape, &p);
        let expected = expected_sdf(p);
        assert!(
            (sdf - expected).abs() < 1.0e-5,
            "{p:?}: {sdf} != {expected}"
        );
        vtx2xyz.push([p[0], p[1], 0.]);
        // Blue inside, white on the boundary, red outside (including the notch).
        vtx2rgb.push(apply_colormap(sdf, -1.5, 1.5, COLORMAP_BWR));
    }
    let out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(out)?;
    crate::io::wavefront_obj::save_tri2vtx_vtx2xyz_vtx2rgb(
        out.join("polyloop2__wdw_sdf__u_shape.obj"),
        &tri2vtx,
        &vtx2xyz,
        &vtx2rgb,
    )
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
    let (tri2vtx, vtx2xy) = crate::trimesh2_meshing::meshing_from_polyloop2::<Index, Real>(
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
        crate::trimesh2_meshing::meshing_from_polyloop2::<usize, f32>(vtxl2xy, -1., -1.);
    let tri2cumarea = crate::trimesh::tri2cumsumarea(&tri2vtx, vtx2xyz.as_flattened(), 2);
    let mut vtx2vectwo: Vec<[f32; 2]> = vec![];
    for _iter in 0..num_iteration {
        let point = crate::trimesh::sample_uniformly(&tri2cumarea, reng.random(), reng.random());
        let pos = point.position(&tri2vtx, &vtx2xyz);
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
        crate::io::wavefront_obj::save_edge2vtx_vtx2xyz(
            path_dir_out.join("polyloop2__sample_poisson_disk.obj"),
            &[[0usize, 1], [1, 2], [2, 3], [3, 0]],
            &flat3,
        )
        .unwrap();
    }
}

/// Find a pair of edges sharing a point other than the vertex between the adjacent edges.
/// The loop is simple if the result is `None`.
///
/// The edges are sorted along the x-axis to skip the pairs far from each other.
pub fn find_intersecting_edges<T>(vtx2xy: &[[T; 2]]) -> Option<(usize, usize)>
where
    T: num_traits::Float,
{
    let n = vtx2xy.len();
    let pos = |i: usize| vtx2xy[i % n].map(|v| v.to_f64().unwrap());
    let range = |i: usize, k: usize| {
        let (a, b) = (pos(i)[k], pos(i + 1)[k]);
        (a.min(b), a.max(b))
    };
    // twice the signed area
    let area = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let mut edges: Vec<usize> = (0..n).collect();
    edges.sort_by(|&i, &j| range(i, 0).0.total_cmp(&range(j, 0).0));
    for (i, &i_edge) in edges.iter().enumerate() {
        let (_, x_max) = range(i_edge, 0);
        let (y_min, y_max) = range(i_edge, 1);
        for &j_edge in &edges[i + 1..] {
            if range(j_edge, 0).0 > x_max {
                break;
            }
            let (y_min1, y_max1) = range(j_edge, 1);
            if y_min1 > y_max || y_max1 < y_min {
                continue;
            }
            let (e0, e1) = (i_edge.min(j_edge), i_edge.max(j_edge));
            let is_intersecting = if e0 + 1 == e1 || (e0 == 0 && e1 + 1 == n) {
                // adjacent edges overlap only if the loop is folded at the shared vertex
                let i_vtx = if e0 + 1 == e1 { e1 } else { 0 };
                let (a, b, c) = (pos(i_vtx + n - 1), pos(i_vtx), pos(i_vtx + 1));
                let dot = (a[0] - b[0]) * (c[0] - b[0]) + (a[1] - b[1]) * (c[1] - b[1]);
                area(a, b, c) == 0. && dot >= 0.
            } else {
                let (p0, p1, q0, q1) = (pos(e0), pos(e0 + 1), pos(e1), pos(e1 + 1));
                let is_separated = |a: f64, b: f64| (a > 0. && b > 0.) || (a < 0. && b < 0.);
                // the bounding boxes overlap here, thus this is also valid for the parallel edges
                !is_separated(area(p0, p1, q0), area(p0, p1, q1))
                    && !is_separated(area(q0, q1, p0), area(q0, q1, p1))
            };
            if is_intersecting {
                return Some((e0, e1));
            }
        }
    }
    None
}

#[test]
fn test_find_intersecting_edges() {
    let square = [[0f32, 0.], [1., 0.], [1., 1.], [0., 1.]];
    assert_eq!(find_intersecting_edges(&square), None);
    let subdivided = [[0f32, 0.], [1., 0.], [2., 0.], [2., 1.], [1., 1.], [0., 1.]];
    assert_eq!(find_intersecting_edges(&subdivided), None);
    let bowtie = [[0f32, 0.], [1., 1.], [1., 0.], [0., 1.]];
    assert_eq!(find_intersecting_edges(&bowtie), Some((0, 2)));
    let touching = [[0f32, 0.], [2., 0.], [2., 2.], [1., 0.], [0., 2.]];
    assert!(find_intersecting_edges(&touching).is_some());
    let folded = [[0f32, 0.], [2., 0.], [1., 0.], [1., 1.]];
    assert!(find_intersecting_edges(&folded).is_some());
    let collinear = [[0f32, 0.], [1., 0.], [2., 0.]];
    assert!(find_intersecting_edges(&collinear).is_some());
    // compare with the test of all the pairs for random loops
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let mut num_simple = 0;
    for _ in 0..1000 {
        let n = rng.random_range(4..8);
        let p: Vec<[f32; 2]> = (0..n).map(|_| [rng.random(), rng.random()]).collect();
        let is_simple = (0..n).all(|i| {
            (i + 2..n).filter(|&j| (j + 1) % n != i).all(|j| {
                let (p0, p1, q0, q1) = (&p[i], &p[i + 1], &p[j], &p[(j + 1) % n]);
                del_geo_core::edge2::intersection_edge2(p0, p1, q0, q1).is_none()
            })
        });
        assert_eq!(find_intersecting_edges(&p).is_none(), is_simple);
        num_simple += usize::from(is_simple);
    }
    assert!(num_simple > 50 && num_simple < 950);
}
