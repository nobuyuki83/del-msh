//! 3D polygon mesh whose polygons are triangles or quads

/// Position on the element `i_elem` at the local parameter `uv` (see [`find_nearest_bruteforce`])
pub fn position_on_elem(
    elem2idx_offset: &[usize],
    idx2vtx: &[usize],
    vtx2xyz: &[[f32; 3]],
    i_elem: usize,
    uv: &[f32; 2],
) -> [f32; 3] {
    let vtxs = &idx2vtx[elem2idx_offset[i_elem]..elem2idx_offset[i_elem + 1]];
    let [u, v] = *uv;
    match vtxs.len() {
        3 => del_geo_core::tri3::position_from_barycentric_coords(
            &vtx2xyz[vtxs[0]],
            &vtx2xyz[vtxs[1]],
            &vtx2xyz[vtxs[2]],
            &[1. - u - v, u, v],
        ),
        4 => del_geo_core::quad3::position(
            u,
            v,
            &vtx2xyz[vtxs[0]],
            &vtx2xyz[vtxs[1]],
            &vtx2xyz[vtxs[2]],
            &vtx2xyz[vtxs[3]],
        ),
        n => panic!("polygon with {n} vertices is not supported"),
    }
}

/// Interpolate vertex attributes using the face IDs and local coordinates returned by
/// [`find_nearest_bruteforce`] or [`find_nearest_with_bvh`].
///
/// Each vertex and query has `num_value_dim` consecutive components. Triangle weights
/// are barycentric and quad weights are bilinear. Missing faces give a zero row.
pub fn interpolate_values_at_points<Index>(
    elem2idx_offset: &[Index],
    idx2vtx: &[Index],
    vtx2value: &[f32],
    wtx2elem: &[Index],
    wtx2uv: &[[f32; 2]],
    num_value_dim: usize,
    wtx2value: &mut [f32],
) where
    Index: num_traits::PrimInt + num_traits::AsPrimitive<usize>,
{
    assert_eq!(wtx2uv.len(), wtx2elem.len());
    assert_eq!(wtx2value.len(), wtx2elem.len() * num_value_dim);
    if num_value_dim == 0 {
        return;
    }
    let num_vtx = vtx2value.len() / num_value_dim;
    for ((&elem, &[u, v]), out) in wtx2elem
        .iter()
        .zip(wtx2uv)
        .zip(wtx2value.chunks_exact_mut(num_value_dim))
    {
        out.fill(0.);
        let i_elem = elem.as_();
        if elem == Index::max_value() || i_elem >= elem2idx_offset.len().saturating_sub(1) {
            continue;
        }
        let begin = elem2idx_offset[i_elem].as_();
        let end = elem2idx_offset[i_elem + 1].as_();
        let Some(vertices) = idx2vtx.get(begin..end) else {
            continue;
        };
        let weights = match vertices.len() {
            3 => [1. - u - v, u, v, 0.],
            4 => [(1. - u) * (1. - v), u * (1. - v), u * v, (1. - u) * v],
            _ => continue,
        };
        if vertices.iter().any(|&i| i.as_() >= num_vtx) {
            continue;
        }
        for (&vertex, weight) in vertices.iter().zip(weights) {
            let start = vertex.as_() * num_value_dim;
            for (dst, &value) in out.iter_mut().zip(&vtx2value[start..]) {
                *dst += weight * value;
            }
        }
    }
}

/// Nearest position on the element `i_elem` to the point `q` and its local parameter `(u, v)`
fn nearest_on_elem(
    elem2idx_offset: &[usize],
    idx2vtx: &[usize],
    vtx2xyz: &[[f32; 3]],
    i_elem: usize,
    q: &[f32; 3],
) -> ([f32; 3], [f32; 2]) {
    let vtxs = &idx2vtx[elem2idx_offset[i_elem]..elem2idx_offset[i_elem + 1]];
    match vtxs.len() {
        3 => {
            let (pos, r0, r1) = del_geo_core::tri3::nearest_to_point3(
                &vtx2xyz[vtxs[0]],
                &vtx2xyz[vtxs[1]],
                &vtx2xyz[vtxs[2]],
                q,
            );
            // (r0, r1) are the barycentric weights of p0 and p1
            (pos, [r1, 1. - r0 - r1])
        }
        4 => {
            use del_geo_core::vec3;
            let (pos, u, v) = del_geo_core::quad3::nearest_to_origin(
                &vec3::sub(&vtx2xyz[vtxs[0]], q),
                &vec3::sub(&vtx2xyz[vtxs[1]], q),
                &vec3::sub(&vtx2xyz[vtxs[2]], q),
                &vec3::sub(&vtx2xyz[vtxs[3]], q),
            );
            (vec3::add(&pos, q), [u.clamp(0., 1.), v.clamp(0., 1.)])
        }
        n => panic!("polygon with {n} vertices is not supported"),
    }
}

/// Return the nearest element index and its local parameter `(u, v)` for each query point in `wtx2xyz`.
///
/// * triangle `(p0, p1, p2)`: `p = (1 - u - v) p0 + u p1 + v p2`
/// * quad `(p0, p1, p2, p3)`: bilinear, `p = (1-u)(1-v) p0 + u(1-v) p1 + u v p2 + (1-u) v p3`
///
/// Brute force over all the elements, `O(num_elem * num_wtx)`.
/// The element index is `usize::MAX` if the mesh has no element.
pub fn find_nearest_bruteforce(
    elem2idx_offset: &[usize],
    idx2vtx: &[usize],
    vtx2xyz: &[[f32; 3]],
    wtx2xyz: &[[f32; 3]],
) -> (Vec<usize>, Vec<[f32; 2]>) {
    let num_elem = elem2idx_offset.len() - 1;
    let nearest_one = |q: &[f32; 3]| {
        let mut i_elem_min = usize::MAX;
        let mut uv_min = [0f32; 2];
        let mut dist_min = f32::MAX;
        for i_elem in 0..num_elem {
            let (pos, uv) = nearest_on_elem(elem2idx_offset, idx2vtx, vtx2xyz, i_elem, q);
            let dist = del_geo_core::edge3::length(&pos, q);
            if dist < dist_min {
                dist_min = dist;
                i_elem_min = i_elem;
                uv_min = uv;
            }
        }
        (i_elem_min, uv_min)
    };
    use rayon::prelude::*;
    wtx2xyz.par_iter().map(nearest_one).unzip()
}

/// BVH accelerated version of [`find_nearest_bruteforce`] (branch and bound).
///
/// * `node2elem_btree` - BVH over the elements with the root at 0 (`[parent, child0, child1]`,
///   leaf if `child1 == Index::max_value()` and then `child0` is the element index)
/// * `node2aabb` - AABB of each BVH node, `[x_min, y_min, z_min, x_max, y_max, z_max]`
///
/// A node is skipped if its AABB is farther than the nearest element found so far,
/// and the nearer child is visited first.
pub fn find_nearest_with_bvh<Index>(
    elem2idx_offset: &[usize],
    idx2vtx: &[usize],
    vtx2xyz: &[[f32; 3]],
    wtx2xyz: &[[f32; 3]],
    node2elem_btree: &[[Index; 3]],
    node2aabb: &[[f32; 6]],
) -> (Vec<usize>, Vec<[f32; 2]>)
where
    Index: num_traits::PrimInt + num_traits::AsPrimitive<usize> + Sync,
{
    assert_eq!(node2elem_btree.len(), node2aabb.len());
    // The quad solver allows u and v up to 1e-4 beyond [0, 1]. Account for
    // extrapolation in both directions and for floating-point roundoff.
    fn box_distance(aabb: &[f32; 6], q: &[f32; 3]) -> f32 {
        let delta = std::array::from_fn(|k| {
            let (lo, hi) = (aabb[k], aabb[k + 3]);
            let scale = lo.abs().max(hi.abs()).max(q[k].abs());
            let pad = 2.01e-4 * (hi - lo) + 8. * f32::EPSILON * scale;
            ((lo - q[k]).max(q[k] - hi) - pad).max(0.)
        });
        del_geo_core::vec3::norm(&delta)
    }
    let nearest_one = |q: &[f32; 3]| {
        let mut i_elem_min = usize::MAX;
        let mut uv_min = [0f32; 2];
        let mut dist_min = f32::MAX;
        if node2elem_btree.is_empty() {
            return (i_elem_min, uv_min);
        }
        let mut stack = vec![(0usize, 0.)];
        while let Some((i_node, lower_bound)) = stack.pop() {
            if lower_bound > dist_min {
                continue;
            }
            let [_, child0, child1] = node2elem_btree[i_node];
            if child1 == Index::max_value() {
                // leaf
                let i_elem: usize = child0.as_();
                let (pos, uv) = nearest_on_elem(elem2idx_offset, idx2vtx, vtx2xyz, i_elem, q);
                let dist = del_geo_core::edge3::length(&pos, q);
                if dist < dist_min || (dist == dist_min && i_elem < i_elem_min) {
                    dist_min = dist;
                    i_elem_min = i_elem;
                    uv_min = uv;
                }
                continue;
            }
            let (i0, i1): (usize, usize) = (child0.as_(), child1.as_());
            let mut children = [
                (i0, box_distance(&node2aabb[i0], q)),
                (i1, box_distance(&node2aabb[i1], q)),
            ];
            // Push the farther child first and recheck its bound on return.
            if children[0].1 < children[1].1 {
                children.swap(0, 1);
            }
            for child in children {
                if child.1 <= dist_min {
                    stack.push(child);
                }
            }
        }
        (i_elem_min, uv_min)
    };
    use rayon::prelude::*;
    wtx2xyz.par_iter().map(nearest_one).unzip()
}

#[test]
fn test_find_nearest_bruteforce() {
    // surface of the unit cube: five quads and one face split into two triangles
    let vtx2xyz: Vec<[f32; 3]> = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [1., 0., 1.],
        [1., 1., 1.],
        [0., 1., 1.],
    ];
    let elem2vtx: Vec<Vec<usize>> = vec![
        vec![0, 3, 2, 1],
        vec![0, 1, 5, 4],
        vec![1, 2, 6, 5],
        vec![2, 3, 7, 6],
        vec![3, 0, 4, 7],
        vec![4, 5, 6],
        vec![4, 6, 7],
    ];
    let elem2idx_offset: Vec<usize> = std::iter::once(0)
        .chain(elem2vtx.iter().scan(0, |s, e| {
            *s += e.len();
            Some(*s)
        }))
        .collect();
    let idx2vtx: Vec<usize> = elem2vtx.concat();
    // points outside the cube: the nearest point on its surface is the clamped point
    let wtx2xyz: Vec<[f32; 3]> = {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        (0..1000)
            .map(|_| std::array::from_fn(|_| rng.random::<f32>() * 3. - 1.))
            .filter(|p: &[f32; 3]| p.iter().any(|&x| !(0. ..=1.).contains(&x)))
            .collect()
    };
    let (wtx2elem, wtx2uv) =
        find_nearest_bruteforce(&elem2idx_offset, &idx2vtx, &vtx2xyz, &wtx2xyz);
    let mut interpolated = vec![[f32::NAN; 3]; wtx2xyz.len()];
    interpolate_values_at_points(
        &elem2idx_offset,
        &idx2vtx,
        vtx2xyz.as_flattened(),
        &wtx2elem,
        &wtx2uv,
        3,
        interpolated.as_flattened_mut(),
    );
    for i_wtx in 0..wtx2xyz.len() {
        let p = &wtx2xyz[i_wtx];
        let uv = &wtx2uv[i_wtx];
        assert!((0. ..=1.).contains(&uv[0]) && (0. ..=1.).contains(&uv[1]));
        let pos = position_on_elem(&elem2idx_offset, &idx2vtx, &vtx2xyz, wtx2elem[i_wtx], uv);
        assert!(del_geo_core::edge3::length(&pos, &interpolated[i_wtx]) < 1.0e-6);
        let expected = p.map(|x| x.clamp(0., 1.));
        let err = del_geo_core::edge3::length(&pos, &expected);
        assert!(err < 1.0e-5, "{p:?} {pos:?} {expected:?}");
    }
}

#[test]
fn test_find_nearest_with_bvh() {
    // bumpy height-field grid; every third cell is split into two triangles
    let n = 16;
    let vtx2xyz: Vec<[f32; 3]> = (0..(n + 1) * (n + 1))
        .map(|i| {
            let (x, y) = (
                (i % (n + 1)) as f32 / n as f32,
                (i / (n + 1)) as f32 / n as f32,
            );
            [x, y, 0.2 * (6. * x).sin() * (5. * y).cos()]
        })
        .collect();
    let mut elem2idx_offset = vec![0usize];
    let mut idx2vtx = Vec::<usize>::new();
    for iy in 0..n {
        for ix in 0..n {
            let v = |jx: usize, jy: usize| jy * (n + 1) + jx;
            let quad = [v(ix, iy), v(ix + 1, iy), v(ix + 1, iy + 1), v(ix, iy + 1)];
            let polys: Vec<Vec<usize>> = if (ix + iy) % 3 == 0 {
                vec![
                    vec![quad[0], quad[1], quad[2]],
                    vec![quad[0], quad[2], quad[3]],
                ]
            } else {
                vec![quad.to_vec()]
            };
            for poly in polys {
                idx2vtx.extend(poly);
                elem2idx_offset.push(idx2vtx.len());
            }
        }
    }
    let elem2center =
        crate::elem2center::from_polygon_mesh_as_points(&elem2idx_offset, &idx2vtx, &vtx2xyz);
    let node2elem_btree = crate::bvhnodes_morton::from_vtx2xyz::<u32, 3>(&elem2center);
    let node2aabb = crate::bvhnode2aabb3::from_polygon_polyhedron_mesh_with_bvh(
        0,
        &node2elem_btree,
        &elem2idx_offset
            .iter()
            .map(|&i| i as u32)
            .collect::<Vec<u32>>(),
        &idx2vtx.iter().map(|&i| i as u32).collect::<Vec<u32>>(),
        &vtx2xyz,
    );
    let wtx2xyz: Vec<[f32; 3]> = {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        (0..1000)
            .map(|_| std::array::from_fn(|_| rng.random::<f32>() * 2. - 0.5))
            .collect()
    };
    let (wtx2elem0, wtx2uv0) =
        find_nearest_bruteforce(&elem2idx_offset, &idx2vtx, &vtx2xyz, &wtx2xyz);
    let (wtx2elem1, wtx2uv1) = find_nearest_with_bvh(
        &elem2idx_offset,
        &idx2vtx,
        &vtx2xyz,
        &wtx2xyz,
        &node2elem_btree,
        &node2aabb,
    );
    assert_eq!(wtx2elem1, wtx2elem0);
    assert_eq!(wtx2uv1, wtx2uv0);
}
