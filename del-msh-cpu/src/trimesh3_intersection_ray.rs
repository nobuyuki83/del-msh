//! Ray and line intersections with 3D triangle meshes.

use crate::trimesh::PointOnTriMesh;
use num_traits::{AsPrimitive, PrimInt};

/// Find all the intersections between a ray and a triangle mesh by testing all the triangles
///
/// For a mesh with BVH, use [`crate::trimesh3_intersection_ray::intersections_ray`].
///
/// # Return
/// list of `(t, i_tri)` in the order of triangles, where the position is `ray_org + t * ray_dir`
pub fn intersections_ray_bruteforce<T>(
    ray_org: &[T; 3],
    ray_dir: &[T; 3],
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[T; 3]],
) -> Vec<(T, usize)>
where
    T: num_traits::Float,
{
    (0..tri2vtx.len())
        .filter_map(|i_tri| {
            crate::trimesh3::to_tri3(tri2vtx, vtx2xyz, i_tri)
                .intersection_against_ray(ray_org, ray_dir)
                .map(|(t, _)| (t, i_tri))
        })
        .collect()
}

pub fn first_intersection_ray_bruteforce<Index, Real>(
    ray_org: &[Real; 3],
    ray_dir: &[Real; 3],
    tri2vtx: &[[Index; 3]],
    vtx2xyz: &[[Real; 3]],
) -> Option<(Real, Index)>
where
    Index: num_traits::PrimInt + num_traits::AsPrimitive<usize>,
    usize: num_traits::AsPrimitive<Index>,
    Real: num_traits::Float,
{
    use num_traits::AsPrimitive;
    let mut hit_pos = Vec::<(Real, Index)>::new();
    for i_tri in 0..tri2vtx.len() {
        let Some((t, _bc)) = crate::trimesh3::to_tri3(tri2vtx, vtx2xyz, i_tri)
            .intersection_against_ray(ray_org, ray_dir)
        else {
            continue;
        };
        hit_pos.push((t, i_tri.as_()));
    }
    if hit_pos.is_empty() {
        return None;
    }
    hit_pos.sort_by(|a, b| a.partial_cmp(b).unwrap());
    /*
            //let t = hit_pos[0].0;
    let a = [
        t * ray_dir[0] + ray_org[0],
        t * ray_dir[1] + ray_org[1],
        t * ray_dir[2] + ray_org[2],
    ];
     */
    Some(hit_pos[0])
}

/// Find the intersection between a ray and a triangle mesh that is the closest to `target`
///
/// # Return
/// `(t, i_tri)` where the position is `ray_org + t * ray_dir`
pub fn intersection_ray_closest_to_point<T>(
    ray_org: &[T; 3],
    ray_dir: &[T; 3],
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[T; 3]],
    target: &[T; 3],
) -> Option<(T, usize)>
where
    T: num_traits::Float,
{
    use del_geo_core::vec3::Vec3;
    let squared_distance =
        |t: T| -> T { ray_org.add(&ray_dir.scale(t)).sub(target).squared_norm() };
    intersections_ray_bruteforce(ray_org, ray_dir, tri2vtx, vtx2xyz)
        .into_iter()
        .min_by(|a, b| {
            squared_distance(a.0)
                .partial_cmp(&squared_distance(b.0))
                .unwrap()
        })
}

pub struct TriMesh3WithBvhRef<'a, Index> {
    pub tri2vtx: &'a [[Index; 3]],
    pub vtx2xyz: &'a [[f32; 3]],
    pub node2tri_btree: &'a [[Index; 3]],
    pub node2aabb: &'a [[f32; 6]],
}

pub fn intersections_ray<Index>(
    hits: &mut Vec<(f32, usize)>,
    ray_org: &[f32; 3],
    ray_dir: &[f32; 3],
    trimesh3: &TriMesh3WithBvhRef<Index>,
    i_node: usize,
) where
    Index: PrimInt + AsPrimitive<usize>,
{
    if del_geo_core::aabb3::from_aabbs(trimesh3.node2aabb.as_flattened(), i_node)
        .intersections_against_ray(ray_org, ray_dir)
        .is_none()
    {
        return;
    }
    assert_eq!(trimesh3.node2tri_btree.len(), trimesh3.node2aabb.len());
    if trimesh3.node2tri_btree[i_node][2] == Index::max_value() {
        // leaf node
        let i_tri: usize = trimesh3.node2tri_btree[i_node][1].as_();
        let Some((t, _bc)) = crate::trimesh3::to_tri3(trimesh3.tri2vtx, trimesh3.vtx2xyz, i_tri)
            .intersection_against_ray(ray_org, ray_dir)
        else {
            return;
        };
        hits.push((t, i_tri));
        return;
    }
    intersections_ray(
        hits,
        ray_org,
        ray_dir,
        trimesh3,
        trimesh3.node2tri_btree[i_node][1].as_(),
    );
    intersections_ray(
        hits,
        ray_org,
        ray_dir,
        trimesh3,
        trimesh3.node2tri_btree[i_node][2].as_(),
    );
}

/// Find a triangle intersecting a line by walking on the mesh from `i_tri_start`
///
/// This is fast if `i_tri_start` is near the intersection (e.g., the triangle picked in the
/// previous frame). The line is infinite in both directions, and the intersection is not
/// necessarily the nearest to `line_org`.
///
/// # Return
/// `(i_tri, position, barycentric coordinates)`.
/// `None` if the walk reaches the boundary or does not arrive after 50 triangles
pub fn pick_triangle_by_walking<T>(
    line_org: &[T; 3],
    line_dir: &[T; 3],
    i_tri_start: usize,
    tri2vtx: &[[usize; 3]],
    tri2tri: &[[usize; 3]],
    vtx2xyz: &[[T; 3]],
) -> Option<(usize, [T; 3], [T; 3])>
where
    T: num_traits::Float,
{
    let mut i_tri = i_tri_start;
    for _ in 0..50 {
        if i_tri == usize::MAX {
            return None;
        }
        let [i0, i1, i2] = tri2vtx[i_tri];
        let (pos, r) = del_geo_core::tri3::intersection_plane_of_tri3_against_line(
            &vtx2xyz[i0],
            &vtx2xyz[i1],
            &vtx2xyz[i2],
            line_org,
            line_dir,
        );
        if r.iter().all(|&r| r > T::zero()) {
            return Some((i_tri, pos, r));
        }
        // go across the edge opposite to the node with the smallest coordinate
        let i_edge = if r[0] < r[1] && r[0] < r[2] {
            0
        } else if r[1] < r[0] && r[1] < r[2] {
            1
        } else {
            2
        };
        i_tri = tri2tri[i_tri][i_edge];
    }
    None
}

pub fn intersections_line<Index>(
    hits: &mut Vec<(f32, usize)>,
    line_org: &[f32; 3],
    line_dir: &[f32; 3],
    trimesh3: &TriMesh3WithBvhRef<Index>,
    i_node: usize,
) where
    Index: PrimInt + AsPrimitive<usize>,
{
    if del_geo_core::aabb3::from_aabbs(trimesh3.node2aabb.as_flattened(), i_node)
        .intersections_against_line(line_org, line_dir)
        .is_none()
    {
        return;
    }
    assert_eq!(trimesh3.node2tri_btree.len(), trimesh3.node2aabb.len());
    if trimesh3.node2tri_btree[i_node][2] == Index::max_value() {
        // leaf node
        let i_tri: usize = trimesh3.node2tri_btree[i_node][1].as_();
        let Some((t, _bc)) = crate::trimesh3::to_tri3(trimesh3.tri2vtx, trimesh3.vtx2xyz, i_tri)
            .intersection_against_line(line_org, line_dir)
        else {
            return;
        };
        hits.push((t, i_tri));
        return;
    }
    crate::trimesh3_intersection_ray::intersections_line(
        hits,
        line_org,
        line_dir,
        trimesh3,
        trimesh3.node2tri_btree[i_node][1].as_(),
    );
    crate::trimesh3_intersection_ray::intersections_line(
        hits,
        line_org,
        line_dir,
        trimesh3,
        trimesh3.node2tri_btree[i_node][2].as_(),
    );
}

/// Returns the nearest hit `(t, point)` with `t < dis`, where the hit position
/// is `ray_org + t * ray_dir`.
pub fn first_intersection_ray<Index>(
    ray_org: &[f32; 3],
    ray_dir: &[f32; 3],
    trimesh3: &TriMesh3WithBvhRef<Index>,
    i_node: usize,
    dis: f32,
) -> Option<(f32, PointOnTriMesh<f32>)>
where
    Index: PrimInt + AsPrimitive<usize>,
{
    assert_eq!(
        trimesh3.node2tri_btree.len(),
        trimesh3.tri2vtx.len() * 2 - 1
    );
    assert_eq!(trimesh3.node2tri_btree.len(), trimesh3.node2aabb.len());
    // culling the branch
    del_geo_core::aabb3::from_aabbs(trimesh3.node2aabb.as_flattened(), i_node)
        .intersections_against_ray(ray_org, ray_dir)?;
    if trimesh3.node2tri_btree[i_node][2] == Index::max_value() {
        // leaf node
        let i_tri: usize = trimesh3.node2tri_btree[i_node][1].as_();
        return crate::trimesh3::to_tri3(trimesh3.tri2vtx, trimesh3.vtx2xyz, i_tri)
            .intersection_against_ray(ray_org, ray_dir)
            .filter(|(t, _bc)| *t < dis)
            .map(|(t, bc)| (t, PointOnTriMesh { i_tri, bc }));
    }

    // near branch is checked first. Check which branch (left or right) is near
    let near_is_left = {
        let t_aabb_left = del_geo_core::aabb3::from_aabbs(
            trimesh3.node2aabb.as_flattened(),
            trimesh3.node2tri_btree[i_node][1].as_(),
        )
        .intersections_against_ray(ray_org, ray_dir);
        let t_aabb_right = del_geo_core::aabb3::from_aabbs(
            trimesh3.node2aabb.as_flattened(),
            trimesh3.node2tri_btree[i_node][2].as_(),
        )
        .intersections_against_ray(ray_org, ray_dir);
        match (t_aabb_left, t_aabb_right) {
            (Some(tl), Some(tr)) => tl < tr,
            (None, None) => {
                return None;
            }
            (Some(_), None) => true,
            (None, Some(_)) => false,
        }
    };

    // check near branch
    let res_near = {
        let i_child_near: usize = if near_is_left {
            trimesh3.node2tri_btree[i_node][1].as_()
        } else {
            trimesh3.node2tri_btree[i_node][2].as_()
        };
        first_intersection_ray(ray_org, ray_dir, trimesh3, i_child_near, dis)
    };

    if let Some((t_near, _)) = res_near {
        // if there is a hit branch in the left
        let i_node_far: usize = if near_is_left {
            trimesh3.node2tri_btree[i_node][2].as_()
        } else {
            trimesh3.node2tri_btree[i_node][1].as_()
        };
        let aabb_far = &trimesh3.node2aabb[i_node_far];
        // the intersection point is closer than another bvhnode
        if let Some((t_aabb_far, _)) =
            del_geo_core::aabb::intersections_against_ray(aabb_far, ray_org, ray_dir)
        {
            if t_aabb_far > t_near {
                // the ray hit the far branch, but it is farther than the current nearest
                return res_near;
            }
        } else {
            // the ray does not hit the far-branch.
            return res_near;
        }
    }

    let res_far = {
        let i_child_far: usize = if near_is_left {
            trimesh3.node2tri_btree[i_node][2].as_()
        } else {
            trimesh3.node2tri_btree[i_node][1].as_()
        };
        first_intersection_ray(ray_org, ray_dir, trimesh3, i_child_far, dis)
    };

    match (res_near, res_far) {
        (Some(near), Some(far)) => Some(if near.0 < far.0 { near } else { far }),
        (near, far) => near.or(far),
    }
}

/*
/// check if a point alone ray_dir is closer than an aabb
fn is_point_closer(aabb: &[f32; 6], ray_dir: &[f32; 3], t: f32) -> bool {
    // closest projection of aabb along ray
    let mut proj_aabb = 0.;
    for i_dim in 0..3 {
        if ray_dir[i_dim].abs() == 0. {
            continue;
        }

        if ray_dir[i_dim] > 0. {
            // min project
            proj_aabb += aabb[i_dim] * ray_dir[i_dim];
        } else {
            // max project
            proj_aabb += aabb[i_dim + 3] * ray_dir[i_dim];
        }
    }

    let sqlen = del_geo_core::vec3::dot(ray_dir, ray_dir);
    t * sqlen < proj_aabb
}
 */

#[test]
fn test_pick() {
    use crate::trimesh_topology::tri2tri_and_vtx2tri;
    use del_geo_core::vec3::Vec3;
    let (tri2vtx, vtx2xyz) = crate::trimesh3_primitive::geodesic_polyhedron(1f64, 3);
    let (tri2tri, _) = tri2tri_and_vtx2tri(&tri2vtx, vtx2xyz.len());
    let (org, dir) = ([0.11, 0.23, 3.], [0., 0., -0.5]);
    let hits = intersections_ray_bruteforce(&org, &dir, &tri2vtx, &vtx2xyz);
    assert_eq!(hits.len(), 2); // front and back
    let closest = |target: [f64; 3]| {
        let hit = intersection_ray_closest_to_point(&org, &dir, &tri2vtx, &vtx2xyz, &target);
        hit.unwrap()
    };
    let (t_front, i_tri_front) = closest([0., 0., 2.]);
    let (t_back, _) = closest([0., 0., -2.]);
    assert!(t_front < t_back);
    // the rays going away
    assert!(intersections_ray_bruteforce(&org, &[0., 0., 1.], &tri2vtx, &vtx2xyz).is_empty());
    // walk from a triangle near the top of the sphere
    let i_tri_start = (0..tri2vtx.len())
        .find(|&i_tri| tri2vtx[i_tri].iter().all(|&i| vtx2xyz[i][2] > 0.8))
        .unwrap();
    let (i_tri, pos, r) =
        pick_triangle_by_walking(&org, &dir, i_tri_start, &tri2vtx, &tri2tri, &vtx2xyz).unwrap();
    assert_eq!(i_tri, i_tri_front);
    assert!(pos.sub(&org.add(&dir.scale(t_front))).norm() < 1.0e-10);
    assert!((r[0] + r[1] + r[2] - 1.).abs() < 1.0e-10);
}

#[test]
fn test_first_intersection_ray() {
    let trimesh3 = crate::trimesh3_primitive::sphere_yup::<usize, f32>(1.0, 128, 128);
    let node2tri_btree =
        crate::bvhnodes_morton::from_triangle_mesh(&trimesh3.tri2vtx, &trimesh3.vtx2xyz);
    let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh(
        0,
        &node2tri_btree,
        &trimesh3.tri2vtx,
        &trimesh3.vtx2xyz,
        None,
    );
    use rand::RngExt;
    use rand::SeedableRng;
    let mut reng = rand_chacha::ChaChaRng::seed_from_u64(0u64);
    for _iter in 0..1000 {
        let x = reng.random::<f32>() * 2.0 - 1.;
        let y = reng.random::<f32>() * 2.0 - 1.;
        let ray_dir = [0., 0., -1.];
        let ray_org = [x, y, 1.];
        let res_first = first_intersection_ray(
            &ray_org,
            &ray_dir,
            &TriMesh3WithBvhRef {
                tri2vtx: &trimesh3.tri2vtx,
                vtx2xyz: &trimesh3.vtx2xyz,
                node2tri_btree: &node2tri_btree,
                node2aabb: &node2aabb,
            },
            0,
            f32::INFINITY,
        );
        if let Some((t, point)) = res_first {
            let p = [
                ray_org[0] + t * ray_dir[0],
                ray_org[1] + t * ray_dir[1],
                ray_org[2] + t * ray_dir[2],
            ];
            assert!(del_geo_core::vec3::norm(&p) < 1.0);
            let hit = point.position(&trimesh3.tri2vtx, &trimesh3.vtx2xyz);
            assert!(del_geo_core::vec3::distance(&p, &hit) < 1.0e-5);
        }
        {
            // intersection all
            let mut hits = Vec::<(f32, usize)>::new();
            intersections_ray::<usize>(
                &mut hits,
                &ray_org,
                &ray_dir,
                &TriMesh3WithBvhRef {
                    tri2vtx: &trimesh3.tri2vtx,
                    vtx2xyz: &trimesh3.vtx2xyz,
                    node2tri_btree: &node2tri_btree,
                    node2aabb: &node2aabb,
                },
                0,
            );
            if let Some((t_first, _)) = res_first {
                assert_eq!(hits.len(), 2);
                assert!(hits[0].0 == t_first || hits[1].0 == t_first);
            } else {
                assert!(hits.is_empty());
            }
        }
    }
}
