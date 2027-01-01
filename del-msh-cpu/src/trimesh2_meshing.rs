//! 2D triangle mesh with dynamic topology change for meshing, re-meshing

use num_traits::AsPrimitive;

/// make a large triangle that surrounds input 2d points
///
/// # Returns
/// * `tri2vtx` -
/// * `tri2tri` - index of adjacent triangle for each triangle edge
/// * `vtx2tri` -
pub fn make_super_triangle<T>(
    vtx2xy: &mut Vec<[T; 2]>,
    min_xy: &[T; 2],
    max_xy: &[T; 2],
) -> (Vec<[usize; 3]>, Vec<[usize; 3]>, Vec<usize>)
where
    T: num_traits::Float,
{
    let one = T::one();
    let two = one + one;
    let three = two + one;
    let four = two + two;
    let six = three + three;
    let half = one / two;
    // super triangle
    let mut vtx2tri = vec![usize::MAX; vtx2xy.len()];
    //
    assert_eq!(vtx2tri.len(), vtx2xy.len());
    let (max_len, center) = {
        let size_xy = [max_xy[0] - min_xy[0], max_xy[1] - min_xy[1]];
        let max_len = if size_xy[0] > size_xy[1] {
            size_xy[0]
        } else {
            size_xy[1]
        };
        (
            max_len,
            [
                (min_xy[0] + max_xy[0]) * half,
                (min_xy[1] + max_xy[1]) * half,
            ],
        )
    };
    let tri_len: T = max_len * four;
    let tmp_len: T = tri_len * three.sqrt() / six;
    let npo = vtx2xy.len();
    //
    vtx2xy.resize(npo + 3, [T::zero(); 2]);
    vtx2xy[npo] = [center[0], center[1] + two * tmp_len];
    vtx2xy[npo + 1] = [center[0] - half * tri_len, center[1] - tmp_len];
    vtx2xy[npo + 2] = [center[0] + half * tri_len, center[1] - tmp_len];
    //
    vtx2tri.resize(npo + 3, 0);
    //
    let tri2vtx: Vec<[usize; 3]> = vec![[npo, npo + 1, npo + 2]];
    let tri2tri = vec![[usize::MAX; 3]];
    (tri2vtx, tri2tri, vtx2tri)
}

fn to_f64<T: num_traits::Float>(p: &[T; 2]) -> [f64; 2] {
    p.map(|v| v.to_f64().unwrap())
}

/// Signed area evaluated in `f64`, so that its sign is reliable for `f32` coordinates
fn area_f64<T: num_traits::Float>(p0: &[T; 2], p1: &[T; 2], p2: &[T; 2]) -> f64 {
    del_geo_core::tri2::area(&to_f64(p0), &to_f64(p1), &to_f64(p2))
}

pub fn add_points_to_mesh<T>(
    tri2vtx: &mut Vec<[usize; 3]>,
    tri2tri: &mut Vec<[usize; 3]>,
    vtx2tri: &mut [usize],
    vtx2xy: &[[T; 2]],
    i_vtx: usize,
) where
    T: num_traits::Float + Copy + std::fmt::Debug + 'static + std::fmt::Display,
    f64: AsPrimitive<T>,
{
    assert_eq!(vtx2xy.len(), vtx2tri.len());
    if vtx2tri[i_vtx] != usize::MAX {
        return;
    } // already added
    let po_add = vtx2xy[i_vtx];
    for i_tri in 0..tri2vtx.len() {
        let [p0, p1, p2] = tri2vtx[i_tri].map(|i| &vtx2xy[i]);
        let areas = [
            area_f64(&po_add, p1, p2),
            area_f64(&po_add, p2, p0),
            area_f64(&po_add, p0, p1),
        ];
        let area_sum: f64 = areas[0] + areas[1] + areas[2];
        assert!(area_sum > 0., "area_sum={area_sum}");
        let (&area_min, iedge) = areas
            .iter()
            .zip(0..)
            .min_by(|a, b| a.0.partial_cmp(b.0).expect("NaN area"))
            .unwrap();
        // dbg!(area_sum, areas, area_min, iedge);
        if area_min <= -area_sum * 1.0e-12 {
            continue;
        } // the point is out of the triangle
          // Only a point really on the edge may split the adjacent triangle too. A looser
          // tolerance can invert the triangles made there.
        if area_min > area_sum * 1.0e-12 {
            crate::trimesh_topology::insert_a_point_inside_an_element(
                i_vtx, i_tri, tri2vtx, tri2tri, vtx2tri,
            );
        } else {
            crate::trimesh_topology::insert_point_on_elem_edge(
                i_vtx, i_tri, iedge, tri2vtx, tri2tri, vtx2tri,
            );
        }
        return;
    }
    panic!();
}

pub fn should_flip<T>(
    i_tri0: usize,
    i_node0: usize,
    tri2vtx: &[[usize; 3]],
    tri2tri: &[[usize; 3]],
    vtx2xy: &[[T; 2]],
) -> bool
where
    T: num_traits::Float + std::fmt::Display + std::fmt::Debug,
{
    if tri2tri[i_tri0][i_node0] >= tri2vtx.len() {
        return false;
    } // there is adjacent triangle
    let j_tri0 = tri2tri[i_tri0][i_node0];
    let j_node0 = crate::trimesh_topology::find_adjacent_edge_index(
        &tri2vtx[i_tri0],
        &tri2tri[i_tri0],
        i_node0,
        tri2vtx,
    );
    assert_eq!(tri2tri[j_tri0][j_node0], i_tri0);
    let pj0 = to_f64(&vtx2xy[tri2vtx[j_tri0][j_node0]]);
    let pi0 = to_f64(&vtx2xy[tri2vtx[i_tri0][i_node0]]);
    let pi1 = to_f64(&vtx2xy[tri2vtx[i_tri0][(i_node0 + 1) % 3]]);
    let pi2 = to_f64(&vtx2xy[tri2vtx[i_tri0][(i_node0 + 2) % 3]]);
    let a_i0_i1_i2 = del_geo_core::tri2::area(&pi0, &pi1, &pi2);
    let a_j0_i2_i1 = del_geo_core::tri2::area(&pj0, &pi2, &pi1);
    assert!(a_i0_i1_i2 > 0., "{a_i0_i1_i2} {a_j0_i2_i1}");
    assert!(a_j0_i2_i1 > 0., "{a_i0_i1_i2} {a_j0_i2_i1}");
    let eps = T::epsilon().to_f64().unwrap();
    let area_diamond = a_i0_i1_i2 + a_j0_i2_i1;
    let a_i0_i1_j0 = del_geo_core::tri2::area(&pi0, &pi1, &pj0);
    let a_i0_j0_i2 = del_geo_core::tri2::area(&pi0, &pj0, &pi2);
    if a_i0_i1_j0 < area_diamond * eps {
        return false;
    }
    if a_i0_j0_i2 < area_diamond * eps {
        return false;
    }
    let cc = del_geo_core::tri2::circumcenter(&pi0, &pi1, &pi2);
    let rad = del_geo_core::edge2::squared_length(&cc, &pi0);
    let dist = del_geo_core::edge2::squared_length(&cc, &pj0);
    dist < rad
}

pub fn delaunay_around_point<T>(
    i_vtx0: usize,
    tri2vtx: &mut [[usize; 3]],
    tri2tri: &mut [[usize; 3]],
    vtx2tri: &mut [usize],
    vtx2xy: &[[T; 2]],
) where
    T: num_traits::Float + std::fmt::Debug + std::fmt::Display,
{
    assert_eq!(vtx2xy.len(), vtx2tri.len());
    assert!(i_vtx0 < vtx2tri.len());
    if vtx2tri[i_vtx0] == usize::MAX {
        return;
    }

    let mut i_tri0 = vtx2tri[i_vtx0];
    let mut i_node0 = crate::trimesh_topology::find_node(i_vtx0, tri2vtx.as_flattened(), i_tri0);
    assert_eq!(i_vtx0, tri2vtx[i_tri0][i_node0]);

    // ---------------------------
    // go counter-clock-wise
    let mut flag_is_wall = false;
    loop {
        assert_eq!(tri2vtx[i_tri0][i_node0], i_vtx0);
        if should_flip(i_tri0, i_node0, tri2vtx, tri2tri, vtx2xy) {
            // there is adjacent triangle
            crate::trimesh_topology::flip_edge(i_tri0, i_node0, tri2vtx, tri2tri, vtx2tri); // this edge is not on the edge and should be successful
            i_node0 = 2;
            assert_eq!(tri2vtx[i_tri0][i_node0], i_vtx0); // this is the rule from FlipEdge function
            continue; // need to check the flipped element
        }
        if !crate::trimesh_topology::move_ccw(
            &mut i_tri0,
            &mut i_node0,
            usize::MAX,
            tri2vtx,
            tri2tri,
        ) {
            flag_is_wall = true;
            break;
        }
        if i_tri0 == vtx2tri[i_vtx0] {
            break;
        }
    }
    if !flag_is_wall {
        return;
    }

    // ----------------------------
    // go clock-wise
    loop {
        assert_eq!(tri2vtx[i_tri0][i_node0], i_vtx0);
        if should_flip(i_tri0, i_node0, tri2vtx, tri2tri, vtx2xy) {
            let j_tri0 = tri2tri[i_tri0][i_node0];
            crate::trimesh_topology::flip_edge(i_tri0, i_node0, tri2vtx, tri2tri, vtx2tri);
            i_tri0 = j_tri0;
            i_node0 = 1;
            assert_eq!(tri2vtx[i_tri0][i_node0], i_vtx0);
            continue;
        }
        if !crate::trimesh_topology::move_cw(
            &mut i_tri0,
            &mut i_node0,
            usize::MAX,
            tri2vtx,
            tri2tri,
        ) {
            return;
        }
    }
}

/// Edge of the triangulation crossed by a line segment
struct CrossedEdge {
    /// triangle on the side of the start of the segment
    i_tri: usize,
    /// index of the edge in `i_tri`
    i_edge: usize,
    /// the two triangles sharing the edge make a strictly convex quadrilateral
    is_convex: bool,
    /// the other diagonal of the quadrilateral does not cross the segment
    is_resolved_by_flip: bool,
}

/// Find the triangle around `i0_vtx` that the segment to `i1_vtx` goes into.
///
/// # Returns
/// (index of triangle, index of `i0_vtx` in the triangle)
fn find_triangle_toward_vertex<T>(
    i0_vtx: usize,
    i1_vtx: usize,
    tri2vtx: &[[usize; 3]],
    tri2tri: &[[usize; 3]],
    vtx2tri: &[usize],
    vtx2xy: &[[T; 2]],
) -> Option<(usize, usize)>
where
    T: num_traits::Float,
{
    use crate::trimesh_topology::{find_node, move_ccw, move_cw};
    let i_tri_ini = vtx2tri[i0_vtx];
    let i_node_ini = find_node(i0_vtx, tri2vtx.as_flattened(), i_tri_ini);
    let (p0, p1) = (&vtx2xy[i0_vtx], &vtx2xy[i1_vtx]);
    // The second direction is necessary only if the first one ends at a boundary.
    for is_ccw in [true, false] {
        let (mut i_tri, mut i_node) = (i_tri_ini, i_node_ini);
        loop {
            let pa = &vtx2xy[tri2vtx[i_tri][(i_node + 1) % 3]];
            let pb = &vtx2xy[tri2vtx[i_tri][(i_node + 2) % 3]];
            if area_f64(p0, pa, p1) > 0. && area_f64(p0, p1, pb) > 0. {
                return Some((i_tri, i_node));
            }
            let is_moved = if is_ccw {
                move_ccw(&mut i_tri, &mut i_node, usize::MAX, tri2vtx, tri2tri)
            } else {
                move_cw(&mut i_tri, &mut i_node, usize::MAX, tri2vtx, tri2tri)
            };
            if !is_moved {
                break; // boundary
            }
            if i_tri == i_tri_ini {
                return None;
            }
        }
    }
    None
}

/// List the edges crossed by the segment from `i0_vtx` to `i1_vtx`, in the order from `i0_vtx`
fn find_crossed_edges<T>(
    i0_vtx: usize,
    i1_vtx: usize,
    tri2vtx: &[[usize; 3]],
    tri2tri: &[[usize; 3]],
    vtx2tri: &[usize],
    vtx2xy: &[[T; 2]],
) -> Vec<CrossedEdge>
where
    T: num_traits::Float,
{
    let side = |i_vtx: usize| area_f64(&vtx2xy[i0_vtx], &vtx2xy[i1_vtx], &vtx2xy[i_vtx]);
    let (mut i_tri, mut i_edge) =
        find_triangle_toward_vertex(i0_vtx, i1_vtx, tri2vtx, tri2tri, vtx2tri, vtx2xy)
            .unwrap_or_else(|| panic!("a vertex is on the edge ({i0_vtx}, {i1_vtx})"));
    let mut crossed_edges = vec![];
    loop {
        let j_tri = tri2tri[i_tri][i_edge];
        assert!(
            j_tri < tri2vtx.len(),
            "the edge ({i0_vtx}, {i1_vtx}) crosses another edge"
        );
        let j_edge = crate::trimesh_topology::find_adjacent_edge_index(
            &tri2vtx[i_tri],
            &tri2tri[i_tri],
            i_edge,
            tri2vtx,
        );
        // the quadrilateral is (ip, ia, iq, ib), and its current diagonal is (ia, ib)
        let ip = tri2vtx[i_tri][i_edge];
        let ia = tri2vtx[i_tri][(i_edge + 1) % 3];
        let ib = tri2vtx[i_tri][(i_edge + 2) % 3];
        let iq = tri2vtx[j_tri][j_edge];
        let [pp, pa, pb, pq] = [ip, ia, ib, iq].map(|i| &vtx2xy[i]);
        crossed_edges.push(CrossedEdge {
            i_tri,
            i_edge,
            is_convex: area_f64(pp, pa, pq) > 0. && area_f64(pp, pq, pb) > 0.,
            is_resolved_by_flip: ip == i0_vtx || iq == i1_vtx || (side(ip) > 0.) == (side(iq) > 0.),
        });
        if iq == i1_vtx {
            return crossed_edges;
        }
        let side_q = side(iq);
        assert!(side_q != 0., "a vertex is on the edge ({i0_vtx}, {i1_vtx})");
        // `ia` is on the right and `ib` is on the left of the segment.
        // The segment goes out from the edge opposite to the vertex on the same side as `iq`.
        i_edge = if side_q > 0. {
            (j_edge + 1) % 3 // opposite to `ib`
        } else {
            (j_edge + 2) % 3 // opposite to `ia`
        };
        i_tri = j_tri;
    }
}

/// Make the edge connecting two vertices by flipping the edges crossing it,
/// and then disconnect the triangles on its both sides.
pub fn enforce_edge<T>(
    tri2vtx: &mut [[usize; 3]],
    tri2tri: &mut [usize],
    vtx2tri: &mut [usize],
    i0_vtx: usize,
    i1_vtx: usize,
    vtx2xy: &[[T; 2]],
) where
    T: num_traits::Float + std::fmt::Debug,
{
    assert_eq!(vtx2xy.len(), vtx2tri.len());
    assert!(i0_vtx < vtx2tri.len());
    assert!(i1_vtx < vtx2tri.len());
    let mut num_flip = 0;
    loop {
        if let Some((i0_tri, i0_node, i1_node)) =
            crate::trimesh_topology::find_edge_by_looking_around_point(
                i0_vtx,
                i1_vtx,
                tri2vtx,
                tri2tri.as_chunks::<3>().0,
                vtx2tri,
            )
        {
            // this edge divides outside and inside
            assert_ne!(i0_node, i1_node);
            assert!(i0_node < 3);
            assert!(i1_node < 3);
            assert_eq!(tri2vtx[i0_tri][i0_node], i0_vtx);
            assert_eq!(tri2vtx[i0_tri][i1_node], i1_vtx);
            let ied0 = 3 - i0_node - i1_node;
            {
                let itri1 = tri2tri[i0_tri * 3 + ied0];
                let ied1 = crate::trimesh_topology::find_adjacent_edge_index(
                    &tri2vtx[i0_tri],
                    arrayref::array_ref![tri2tri, i0_tri * 3, 3],
                    ied0,
                    tri2vtx,
                );
                assert_eq!(tri2tri[itri1 * 3 + ied1], i0_tri);
                tri2tri[itri1 * 3 + ied1] = usize::MAX;
                tri2tri[i0_tri * 3 + ied0] = usize::MAX;
            }
            break;
        } else {
            let tri2tri = tri2tri.as_chunks_mut::<3>().0;
            let edges = find_crossed_edges(i0_vtx, i1_vtx, tri2vtx, tri2tri, vtx2tri, vtx2xy);
            // Flipping an edge of a non-convex quadrilateral inverts a triangle.
            // Prefer the flip that reduces the number of the crossed edges.
            let num_convex = edges.iter().filter(|e| e.is_convex).count();
            let edge = edges
                .iter()
                .find(|e| e.is_convex && e.is_resolved_by_flip)
                .or_else(|| {
                    // change the choice every time not to repeat the same flips
                    let i = num_flip % num_convex.max(1);
                    edges.iter().filter(|e| e.is_convex).nth(i)
                })
                .expect("no edge can be flipped");
            let is_flipped = crate::trimesh_topology::flip_edge(
                edge.i_tri,
                edge.i_edge,
                tri2vtx,
                tri2tri,
                vtx2tri,
            );
            assert!(is_flipped);
            num_flip += 1;
            assert!(
                num_flip <= 100 + tri2vtx.len() * tri2vtx.len(),
                "the edge ({i0_vtx}, {i1_vtx}) cannot be made"
            );
        }
    }
}

pub fn delete_unreferenced_points<Real>(
    tri2vtx: &mut [[usize; 3]],
    vtx2tri_tmp: &[usize],
    vtx2xy_tmp: &[[Real; 2]],
    point_idxs_to_delete: &Vec<usize>,
) -> (Vec<usize>, Vec<[Real; 2]>)
where
    Real: num_traits::Float + Copy,
{
    assert_eq!(vtx2tri_tmp.len(), vtx2xy_tmp.len());
    let (map_po_del, npo_pos) = {
        let mut map_po_del = vec![usize::MAX - 1; vtx2tri_tmp.len()];
        let mut npo_pos;
        for ipo in point_idxs_to_delete {
            map_po_del[*ipo] = usize::MAX;
        }
        npo_pos = 0;
        for po_del in map_po_del.iter_mut() {
            if *po_del == usize::MAX {
                continue;
            }
            *po_del = npo_pos;
            npo_pos += 1;
        }
        (map_po_del, npo_pos)
    };
    let mut vtx2tri = vec![0; npo_pos];
    let mut vtx2xy = vec![[Real::zero(); 2]; npo_pos];
    {
        for ipo in 0..map_po_del.len() {
            if map_po_del[ipo] == usize::MAX {
                continue;
            }
            let ipo1 = map_po_del[ipo];
            vtx2tri[ipo1] = vtx2tri_tmp[ipo];
            vtx2xy[ipo1] = vtx2xy_tmp[ipo];
        }
    }
    for (i_tri, tri) in tri2vtx.iter_mut().enumerate() {
        for ipo in tri.iter_mut() {
            assert_ne!(map_po_del[*ipo], usize::MAX);
            *ipo = map_po_del[*ipo];
            vtx2tri[*ipo] = i_tri;
        }
    }
    (vtx2tri, vtx2xy)
}

///
/// Returns tri2vtx, tri2tri, vtx2tri
pub fn triangulate_single_connected_shape<Real>(
    vtx2xy: &mut Vec<[Real; 2]>,
    loop2idx: &[usize],
    idx2vtx: &[usize],
) -> (Vec<[usize; 3]>, Vec<[usize; 3]>, Vec<usize>)
where
    Real: num_traits::Float + std::fmt::Display + std::fmt::Debug + 'static,
    f64: AsPrimitive<Real>,
{
    let point_idx_to_delete = {
        // vertices of the super triangle are to be deleted
        let npo = vtx2xy.len();
        vec![npo, npo + 1, npo + 2]
    };
    let (mut tri2vtx, mut tri2tri, mut vtx2tri) = {
        let aabb = crate::vtx2xy::aabb2(vtx2xy);
        make_super_triangle(
            vtx2xy,
            aabb[0..2].try_into().unwrap(),
            aabb[2..4].try_into().unwrap(),
        )
    };
    assert_eq!(vtx2xy.len(), vtx2tri.len());
    // crate::io_obj::save_tri_mesh("target/a.obj", &tri2vtx, vtx2xy);
    for i_vtx in 0..vtx2tri.len() - 3 {
        add_points_to_mesh(&mut tri2vtx, &mut tri2tri, &mut vtx2tri, vtx2xy, i_vtx);
        delaunay_around_point(i_vtx, &mut tri2vtx, &mut tri2tri, &mut vtx2tri, vtx2xy);
    }
    // crate::io_obj::save_tri_mesh("target/b.obj", &tri2vtx, vtx2xy);
    for i_loop in 0..loop2idx.len() - 1 {
        let num_vtx_in_loop = loop2idx[i_loop + 1] - loop2idx[i_loop];
        for idx in loop2idx[i_loop]..loop2idx[i_loop + 1] {
            let i0_vtx = idx2vtx[loop2idx[i_loop] + idx % num_vtx_in_loop];
            let i1_vtx = idx2vtx[loop2idx[i_loop] + (idx + 1) % num_vtx_in_loop];
            enforce_edge(
                &mut tri2vtx,
                tri2tri.as_flattened_mut(),
                &mut vtx2tri,
                i0_vtx,
                i1_vtx,
                vtx2xy,
            );
        }
    }
    {
        // delete triangles outside
        let Some((itri0_ker, _iedtri)) =
            crate::trimesh_topology::find_edge_by_looking_all_triangles(
                idx2vtx[0], idx2vtx[1], &tri2vtx,
            )
        else {
            panic!()
        };
        assert!(itri0_ker < tri2vtx.len());
        let _tri2flg = crate::trimesh_topology::flag_connected(&tri2tri, itri0_ker, 1);
        (tri2vtx, tri2tri, _) =
            crate::trimesh_topology::delete_tri_flag(&tri2vtx, &tri2tri, &_tri2flg, 0);
    }
    assert_eq!(vtx2tri.len(), vtx2xy.len());
    // crate::io_obj::save_tri_mesh("target/c.obj", &tri2vtx, vtx2xy);
    (vtx2tri, *vtx2xy) =
        delete_unreferenced_points(&mut tri2vtx, &vtx2tri, vtx2xy, &point_idx_to_delete);
    assert_eq!(vtx2tri.len(), vtx2xy.len());
    (tri2vtx, tri2tri, vtx2tri)
}

pub fn laplacian_mesh_smoothing_around_point<T>(
    vtx2xy: &mut [[T; 2]],
    i_vtx0: usize,
    tri2vtx: &[[usize; 3]],
    tri2tri: &[[usize; 3]],
    vtx2tri: &[usize],
) -> bool
where
    T: num_traits::Float + 'static + Copy,
    usize: AsPrimitive<T>,
{
    use del_geo_core::vec2::Vec2;
    assert_eq!(vtx2xy.len(), vtx2tri.len());
    let mut i_tri0 = vtx2tri[i_vtx0];
    let mut i_node0 = crate::trimesh_topology::find_node(i_vtx0, tri2vtx.as_flattened(), i_tri0);
    let pos_before = vtx2xy[i_vtx0];
    let mut pos_new = vtx2xy[i_vtx0];
    let mut num_tri_around: usize = 1;
    loop {
        // counter-clock wise
        assert!(i_tri0 < tri2vtx.len() && i_node0 < 3);
        assert_eq!(tri2vtx[i_tri0][i_node0], i_vtx0);
        pos_new = pos_new.add(&vtx2xy[tri2vtx[i_tri0][(i_node0 + 1) % 3]]);
        num_tri_around += 1;
        if !crate::trimesh_topology::move_ccw(
            &mut i_tri0,
            &mut i_node0,
            usize::MAX,
            tri2vtx,
            tri2tri,
        ) {
            return false;
        }
        if i_tri0 == vtx2tri[i_vtx0] {
            break;
        }
    }
    vtx2xy[i_vtx0] = pos_new.scale(T::one() / num_tri_around.as_());
    //
    let mut flipped = false;
    i_tri0 = vtx2tri[i_vtx0];
    i_node0 = crate::trimesh_topology::find_node(i_vtx0, tri2vtx.as_flattened(), i_tri0);
    loop {
        // counter-clock wise
        let area = crate::trimesh2::area_of_a_triangle(tri2vtx, vtx2xy, i_tri0);
        if area < T::zero() {
            flipped = true;
            break;
        }
        assert!(i_tri0 < tri2vtx.len() && i_node0 < 3);
        assert_eq!(tri2vtx[i_tri0][i_node0], i_vtx0);
        if !crate::trimesh_topology::move_ccw(
            &mut i_tri0,
            &mut i_node0,
            usize::MAX,
            tri2vtx,
            tri2tri,
        ) {
            return false;
        }
        if i_tri0 == vtx2tri[i_vtx0] {
            break;
        }
    }
    if flipped {
        vtx2xy[i_vtx0] = pos_before;
    }
    true
}

pub struct MeshForTopologicalChange<'a, T> {
    pub tri2vtx: &'a mut Vec<[usize; 3]>,
    pub tri2tri: &'a mut Vec<[usize; 3]>,
    pub vtx2tri: &'a mut Vec<usize>,
    pub vtx2xy: &'a mut Vec<[T; 2]>,
}

pub fn add_points_uniformly<T>(
    dm: MeshForTopologicalChange<T>,
    vtx2flag: &mut Vec<usize>,
    tri2flag: &mut Vec<usize>,
    num_vtx_fix: usize,
    nflgpnt_offset: usize,
    target_len: T,
) where
    T: Copy + 'static + num_traits::Float + std::fmt::Debug + std::fmt::Display,
    f64: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    use del_geo_core::vec2::Vec2;
    assert_eq!(dm.vtx2xy.len(), dm.vtx2tri.len());
    assert_eq!(vtx2flag.len(), dm.vtx2tri.len());
    assert_eq!(tri2flag.len(), dm.tri2vtx.len());
    let mut ratio: T = 3_f64.as_();
    loop {
        let mut nadd = 0;
        for i_tri in 0..dm.tri2vtx.len() {
            let area = crate::trimesh2::area_of_a_triangle(dm.tri2vtx, dm.vtx2xy, i_tri);
            let len2 = target_len; // len * mesh_density.edgeLengthRatio(pcnt[0], pcnt[1]); //
            if area < len2 * len2 * ratio {
                continue;
            }
            let ipo0 = dm.vtx2tri.len();
            dm.vtx2tri.resize(dm.vtx2tri.len() + 1, usize::MAX);
            dm.vtx2xy.resize(dm.vtx2xy.len() + 1, [T::zero(); 2]);
            dm.vtx2xy[ipo0] = del_geo_core::vec2::add_three(
                &dm.vtx2xy[dm.tri2vtx[i_tri][0]],
                &dm.vtx2xy[dm.tri2vtx[i_tri][1]],
                &dm.vtx2xy[dm.tri2vtx[i_tri][2]],
            )
            .scale(T::one() / 3_f64.as_());
            crate::trimesh_topology::insert_a_point_inside_an_element(
                ipo0, i_tri, dm.tri2vtx, dm.tri2tri, dm.vtx2tri,
            );
            let flag_i_tri = tri2flag[i_tri];
            tri2flag.push(flag_i_tri);
            tri2flag.push(flag_i_tri);
            vtx2flag.push(flag_i_tri + nflgpnt_offset);
            delaunay_around_point(ipo0, dm.tri2vtx, dm.tri2tri, dm.vtx2tri, dm.vtx2xy);
            nadd += 1;
        }
        for i_vtx in num_vtx_fix..dm.vtx2xy.len() {
            laplacian_mesh_smoothing_around_point(
                dm.vtx2xy, i_vtx, dm.tri2vtx, dm.tri2tri, dm.vtx2tri,
            );
        }
        if nadd != 0 {
            ratio = ratio * 0.8_f64.as_();
        } else {
            ratio = ratio * 0.5_f64.as_();
        }
        if ratio < 0.65.as_() {
            break;
        }
    }

    for i_vtx in num_vtx_fix..dm.vtx2xy.len() {
        laplacian_mesh_smoothing_around_point(dm.vtx2xy, i_vtx, dm.tri2vtx, dm.tri2tri, dm.vtx2tri);
        delaunay_around_point(i_vtx, dm.tri2vtx, dm.tri2tri, dm.vtx2tri, dm.vtx2xy);
    }
}

/// generate 2D triangle mesh from 2D polyloop
/// * `edge_leength` - length of the edge of triangles
/// * `vtxl2xy` contiguous array of coordinates of the vertex of the polyloop. counter-clock wise order.
pub fn meshing_from_polyloop2<Index, Real>(
    vtxl2xy: &[[Real; 2]],
    edge_length_boundary: Real,
    edge_length_internal: Real,
) -> (Vec<[Index; 3]>, Vec<[Real; 2]>)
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
    let mut vtx2xy: Vec<[Real; 2]> = vtxl2xy.to_vec();
    let mut loop2idx = vec![0, vtx2xy.len()];
    let mut idx2vtx: Vec<usize> = (0..vtx2xy.len()).collect();
    if edge_length_boundary > Real::zero() {
        // resample edge edge
        crate::polyloop::resample_multiple_loops_remain_original_vtxs(
            &mut loop2idx,
            &mut idx2vtx,
            &mut vtx2xy,
            edge_length_boundary,
        );
    }
    let (mut tri2vtx, mut tri2tri, mut vtx2tri) =
        triangulate_single_connected_shape(&mut vtx2xy, &loop2idx, &idx2vtx);
    let mut vtx2flag = vec![0; vtx2xy.len()];
    let mut tri2flag = vec![0; tri2vtx.len()];
    let num_vtx_fix = vtx2xy.len();
    add_points_uniformly(
        MeshForTopologicalChange {
            tri2vtx: &mut tri2vtx,
            tri2tri: &mut tri2tri,
            vtx2tri: &mut vtx2tri,
            vtx2xy: &mut vtx2xy,
        },
        &mut vtx2flag,
        &mut tri2flag,
        num_vtx_fix,
        0,
        edge_length_internal,
    );
    let tri2vtx: Vec<[Index; 3]> = tri2vtx
        .iter()
        .map(|t| [t[0].as_(), t[1].as_(), t[2].as_()])
        .collect();
    (tri2vtx, vtx2xy)
}

#[test]
fn test_square() {
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    //
    let vtx2xy0 = vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    // test non-convex shape
    let vtx2xy1 = vec![
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, 0.5],
        [0.5, 0.5],
        [0.5, 1.0],
        [-1.0, 1.0],
    ];
    // test add_point_on_edge
    let vtx2xy2 = vec![
        [-1.0, -1.0],
        [-0.5, -1.0],
        [0.0, -1.0],
        [0.5, -1.0],
        [1.0, -1.0],
        [1.0, -0.5],
        [1.0, 0.0],
        [1.0, 0.5],
        [0.5, 0.5],
        [0.5, 1.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [-1.0, 0.0],
    ];
    // comb model
    let vtx2xy3 = vec![
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, -0.0],
        [1.0, 1.0],
        //
        [0.5, 1.0],
        [0.5, -0.9],
        [0.4, -0.9],
        [0.4, 1.0],
        //
        [0.0, 1.0],
        [0.0, -0.9],
        [-0.1, -0.9],
        [-0.1, 1.0],
        //
        [-1.0, 1.0],
    ];
    let vtx2xy4 = vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.2],
        [0.1, 0.2],
        [0.2, 0.5],
        // todo!(0.1, 0.5)
        [1.0, 0.5],
        [1.0, 1.0],
        [0.0, 1.0],
    ];
    for (i_loop, vtx2xy) in [vtx2xy0, vtx2xy1, vtx2xy2, vtx2xy3, vtx2xy4]
        .iter()
        .enumerate()
    {
        let vtx2xy: Vec<f32> = vtx2xy.iter().flat_map(|v| [v[0], v[1]]).collect();
        {
            let (tri2vtx, vtx2xy) =
                meshing_from_polyloop2::<usize, _>(vtx2xy.as_chunks::<2>().0, -1., -1.);
            let vtx2xyz: Vec<[_; 3]> = vtx2xy.iter().map(|&[x, y]| [x, y, 0.]).collect();
            let res = crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
                path_dir_out.join(format!("trimesh2_meshing__square__a{i_loop}.obj")),
                &tri2vtx,
                &vtx2xyz,
            );
            assert!(res.is_ok());
        }
        {
            let (tri2vtx, vtx2xy) =
                meshing_from_polyloop2::<usize, _>(vtx2xy.as_chunks::<2>().0, 0.1, 0.1);
            let vtx2xyz: Vec<[_; 3]> = vtx2xy.iter().map(|&[x, y]| [x, y, 0.]).collect();
            let res = crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
                path_dir_out.join(format!("trimesh2_meshing__square__b{i_loop}.obj")),
                &tri2vtx,
                &vtx2xyz,
            );
            assert!(res.is_ok());
        }
    }
}

#[test]
fn test_shape_with_hole() {
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    {
        // test shape with a hole
        let mut vtx2xy0 = vec![
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
            [0.0, 0.0],
            [0.5, 0.0],
            [0.0, 0.5],
        ];
        let loop2idx = [0, 4, 7];
        let idx2vtx: Vec<usize> = (0..vtx2xy0.len()).collect();
        let (tri2vtx, _tri2tri, _vtx2tri) =
            triangulate_single_connected_shape(&mut vtx2xy0, &loop2idx, &idx2vtx);
        let vtx2xyz: Vec<[f32; 3]> = vtx2xy0.iter().map(|&[x, y]| [x, y, 0.]).collect();
        crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
            path_dir_out.join("trimesh2_meshing__shape_with_hole.obj"),
            &tri2vtx,
            &vtx2xyz,
        )
        .unwrap();
    }
}

#[test]
fn test_jagged_loops() {
    use rand::{RngExt, SeedableRng};
    // The loop is always simple because the angle is monotonic.
    // Thin and jagged shapes have many edges that the Delaunay triangulation does not have.
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    for i_loop in 0..300 {
        let num_vtx = 5 + i_loop % 200;
        let scale_y = if i_loop % 3 == 0 { 0.02 } else { 1.0 };
        let vtx2xy0: Vec<[f32; 2]> = (0..num_vtx)
            .map(|i| {
                let theta = std::f32::consts::TAU * i as f32 / num_vtx as f32;
                let rad = 0.3 + 0.4 * rng.random::<f32>();
                [rad * theta.cos(), rad * theta.sin() * scale_y]
            })
            .collect();
        let (tri2vtx, vtx2xy) = meshing_from_polyloop2::<usize, _>(&vtx2xy0, -1., f32::INFINITY);
        assert_eq!(vtx2xy, vtx2xy0);
        assert_eq!(tri2vtx.len(), num_vtx - 2);
        let mut area_sum = 0.;
        for &[i0, i1, i2] in &tri2vtx {
            let area = area_f64(&vtx2xy[i0], &vtx2xy[i1], &vtx2xy[i2]);
            assert!(area > 0., "loop {i_loop}: inverted triangle {area}");
            area_sum += area;
        }
        let area_loop = f64::from(crate::polyloop2::area(&vtx2xy0));
        assert!((area_sum - area_loop).abs() < 1.0e-4 * area_loop);
    }
}
