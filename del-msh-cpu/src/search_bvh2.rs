use num_traits::AsPrimitive;

pub fn including_point<Real, Index>(
    hits: &mut Vec<(Index, Real, Real)>,
    tri2vtx: &[[Index; 3]],
    vtx2xy: &[[Real; 2]],
    point: &[Real; 2],
    i_node: usize,
    node2tri_btree: &[[Index; 3]],
    node2aabb: &[[Real; 4]],
) where
    Real: num_traits::Float,
    Index: AsPrimitive<usize> + num_traits::PrimInt,
    usize: AsPrimitive<Index>,
{
    if !del_geo_core::aabb2::from_aabbs(node2aabb.as_flattened(), i_node).is_include_point(point) {
        return;
    }
    assert_eq!(node2tri_btree.len(), node2aabb.len());
    if node2tri_btree[i_node][2] == Index::max_value() {
        // leaf node
        let i_tri: usize = node2tri_btree[i_node][1].as_();
        let Some((r0, r1)) =
            crate::trimesh2::to_tri2(i_tri, tri2vtx, vtx2xy).is_inside(point, Real::one())
        else {
            return;
        };
        hits.push((i_tri.as_(), r0, r1));
        return;
    }
    including_point(
        hits,
        tri2vtx,
        vtx2xy,
        point,
        node2tri_btree[i_node][1].as_(),
        node2tri_btree,
        node2aabb,
    );
    including_point(
        hits,
        tri2vtx,
        vtx2xy,
        point,
        node2tri_btree[i_node][2].as_(),
        node2tri_btree,
        node2aabb,
    );
}
