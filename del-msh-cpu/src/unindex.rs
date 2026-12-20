//! methods related to unindexed mesh (e.g., array of vertex coordinates)

/// Copy the attribute of each corner of the triangles from its vertex.
/// The attribute can have any number of components `N` (e.g., 2 for uv, 3 for xyz).
/// Returns the attributes of the corners, (num_tri * 3) in the order of `tri2vtx`.
pub fn unidex_vertex_attribute_for_triangle_mesh<Index, const N: usize>(
    tri2vtx: &[[Index; 3]],
    vtx2val: &[[f32; N]],
) -> Vec<[f32; N]>
where
    Index: num_traits::AsPrimitive<usize>,
{
    let num_tri = tri2vtx.len();
    let mut tri2node2val = vec![[0f32; N]; num_tri * 3];
    for i_tri in 0..num_tri {
        for i_node in 0..3 {
            let i_vtx: usize = tri2vtx[i_tri][i_node].as_();
            tri2node2val[i_tri * 3 + i_node] = vtx2val[i_vtx];
        }
    }
    tri2node2val
}
