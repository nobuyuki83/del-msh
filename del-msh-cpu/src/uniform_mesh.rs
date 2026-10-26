use num_traits::AsPrimitive;
use std::collections::HashMap;

pub fn merge<T, const NNODE: usize, const NDIM: usize>(
    out_elem2vtx: &mut Vec<[usize; NNODE]>,
    out_vtx2xyz: &mut Vec<[T; NDIM]>,
    elem2vtx: &[[usize; NNODE]],
    vtx2xyz: &[[T; NDIM]],
) where
    T: Copy,
{
    let num_vtx0 = out_vtx2xyz.len();
    elem2vtx
        .iter()
        .for_each(|elem| out_elem2vtx.push(elem.map(|v| v + num_vtx0)));
    out_vtx2xyz.extend_from_slice(vtx2xyz);
}

pub fn merge_with_vtx2rgb<T, const NNODE: usize, const NDIM: usize, const NCHANNEL: usize>(
    out_elem2vtx: &mut Vec<[usize; NNODE]>,
    out_vtx2xyz: &mut Vec<[T; NDIM]>,
    out_vtx2rgb: &mut Vec<[T; NCHANNEL]>,
    elem2vtx: &[[usize; NNODE]],
    vtx2xyz: &[[T; NDIM]],
    vtx2rgb: &[[T; NCHANNEL]],
) where
    T: Copy,
{
    let num_vtx0 = out_vtx2xyz.len();
    elem2vtx
        .iter()
        .for_each(|elem| out_elem2vtx.push(elem.map(|v| v + num_vtx0)));
    out_vtx2xyz.extend_from_slice(vtx2xyz);
    out_vtx2rgb.extend_from_slice(vtx2rgb);
}

pub fn vtx2vtx<const NNODE: usize>(
    elem2vtx: &[[usize; NNODE]],
    num_vtx: usize,
    is_self: bool,
) -> (Vec<usize>, Vec<usize>) {
    crate::vtx2vtx::from_uniform_mesh(elem2vtx, num_vtx, is_self)
}

/// Compute vertex-to-element adjacency.
/// Returns (vtx2idx, idx2elem) where vtx2idx gives index ranges for each vertex's adjacent elements.
pub fn vtx2elem<const NNODE: usize, Index>(
    elem2vtx: &[[Index; NNODE]],
    num_vtx: usize,
) -> (Vec<Index>, Vec<Index>)
where
    Index: num_traits::PrimInt + AsPrimitive<usize>,
    usize: AsPrimitive<Index>,
{
    crate::vtx2elem::from_uniform_mesh(elem2vtx, num_vtx)
}

/// Compute element-to-element adjacency through shared faces.
/// Returns flattened array where each element has one neighbor index per face.
pub fn elem2elem<const NNODE: usize, const NFACE: usize>(
    elem2vtx: &[[usize; NNODE]],
    face2idx_offset: &[usize],
    idx2node: &[usize],
    num_vtx: usize,
) -> Vec<usize> {
    crate::elem2elem::from_uniform_mesh::<_, NNODE, NFACE>(
        elem2vtx,
        face2idx_offset,
        idx2node,
        num_vtx,
    )
    .into_flattened()
}

pub fn find_edges_for_subdiv<const NUM_EDGE_IN_ELEM: usize, const NUM_NODE: usize, INDEX>(
    edge2node: &[[usize; 2]; NUM_EDGE_IN_ELEM],
    i_elem: usize,
    elem2vtx: &[[INDEX; NUM_NODE]],
    map_vtx2edge: &HashMap<[INDEX; 2], usize>,
    offset: usize,
) -> [INDEX; NUM_EDGE_IN_ELEM]
where
    INDEX: Copy + Ord + std::hash::Hash + 'static,
    usize: AsPrimitive<INDEX>,
{
    std::array::from_fn(|i_edge| {
        let i0_node = edge2node[i_edge][0];
        let i1_node = edge2node[i_edge][1];
        let mut node2vtx = [elem2vtx[i_elem][i0_node], elem2vtx[i_elem][i1_node]];
        node2vtx.sort();
        let i_edge = map_vtx2edge.get(&node2vtx).unwrap();
        (i_edge + offset).as_()
    })
}
