use num_traits::{AsPrimitive, PrimInt};

/// Build AABBs for a binary tree whose leaves reference vertices.
/// if 'vtx2xyz1' is Some, compute AABB for Continuous-Collision Detection (CCD)
pub fn update_for_points_with_bvh<Index, Real>(
    node2aabb: &mut [[Real; 6]],
    i_node: usize,
    node2vtx_btree: &[[Index; 3]],
    vtx2xyz0: &[[Real; 3]],
    vtx2xyz1: Option<&[[Real; 3]]>,
) where
    Real: num_traits::Float,
    Index: PrimInt + AsPrimitive<usize>,
{
    // node2aabb.resize();
    assert_eq!(node2aabb.len(), node2vtx_btree.len());
    assert!(i_node < node2vtx_btree.len());
    assert!(if let Some(vtx2xyz1) = vtx2xyz1 {
        vtx2xyz1.len() == vtx2xyz0.len()
    } else {
        true
    });
    if node2vtx_btree[i_node][2] == Index::max_value() {
        // leaf node
        let i_vtx: usize = node2vtx_btree[i_node][1].as_();
        let aabb0 = crate::vtx2xyz::to_xyz(vtx2xyz0.as_flattened(), i_vtx).aabb();
        let aabb = if let Some(vtx2xyz1) = vtx2xyz1 {
            let aabb1 = crate::vtx2xyz::to_xyz(vtx2xyz1.as_flattened(), i_vtx).aabb();
            del_geo_core::aabb3::from_two_aabbs(&aabb0, &aabb1)
        } else {
            aabb0
        };
        node2aabb[i_node] = aabb;
    } else {
        let i_node_child0: usize = node2vtx_btree[i_node][1].as_();
        let i_node_child1: usize = node2vtx_btree[i_node][2].as_();
        // branch node
        assert_eq!(node2vtx_btree[i_node_child0][0].as_(), i_node);
        assert_eq!(node2vtx_btree[i_node_child1][0].as_(), i_node);
        // build right tree
        update_for_points_with_bvh::<Index, Real>(
            node2aabb,
            i_node_child0,
            node2vtx_btree,
            vtx2xyz0,
            vtx2xyz1,
        );
        // build left tree
        update_for_points_with_bvh::<Index, Real>(
            node2aabb,
            i_node_child1,
            node2vtx_btree,
            vtx2xyz0,
            vtx2xyz1,
        );
        let aabb = del_geo_core::aabb3::from_two_aabbs(
            &node2aabb[i_node_child0],
            &node2aabb[i_node_child1],
        );
        node2aabb[i_node] = aabb;
    }
}

/// Build AABBs for a binary tree whose leaves reference vertices.
/// if 'vtx2xyz1' is Some, compute AABB for Continuous-Collision Detection (CCD)
pub fn update_for_uniform_mesh_with_bvh<Index, Real, const NNOEL: usize>(
    node2aabb: &mut [[Real; 6]],
    i_node: usize,
    node2elem_btree: &[[Index; 3]],
    elem2vtx: &[[Index; NNOEL]],
    vtx2xyz0: &[[Real; 3]],
    vtx2xyz1: Option<&[[Real; 3]]>,
) where
    Real: num_traits::Float,
    Index: PrimInt + AsPrimitive<usize>,
{
    // node2aabb.resize();
    assert_eq!(node2aabb.len(), node2elem_btree.len());
    assert!(i_node < node2elem_btree.len());
    assert!(if let Some(vtx2xyz1) = vtx2xyz1 {
        vtx2xyz1.len() == vtx2xyz0.len()
    } else {
        true
    });
    if node2elem_btree[i_node][2] == Index::max_value() {
        // leaf node
        let i_elem: usize = node2elem_btree[i_node][1].as_();
        let aabb = {
            // element index is provided
            let aabb0 =
                crate::vtx2xyz::aabb3_indexed(elem2vtx[i_elem].as_slice(), vtx2xyz0, Real::zero());
            if let Some(vtx2xyz1) = vtx2xyz1 {
                let aabb1 = crate::vtx2xyz::aabb3_indexed(
                    elem2vtx[i_elem].as_slice(),
                    vtx2xyz1,
                    Real::zero(),
                );
                del_geo_core::aabb3::from_two_aabbs(&aabb0, &aabb1)
            } else {
                aabb0
            }
        };
        node2aabb[i_node] = aabb;
    } else {
        let i_node_child0: usize = node2elem_btree[i_node][1].as_();
        let i_node_child1: usize = node2elem_btree[i_node][2].as_();
        // branch node
        assert_eq!(node2elem_btree[i_node_child0][0].as_(), i_node);
        assert_eq!(node2elem_btree[i_node_child1][0].as_(), i_node);
        // build right tree
        update_for_uniform_mesh_with_bvh::<Index, Real, NNOEL>(
            node2aabb,
            i_node_child0,
            node2elem_btree,
            elem2vtx,
            vtx2xyz0,
            vtx2xyz1,
        );
        // build left tree
        update_for_uniform_mesh_with_bvh::<Index, Real, NNOEL>(
            node2aabb,
            i_node_child1,
            node2elem_btree,
            elem2vtx,
            vtx2xyz0,
            vtx2xyz1,
        );
        let aabb = del_geo_core::aabb3::from_two_aabbs(
            &node2aabb[i_node_child0],
            &node2aabb[i_node_child1],
        );
        node2aabb[i_node] = aabb;
    }
}

/// Build 3D Axis-Aligned Bounding Boxes (AABBs) for all nodes in a BVH tree structure.
///
/// Generates a complete array of 3D AABBs for a BVH tree built over uniform mesh elements.
/// Each AABB encloses the 3D geometry of one BVH node. Recursively computes AABBs from
/// leaf nodes (containing elements/vertices) up to the root.
///
/// # Arguments
/// * `i_node` - Root BVH node index to start building from (typically 0)
/// * `node2elem_btree` - BVH tree structure (3 indices per node: parent, child0, child1)
/// * `elem2vtx` - Optional element-to-vertex mapping (vertex_indices, num_nodes_per_element).
///   If None, BVH directly stores vertex indices (no element indirection)
/// * `vtx2xyz0` - Vertex coordinates at time t=0 (required, 3 values per vertex)
/// * `vtx2xyz1` - Optional vertex coordinates at time t=1 for Continuous-Collision Detection (CCD).
///   If provided, AABBs will enclose geometry swept through the 3D motion
///
/// # Returns
/// * `Vec<Real>` - Flattened 3D AABB array where each node i has 6 values at indices [6*i..6*i+6]
///   representing [x_min, y_min, z_min, x_max, y_max, z_max]
///
/// # Notes
/// * AABBs are computed bottom-up: leaf nodes first, then branch nodes merge child AABBs
/// * For CCD, the AABB represents the union of 3D geometry at both start and end positions
/// * All nodes are processed, even if not reachable from i_node (complete tree coverage)
/// * This is the 3D variant; see `bvhnode2aabb2.rs` for 2D AABBs
pub fn from_uniform_mesh_with_bvh<Index, Real, const NNOEL: usize>(
    i_node: usize,
    node2elem_btree: &[[Index; 3]],
    elem2vtx: &[[Index; NNOEL]],
    vtx2xyz0: &[[Real; 3]],
    vtx2xyz1: Option<&[[Real; 3]]>,
) -> Vec<[Real; 6]>
where
    Real: num_traits::Float,
    Index: PrimInt + AsPrimitive<usize>,
{
    // Calculate total number of BVH nodes (each node stores 3 indices)
    let num_bvhnode = node2elem_btree.len();
    // Allocate 3D AABB storage: 6 values per node (x_min, y_min, z_min, x_max, y_max, z_max)
    let mut node2aabb = vec![[Real::zero(); 6]; num_bvhnode];
    // Recursively compute AABBs for entire tree from root node
    update_for_uniform_mesh_with_bvh::<Index, Real, NNOEL>(
        &mut node2aabb,
        i_node,
        node2elem_btree,
        elem2vtx,
        vtx2xyz0,
        vtx2xyz1,
    );
    node2aabb
}

pub fn update_for_polygon_polyhedron_mesh_with_bvh<Index, Real>(
    node2aabb: &mut [[Real; 6]],
    i_node: usize,
    node2elem_btree: &[[Index; 3]],
    elem2idx: &[Index],
    idx2vtx: &[Index],
    vtx2xyz: &[[Real; 3]],
) where
    Real: num_traits::Float,
    Index: PrimInt + AsPrimitive<usize>,
{
    // node2aabb.resize();
    assert_eq!(node2aabb.len(), node2elem_btree.len());
    assert!(i_node < node2elem_btree.len());
    if node2elem_btree[i_node][2] == Index::max_value() {
        // leaf node
        let i_elem: usize = node2elem_btree[i_node][1].as_();
        let aabb = {
            let zero = Real::zero();
            let idx0: usize = elem2idx[i_elem].as_();
            let idx1: usize = elem2idx[i_elem + 1].as_();
            let p0 = &vtx2xyz[idx2vtx[idx0].as_()];
            let mut aabb3 = [zero; 6];
            del_geo_core::aabb3::set_as_cube(&mut aabb3, p0, zero);
            for &i_vtx in &idx2vtx[idx0 + 1..idx1] {
                del_geo_core::aabb3::add_point(&mut aabb3, &vtx2xyz[i_vtx.as_()], zero);
            }
            aabb3
        };
        node2aabb[i_node] = aabb;
    } else {
        let i_node_child0: usize = node2elem_btree[i_node][1].as_();
        let i_node_child1: usize = node2elem_btree[i_node][2].as_();
        // branch node
        assert_eq!(node2elem_btree[i_node_child0][0].as_(), i_node);
        assert_eq!(node2elem_btree[i_node_child1][0].as_(), i_node);
        // build right tree
        update_for_polygon_polyhedron_mesh_with_bvh::<Index, Real>(
            node2aabb,
            i_node_child0,
            node2elem_btree,
            elem2idx,
            idx2vtx,
            vtx2xyz,
        );
        // build left tree
        update_for_polygon_polyhedron_mesh_with_bvh::<Index, Real>(
            node2aabb,
            i_node_child1,
            node2elem_btree,
            elem2idx,
            idx2vtx,
            vtx2xyz,
        );
        let aabb = del_geo_core::aabb3::from_two_aabbs(
            &node2aabb[i_node_child0],
            &node2aabb[i_node_child1],
        );
        node2aabb[i_node] = aabb;
    }
}

pub fn from_polygon_polyhedron_mesh_with_bvh<Index, Real>(
    i_node: usize,
    node2elem_btree: &[[Index; 3]],
    elem2idx: &[Index],
    idx2vtx: &[Index],
    vtx2xyz: &[[Real; 3]],
) -> Vec<[Real; 6]>
where
    Real: num_traits::Float,
    Index: PrimInt + AsPrimitive<usize>,
{
    let num_bvhnode = node2elem_btree.len();
    let mut node2aabb = vec![[Real::zero(); 6]; num_bvhnode];
    update_for_polygon_polyhedron_mesh_with_bvh(
        &mut node2aabb,
        i_node,
        node2elem_btree,
        elem2idx,
        idx2vtx,
        vtx2xyz,
    );
    node2aabb
}

/// Pairs of the leaves of two BVHs where the distance between the bounding boxes is smaller than
/// `margin` for all the axes
pub fn search_pairs(
    node2elem_btree_a: &[[usize; 3]],
    node2aabb_a: &[[f64; 6]],
    node2elem_btree_b: &[[usize; 3]],
    node2aabb_b: &[[f64; 6]],
    margin: f64,
) -> Vec<(usize, usize)> {
    use del_geo_core::aabb3;
    let mut pairs = vec![];
    let mut stack = vec![(0, 0)];
    while let Some((ia, ib)) = stack.pop() {
        let (a, b) = (&node2aabb_a[ia], &node2aabb_b[ib]);
        if !(0..3).all(|i| a[i] < b[i + 3] + margin && b[i] < a[i + 3] + margin) {
            continue;
        }
        let ([_, a0, a1], [_, b0, b1]) = (node2elem_btree_a[ia], node2elem_btree_b[ib]);
        let (is_leaf_a, is_leaf_b) = (a1 == usize::MAX, b1 == usize::MAX);
        if is_leaf_a && is_leaf_b {
            pairs.push((a0, b0));
        } else if is_leaf_b || (!is_leaf_a && aabb3::volume(a) > aabb3::volume(b)) {
            stack.extend([(a0, ib), (a1, ib)]);
        } else {
            stack.extend([(ia, b0), (ia, b1)]);
        }
    }
    pairs
}
