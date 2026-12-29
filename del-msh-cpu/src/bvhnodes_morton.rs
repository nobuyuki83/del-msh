//! Linear BVH construction from sorted Morton codes.
//!
//! In a binary tree named `node2elem_btree`, each row is indexed by node ID.
//! Branches store `[parent, left_child, right_child]` and leaves store
//! `[parent, element_id, Index::max_value()]`. A tree with N leaves has
//! 2N - 1 rows. The root's parent is `Index::max_value()`.

use num_traits::AsPrimitive;

pub fn update_bvhnodes<Index>(
    node2elem_btree: &mut [[Index; 3]],
    idx2elem: &[Index],
    idx2morton: &[u32],
) where
    Index: num_traits::PrimInt + 'static + Copy,
    usize: AsPrimitive<Index>,
{
    assert_eq!(idx2elem.len(), idx2morton.len());
    assert!(!idx2morton.is_empty());
    assert_eq!(node2elem_btree.len(), idx2morton.len() * 2 - 1);
    node2elem_btree[0][0] = Index::max_value();

    let num_branch = idx2morton.len() - 1; // number of branch
    for i_branch in 0..num_branch {
        let range = crate::mortons::range_of_binary_radix_tree_node(idx2morton, i_branch);
        let isplit = crate::mortons::split_of_binary_radix_tree_node(idx2morton, range.0, range.1);
        assert_ne!(isplit, usize::MAX);
        if range.0 == isplit {
            let i_node_a = num_branch + isplit; // leaf node
            node2elem_btree[i_branch][1] = i_node_a.as_();
            node2elem_btree[i_node_a][0] = i_branch.as_();
            node2elem_btree[i_node_a][1] = idx2elem[isplit];
            node2elem_btree[i_node_a][2] = Index::max_value();
        } else {
            let i_node_a = isplit;
            node2elem_btree[i_branch][1] = i_node_a.as_();
            node2elem_btree[i_node_a][0] = i_branch.as_();
        }
        // ----
        if range.1 == isplit + 1 {
            // leaf node
            let i_node_b = num_branch + isplit + 1;
            node2elem_btree[i_branch][2] = i_node_b.as_();
            node2elem_btree[i_node_b][0] = i_branch.as_();
            node2elem_btree[i_node_b][1] = idx2elem[isplit + 1];
            node2elem_btree[i_node_b][2] = Index::max_value();
        } else {
            let i_node_b = isplit + 1;
            node2elem_btree[i_branch][2] = i_node_b.as_();
            node2elem_btree[i_node_b][0] = i_branch.as_();
        }
    }
}

#[test]
fn test_3d() {
    let num_vtx = 100000;
    let vtx2xyz: Vec<f32> = {
        use rand::RngExt;
        let mut rng = rand::rng();
        (0..num_vtx * 3).map(|_| rng.random::<f32>()).collect()
    };
    let mut idx2vtx = vec![0usize; num_vtx];
    let mut idx2morton = vec![0u32; num_vtx];
    let mut vtx2morton = vec![0u32; num_vtx];
    crate::mortons::sorted_morten_code3(
        &mut idx2vtx,
        &mut idx2morton,
        &mut vtx2morton,
        vtx2xyz.as_chunks::<3>().0,
        &del_geo_core::mat4_col_major::from_identity(),
    );
    for idx in 0..num_vtx - 1 {
        let jdx = idx + 1;
        assert!(idx2morton[idx] <= idx2morton[jdx]);
    }
    crate::mortons::check_morton_code_range_split(&idx2morton);
    let mut node2vtx_btree = vec![[0usize; 3]; num_vtx * 2 - 1];
    update_bvhnodes(&mut node2vtx_btree, &idx2vtx, &idx2morton);
    crate::bvhnodes::check_bvh_topology(&node2vtx_btree, num_vtx);
}

#[test]
fn test_2d() {
    let num_vtx = 100000;
    let vtx2xy: Vec<f32> = {
        use rand::RngExt;
        let mut rng = rand::rng();
        (0..num_vtx * 2).map(|_| rng.random::<f32>()).collect()
    };
    let mut idx2vtx = vec![0usize; num_vtx];
    let mut idx2morton = vec![0u32; num_vtx];
    let mut vtx2morton = vec![0u32; num_vtx];
    crate::mortons::sorted_morten_code2(
        &mut idx2vtx,
        &mut idx2morton,
        &mut vtx2morton,
        vtx2xy.as_chunks::<2>().0,
        &del_geo_core::mat3_col_major::from_identity::<f32>(),
    );
    for idx in 0..num_vtx - 1 {
        let jdx = idx + 1;
        assert!(idx2morton[idx] <= idx2morton[jdx]);
    }
    crate::mortons::check_morton_code_range_split(&idx2morton);
    let mut node2vtx_btree = vec![0usize; (num_vtx * 2 - 1) * 3];
    update_bvhnodes(node2vtx_btree.as_chunks_mut::<3>().0, &idx2vtx, &idx2morton);
    crate::bvhnodes::check_bvh_topology(node2vtx_btree.as_chunks::<3>().0, num_vtx);
}

/*
pub fn update_for_vtx2xyz<Index>(node2vtx_btree: &mut [Index], vtx2xyz: &[f32], num_dim: usize)
where
    Index: num_traits::PrimInt + AsPrimitive<usize>,
    usize: AsPrimitive<Index>,
{
    let num_tri = vtx2xyz.len() / num_dim;
    assert_eq!(node2vtx_btree.len(), (num_tri * 2 - 1) * 3);
    let mut idx2tri = vec![Index::one(); num_tri];
    let mut idx2morton = vec![0u32; num_tri];
    let mut tri2morton = vec![0u32; num_tri];
    update_for_sorted_morton_code(
        &mut idx2tri,
        &mut idx2morton,
        &mut tri2morton,
        vtx2xyz,
        num_dim,
    );
    bvhnodes_morton(node2vtx_btree, &idx2tri, &idx2morton);
}
 */

pub fn from_vtx2xyz<Index, const NDIM: usize>(vtx2xyz: &[[f32; NDIM]]) -> Vec<[Index; 3]>
where
    Index: num_traits::PrimInt + AsPrimitive<usize>,
    usize: AsPrimitive<Index>,
{
    let num_vtx = vtx2xyz.len();
    let mut idx2vtx = vec![Index::one(); num_vtx];
    let mut idx2morton = vec![0u32; num_vtx];
    let mut vtx2morton = vec![0u32; num_vtx];
    crate::mortons::update_sorted_morton_code::<_, NDIM>(
        &mut idx2vtx,
        &mut idx2morton,
        &mut vtx2morton,
        vtx2xyz,
    );
    let mut node2vtx_btree = vec![[Index::zero(); 3]; num_vtx * 2 - 1];
    update_bvhnodes(&mut node2vtx_btree, &idx2vtx, &idx2morton);
    node2vtx_btree
}

#[test]
fn test_from_vtx2xyz() {
    use rand::{RngExt, SeedableRng};
    let num_vtx = 100000;
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    // the points are outside the unit cube to test the normalization of the coordinates
    let vtx2xy: Vec<[f32; 2]> = (0..num_vtx)
        .map(|_| std::array::from_fn(|_| rng.random_range(-3. ..5.)))
        .collect();
    let node2vtx_btree = from_vtx2xyz::<usize, 2>(&vtx2xy);
    crate::bvhnodes::check_bvh_topology(&node2vtx_btree, num_vtx);
    let vtx2xyz: Vec<[f32; 3]> = (0..num_vtx)
        .map(|_| std::array::from_fn(|_| rng.random_range(-3. ..5.)))
        .collect();
    let node2vtx_btree = from_vtx2xyz::<usize, 3>(&vtx2xyz);
    crate::bvhnodes::check_bvh_topology(&node2vtx_btree, num_vtx);
}

pub fn from_triangle_mesh<Index, const NDIM: usize>(
    tri2vtx: &[[Index; 3]],
    vtx2xy: &[[f32; NDIM]],
) -> Vec<[Index; 3]>
where
    Index: num_traits::PrimInt + AsPrimitive<usize>,
    usize: AsPrimitive<Index>,
{
    let tri2cntr =
        crate::elem2center::from_uniform_mesh_as_points::<Index, f32, 3, NDIM>(tri2vtx, vtx2xy);
    from_vtx2xyz::<_, NDIM>(&tri2cntr)
}

pub fn update_for_triangle_mesh<Index>(
    node2tri_btree: &mut [[Index; 3]],
    tri2vtx: &[[Index; 3]],
    vtx2xy: &[f32],
    num_dim: usize,
) where
    Index: num_traits::PrimInt + AsPrimitive<usize>,
    usize: AsPrimitive<Index>,
{
    let num_tri = tri2vtx.len();
    assert_eq!(node2tri_btree.len(), num_tri * 2 - 1);
    let mut idx2tri = vec![Index::one(); num_tri];
    let mut idx2morton = vec![0u32; num_tri];
    let mut tri2morton = vec![0u32; num_tri];
    match num_dim {
        2 => {
            let tri2cntr = crate::elem2center::from_uniform_mesh_as_points::<Index, f32, 3, 2>(
                tri2vtx,
                vtx2xy.as_chunks::<2>().0,
            );
            crate::mortons::update_sorted_morton_code::<_, 2>(
                &mut idx2tri,
                &mut idx2morton,
                &mut tri2morton,
                &tri2cntr,
            );
        }
        3 => {
            let tri2cntr = crate::elem2center::from_uniform_mesh_as_points::<Index, f32, 3, 3>(
                tri2vtx,
                vtx2xy.as_chunks::<3>().0,
            );
            crate::mortons::update_sorted_morton_code::<_, 3>(
                &mut idx2tri,
                &mut idx2morton,
                &mut tri2morton,
                &tri2cntr,
            );
        }
        _ => panic!("unsupported num_dim: {num_dim}"),
    };
    update_bvhnodes(node2tri_btree, &idx2tri, &idx2morton);
}
