use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

const MODULE: &str = "del_msh::quad_oct_tree";

/// CUDA version of `del_msh_cpu::quad_oct_tree::binary_radix_tree_and_depth`
pub fn binary_radix_tree_and_depth(
    stream: cu::CUstream,
    idx2morton: &CuVec<u32>,
    num_dim: usize,
    max_depth: usize,
    bnode2idx_tree: &CuVecMut<[u32; 3]>,
    bnode2depth: &CuVecMut<u32>,
) -> Result<(), String> {
    let num_bnode = bnode2idx_tree.n;
    assert_eq!(idx2morton.n, num_bnode + 1);
    assert_eq!(bnode2depth.n, num_bnode);
    launch(
        stream,
        MODULE,
        "binary_radix_tree_and_depth",
        num_bnode,
        |b| {
            b.arg_u32(num_bnode as u32);
            b.arg_dptr(idx2morton.dptr);
            b.arg_u32(num_dim as u32);
            b.arg_u32(max_depth as u32);
            b.arg_dptr(bnode2idx_tree.dptr);
            b.arg_dptr(bnode2depth.dptr);
        },
    )
}

/// CUDA version of `del_msh_cpu::quad_oct_tree::bnode2onode_and_idx2bnode`
pub fn bnode2onode_and_idx2bnode(
    stream: cu::CUstream,
    bnode2idx_tree: &CuVec<[u32; 3]>,
    bnode2depth: &CuVec<u32>,
    bnode2onode: &CuVecMut<u32>,
    idx2bnode: &CuVecMut<u32>,
) -> Result<(), String> {
    let num_bnode = bnode2idx_tree.n;
    assert_eq!(bnode2depth.n, num_bnode);
    assert_eq!(bnode2onode.n, num_bnode);
    assert_eq!(idx2bnode.n, num_bnode + 1);
    let bnode2isonode = CuVecMut::<u32>::alloc_zeros(num_bnode, stream)?;
    launch(
        stream,
        MODULE,
        "bnode2isonode_and_idx2bnode",
        num_bnode,
        |b| {
            b.arg_u32(num_bnode as u32);
            b.arg_dptr(bnode2idx_tree.dptr);
            b.arg_dptr(bnode2depth.dptr);
            b.arg_dptr(bnode2isonode.dptr);
            b.arg_dptr(idx2bnode.dptr);
        },
    )?;
    del_cudarc::cumsum::exclusive_scan(stream, &bnode2isonode, bnode2onode);
    Ok(())
}

/// CUDA version of `del_msh_cpu::quad_oct_tree::make_tree_from_binary_radix_tree`
/// * `num_dim` - 2 (quadtree) or 3 (octree)
/// * `onode2idx_tree` - flat array with `1 + 2^num_dim` values per node. Fill it with `u32::MAX` before the call
/// * `onode2depth` - Fill it with zero before the call
/// * `onode2center`, `idx2center` - flat arrays with `num_dim` values per node and index
#[allow(clippy::too_many_arguments)]
pub fn make_tree_from_binary_radix_tree(
    stream: cu::CUstream,
    num_dim: usize,
    bnode2idx_tree: &CuVec<[u32; 3]>,
    bnode2onode: &CuVec<u32>,
    bnode2depth: &CuVec<u32>,
    idx2bnode: &CuVec<u32>,
    idx2morton: &CuVec<u32>,
    max_depth: usize,
    onode2idx_tree: &CuVecMut<u32>,
    onode2depth: &CuVecMut<u32>,
    onode2center: &CuVecMut<f32>,
    idx2onode: &CuVecMut<u32>,
    idx2center: &CuVecMut<f32>,
) -> Result<(), String> {
    assert!(num_dim == 2 || num_dim == 3);
    let num_bnode = bnode2idx_tree.n;
    let num_idx = num_bnode + 1;
    let num_onode = onode2depth.n;
    assert_eq!(bnode2onode.n, num_bnode);
    assert_eq!(bnode2depth.n, num_bnode);
    assert_eq!(idx2bnode.n, num_idx);
    assert_eq!(idx2morton.n, num_idx);
    assert_eq!(onode2idx_tree.n, num_onode * (1 + (1 << num_dim)));
    assert_eq!(onode2center.n, num_onode * num_dim);
    assert_eq!(idx2onode.n, num_idx);
    assert_eq!(idx2center.n, num_idx * num_dim);
    launch(
        stream,
        MODULE,
        "make_tree_from_binary_radix_tree",
        num_idx,
        |b| {
            b.arg_u32(num_idx as u32);
            b.arg_dptr(bnode2idx_tree.dptr);
            b.arg_dptr(bnode2onode.dptr);
            b.arg_dptr(bnode2depth.dptr);
            b.arg_dptr(idx2bnode.dptr);
            b.arg_dptr(idx2morton.dptr);
            b.arg_u32(num_onode as u32);
            b.arg_u32(max_depth as u32);
            b.arg_u32(num_dim as u32);
            b.arg_dptr(onode2idx_tree.dptr);
            b.arg_dptr(onode2depth.dptr);
            b.arg_dptr(onode2center.dptr);
            b.arg_dptr(idx2onode.dptr);
            b.arg_dptr(idx2center.dptr);
        },
    )
}

/// CUDA version of `del_msh_cpu::quad_oct_tree::aggregate`
/// * `num_link` - number of values per node in `onode2idx_tree` (5 for quadtree, 9 for octree)
/// * `onode2aggval` - Fill it with zero before the call
pub fn aggregate(
    stream: cu::CUstream,
    num_vdim: usize,
    idx2val: &CuVec<f32>,
    idx2onode: &CuVec<u32>,
    num_link: usize,
    onode2idx_tree: &CuVec<u32>,
    onode2aggval: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_idx = idx2onode.n;
    assert_eq!(idx2val.n, num_idx * num_vdim);
    assert_eq!(onode2idx_tree.n % num_link, 0);
    assert_eq!(onode2aggval.n, onode2idx_tree.n / num_link * num_vdim);
    launch(stream, MODULE, "aggregate", num_idx, |b| {
        b.arg_u32(num_idx as u32);
        b.arg_u32(num_vdim as u32);
        b.arg_dptr(idx2val.dptr);
        b.arg_dptr(idx2onode.dptr);
        b.arg_u32(num_link as u32);
        b.arg_dptr(onode2idx_tree.dptr);
        b.arg_dptr(onode2aggval.dptr);
    })
}

#[test]
fn test_octree() {
    use crate::test_util::*;
    use del_msh_cpu::quad_oct_tree as cpu_tree;
    let (num_dim, max_depth, num_link, num_vdim) = (3, 10, 9, 2);
    let idx2morton = {
        let vtx2xyz = random3(1000, 0);
        let mut vtx2morton: Vec<u32> = vtx2xyz
            .iter()
            .map(|p| p.map(|v| v * 0.5 + 0.5))
            .map(|p| del_msh_cpu::mortons::morton_code3(p[0], p[1], p[2]))
            .collect();
        vtx2morton.sort();
        vtx2morton.dedup();
        vtx2morton
    };
    let num_idx = idx2morton.len();
    let num_bnode = num_idx - 1;
    let mut bnode2idx_tree = vec![[0u32; 3]; num_bnode];
    let mut bnode2depth = vec![0u32; num_bnode];
    cpu_tree::binary_radix_tree_and_depth(
        &idx2morton,
        num_dim,
        max_depth,
        &mut bnode2idx_tree,
        &mut bnode2depth,
    );
    let mut bnode2onode = vec![0u32; num_bnode];
    let mut idx2bnode = vec![0u32; num_idx];
    cpu_tree::bnode2onode_and_idx2bnode(
        &bnode2idx_tree,
        &bnode2depth,
        &mut bnode2onode,
        &mut idx2bnode,
    );
    let (onodes, onode2center, onode2depth, idx2onode, idx2center) =
        cpu_tree::construct_octree(&idx2morton, max_depth);
    let num_onode = onodes.len();
    let idx2val = random(num_idx * num_vdim, 1);
    let mut onode2aggval = vec![0f32; num_onode * num_vdim];
    cpu_tree::aggregate(
        num_vdim,
        &idx2val,
        &idx2onode,
        num_link,
        onodes.as_flattened(),
        &mut onode2aggval,
    );
    with_stream(|stream| {
        let d_idx2morton = gpu(&idx2morton);
        let d_bnode2idx_tree = CuVecMut::with_capacity(num_bnode).unwrap();
        let d_bnode2depth = CuVecMut::with_capacity(num_bnode).unwrap();
        binary_radix_tree_and_depth(
            stream,
            &d_idx2morton,
            num_dim,
            max_depth,
            &d_bnode2idx_tree,
            &d_bnode2depth,
        )
        .unwrap();
        assert_eq!(cpu(&d_bnode2idx_tree), bnode2idx_tree);
        assert_eq!(cpu(&d_bnode2depth), bnode2depth);
        let d_bnode2onode = CuVecMut::with_capacity(num_bnode).unwrap();
        let d_idx2bnode = CuVecMut::with_capacity(num_idx).unwrap();
        bnode2onode_and_idx2bnode(
            stream,
            &d_bnode2idx_tree,
            &d_bnode2depth,
            &d_bnode2onode,
            &d_idx2bnode,
        )
        .unwrap();
        assert_eq!(cpu(&d_bnode2onode), bnode2onode);
        assert_eq!(cpu(&d_idx2bnode), idx2bnode);
        let d_onodes = gpu(&vec![u32::MAX; num_onode * num_link]);
        let d_onode2depth = CuVecMut::alloc_zeros(num_onode, stream).unwrap();
        let d_onode2center = CuVecMut::with_capacity(num_onode * num_dim).unwrap();
        let d_idx2onode = CuVecMut::with_capacity(num_idx).unwrap();
        let d_idx2center = CuVecMut::with_capacity(num_idx * num_dim).unwrap();
        make_tree_from_binary_radix_tree(
            stream,
            num_dim,
            &d_bnode2idx_tree,
            &d_bnode2onode,
            &d_bnode2depth,
            &d_idx2bnode,
            &d_idx2morton,
            max_depth,
            &d_onodes,
            &d_onode2depth,
            &d_onode2center,
            &d_idx2onode,
            &d_idx2center,
        )
        .unwrap();
        assert_eq!(cpu(&d_onodes), onodes.as_flattened());
        assert_eq!(cpu(&d_onode2depth), onode2depth);
        assert_eq!(cpu(&d_onode2center), onode2center.as_flattened());
        assert_eq!(cpu(&d_idx2onode), idx2onode);
        assert_eq!(cpu(&d_idx2center), idx2center.as_flattened());
        let d_onode2aggval = CuVecMut::alloc_zeros(num_onode * num_vdim, stream).unwrap();
        aggregate(
            stream,
            num_vdim,
            &gpu(&idx2val),
            &d_idx2onode,
            num_link,
            &d_onodes,
            &d_onode2aggval,
        )
        .unwrap();
        assert_close(&cpu(&d_onode2aggval), &onode2aggval, 1.0e-5);
    });
}
