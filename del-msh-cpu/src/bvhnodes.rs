/// mark child of bvh nodes for assertion purpose
/// `elem2flag` will be incremented
pub fn mark_child<INDEX>(node2elem_btree: &[[INDEX; 3]], i_node: usize, elem2flag: &mut [usize])
where
    INDEX: num_traits::PrimInt + num_traits::AsPrimitive<usize>,
{
    assert!(i_node < node2elem_btree.len());
    if node2elem_btree[i_node][2] == INDEX::max_value() {
        // leaf
        let in0: usize = node2elem_btree[i_node][1].as_();
        assert!(in0 < elem2flag.len(), "{} {}", in0, elem2flag.len());
        elem2flag[in0] += 1;
        return;
    }
    let in0 = node2elem_btree[i_node][1].as_();
    let in1 = node2elem_btree[i_node][2].as_();
    mark_child(node2elem_btree, in0, elem2flag);
    mark_child(node2elem_btree, in1, elem2flag);
}

pub fn check_bvh_topology<INDEX>(node2elem_btree: &[[INDEX; 3]], num_elem: usize)
where
    INDEX: num_traits::PrimInt + num_traits::AsPrimitive<usize> + std::fmt::Debug,
{
    let mut elem2cnt = vec![0usize; num_elem];
    mark_child(node2elem_btree, 0, &mut elem2cnt);
    assert_eq!(elem2cnt, vec!(1usize; num_elem));
    {
        for i_elem in 0..num_elem {
            let i_node = num_elem - 1 + i_elem;
            assert_eq!(node2elem_btree[i_node][2], INDEX::max_value());
        }
    }
}
