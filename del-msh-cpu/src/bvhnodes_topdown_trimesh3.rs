use num_traits::AsPrimitive;

fn dominant_direction_pca<Real>(
    remaining_elems: &[usize],
    elem2center: &[[Real; 3]],
) -> ([Real; 3], [Real; 3])
where
    Real: num_traits::Float + 'static + Copy,
    usize: AsPrimitive<Real>,
{
    use del_geo_core::vec3::Vec3;
    let mut org = [Real::zero(); 3];
    for &i_tri in remaining_elems {
        // center of the gravity of list
        org.add_in_place(&elem2center[i_tri]);
    }
    org.scale_in_place(Real::one() / remaining_elems.len().as_());
    let mut cov = [Real::zero(); 9];
    for &i_tri in remaining_elems {
        let v = elem2center[i_tri].sub(&org);
        let cov0 = &del_geo_core::mat3_col_major::from_scaled_outer_product(Real::one(), &v, &v);
        cov = del_geo_core::mat3_col_major::add(&cov, cov0);
    }
    let mut dir = [Real::one(), Real::one(), Real::one()];
    for _ in 0..10 {
        // power method to find the max eigen value/vector
        dir = del_geo_core::mat3_col_major::mult_vec(&cov, &dir);
        dir = dir.normalize();
    }
    (org, dir)
}

#[allow(dead_code)]
fn dominant_direction_aabb(remaining_elems: &[usize], elem2center: &[f32]) -> ([f32; 3], [f32; 3]) {
    let aabb =
        crate::vtx2xyz::aabb3_indexed(remaining_elems, elem2center.as_chunks::<3>().0, 1.0e-6);
    let lenx = aabb[3] - aabb[0];
    let leny = aabb[4] - aabb[1];
    let lenz = aabb[5] - aabb[2];
    let mut dir = [0f32; 3]; // longest direction of AABB
    if lenx > leny && lenx > lenz {
        dir[0] = 1.;
    }
    if leny > lenz && leny > lenx {
        dir[1] = 1.;
    }
    if lenz > lenx && lenz > leny {
        dir[2] = 1.;
    }
    let org = [
        (aabb[0] + aabb[3]) * 0.5,
        (aabb[1] + aabb[4]) * 0.5,
        (aabb[2] + aabb[5]) * 0.5,
    ];
    (org, dir)
}

fn divide_list_of_elements<Real, const NFACE: usize>(
    i_node_root: usize,
    elem2node: &mut [usize],
    node2elem_btree: &mut Vec<[usize; 3]>,
    remaining_elems: &[usize],
    elem2elem: &[[usize; NFACE]],
    elem2center: &[[Real; 3]],
) where
    Real: num_traits::Float + Copy + 'static,
    usize: AsPrimitive<Real>,
    f64: AsPrimitive<Real>,
{
    use del_geo_core::vec3::Vec3;
    let i_node_child0 = node2elem_btree.len();
    let i_node_child1 = i_node_child0 + 1;
    node2elem_btree.resize(node2elem_btree.len() + 2, [usize::MAX; 3]);
    node2elem_btree[i_node_child0][0] = i_node_root;
    node2elem_btree[i_node_child1][0] = i_node_root;
    node2elem_btree[i_node_root][1] = i_node_child0;
    node2elem_btree[i_node_root][2] = i_node_child1;
    let list_ch0 = {
        let mut list_ch0 = vec![0_usize; 0];
        if remaining_elems.len() == 2 {
            let i_tri0 = remaining_elems[0];
            list_ch0.push(i_tri0);
            elem2node[i_tri0] = i_node_child0;
        } else {
            // extract the triangles in the child node 0
            assert!(remaining_elems.len() > 1);
            let (org, mut dir) = dominant_direction_pca(remaining_elems, elem2center);
            let i_elem_ker = {
                // pick one element
                let mut i_elem_ker = usize::MAX;
                for &i_elem in remaining_elems {
                    let cntr = &elem2center[i_elem];
                    let det0 = cntr.sub(&org).dot(&dir);
                    if det0.abs() < 1.0e-10f64.as_() {
                        continue;
                    }
                    if det0 < Real::zero() {
                        dir = dir.scale(-Real::one());
                    }
                    i_elem_ker = i_elem;
                    break;
                }
                i_elem_ker
            };
            // triangles connected to `itri_ker` and in the direction of `dir`
            elem2node[i_elem_ker] = i_node_child0;
            list_ch0.push(i_elem_ker);
            let mut elem_stack = vec![0_usize; 0];
            elem_stack.push(i_elem_ker);
            while let Some(itri0) = elem_stack.pop() {
                for &j_elem in elem2elem[itri0].iter() {
                    if j_elem == usize::MAX {
                        continue;
                    }
                    if elem2node[j_elem] != i_node_root {
                        continue;
                    }
                    let cntr = &elem2center[j_elem];
                    if cntr.sub(&org).dot(&dir) < Real::zero() {
                        continue;
                    }
                    elem_stack.push(j_elem);
                    elem2node[j_elem] = i_node_child0;
                    list_ch0.push(j_elem);
                }
            }
        }
        list_ch0
    };
    assert!(!list_ch0.is_empty());
    // extract the triangles in child node １
    // exclude the triangles that is included in the child node 0
    let mut list_ch1 = vec![0_usize; 0];
    for &i_tri in remaining_elems {
        if elem2node[i_tri] == i_node_child0 {
            continue;
        }
        assert_eq!(elem2node[i_tri], i_node_root);
        elem2node[i_tri] = i_node_child1;
        list_ch1.push(i_tri);
    }
    assert!(!list_ch1.is_empty());
    // ---------------------------
    if list_ch0.len() == 1 {
        node2elem_btree[i_node_child0][1] = list_ch0[0];
        node2elem_btree[i_node_child0][2] = usize::MAX;
    } else {
        // subdivide child node 0
        divide_list_of_elements(
            i_node_child0,
            elem2node,
            node2elem_btree,
            &list_ch0,
            elem2elem,
            elem2center,
        );
    }
    // -----------------------------
    if list_ch1.len() == 1 {
        node2elem_btree[i_node_child1][1] = list_ch1[0];
        node2elem_btree[i_node_child1][2] = usize::MAX;
    } else {
        // subdivide the child node 1
        divide_list_of_elements(
            i_node_child1,
            elem2node,
            node2elem_btree,
            &list_ch1,
            elem2elem,
            elem2center,
        );
    }
}

pub fn from_uniform_mesh_with_elem2elem_elem2center<Real, const NFACE: usize>(
    elem2elem: &[[usize; NFACE]],
    elem2center: &[[Real; 3]],
) -> Vec<[usize; 3]>
where
    Real: num_traits::Float + Copy + 'static,
    usize: AsPrimitive<Real>,
    f64: AsPrimitive<Real>,
{
    let nelem = elem2center.len();
    let remaining_elems: Vec<usize> = (0..nelem).collect();
    let mut elem2node = vec![0; nelem];
    let mut node2elem_btree = vec![[usize::MAX; 3]; 1];
    divide_list_of_elements(
        0,
        &mut elem2node,
        &mut node2elem_btree,
        &remaining_elems,
        elem2elem,
        elem2center,
    );
    node2elem_btree
}

pub fn from_triangle_mesh<Real>(tri2vtx: &[[usize; 3]], vtx2xyz: &[[Real; 3]]) -> Vec<[usize; 3]>
where
    Real: num_traits::Float + std::ops::AddAssign + 'static + Copy,
    f64: AsPrimitive<Real>,
    usize: AsPrimitive<Real>,
{
    let tri2tri = crate::elem2elem::from_uniform_mesh::<usize, 3, 3>(
        tri2vtx,
        &del_geo_core::tri::FACE2IDX,
        &del_geo_core::tri::IDX2NODE,
        vtx2xyz.len(),
    );
    let tri2center =
        crate::elem2center::from_uniform_mesh_as_points::<_, _, 3, 3>(tri2vtx, vtx2xyz);
    from_uniform_mesh_with_elem2elem_elem2center(&tri2tri, &tri2center)
}
