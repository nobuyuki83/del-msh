/// Given face `i_face` of tet `vtxs_i`, find the local face index on `j_tet` that shares the same
/// three vertices. Matching is done by vertex-index sum, so vertex order does not matter.
pub fn find_adjacent_face_index(
    vtxs_i: &[usize; 4],
    i_face: usize,
    j_tet: usize,
    tet2vtx: &[[usize; 4]],
    face2idx: &[usize],
    idx2node: &[usize],
) -> usize {
    let iv0 = vtxs_i[idx2node[face2idx[i_face]]];
    let iv1 = vtxs_i[idx2node[face2idx[i_face] + 1]];
    let iv2 = vtxs_i[idx2node[face2idx[i_face] + 2]];
    let i_sum = iv0 + iv1 + iv2;
    assert_ne!(iv0, iv1);
    assert_ne!(iv0, iv2);
    let vtxs_j = &tet2vtx[j_tet];
    for j_face in 0..4 {
        let jv0 = vtxs_j[idx2node[face2idx[j_face]]];
        let jv1 = vtxs_j[idx2node[face2idx[j_face] + 1]];
        let jv2 = vtxs_j[idx2node[face2idx[j_face] + 2]];
        let j_sum = jv0 + jv1 + jv2;
        if i_sum == j_sum {
            return j_face;
        }
    }
    dbg!(iv0, iv1, iv2, &vtxs_j);
    panic!();
}

/// Logically delete `i_tet` from the mesh: severs all adjacency links to its neighbours in
/// `tet2tet` (both sides) and overwrites its vertex slots in `tet2vtx` with `usize::MAX`.
pub fn remove(i_tet: usize, tet2tet: &mut [usize], tet2vtx: &mut [[usize; 4]]) {
    for i2_node in 0..4 {
        let k_tet = tet2tet[i_tet * 4 + i2_node];
        if k_tet == usize::MAX {
            continue;
        }
        let k2_node = find_adjacent_face_index(
            &tet2vtx[i_tet],
            i2_node,
            k_tet,
            tet2vtx,
            &del_geo_core::tet::FACE2IDX,
            &del_geo_core::tet::IDX2NODE,
        );
        tet2tet[i_tet * 4 + i2_node] = usize::MAX;
        tet2tet[k_tet * 4 + k2_node] = usize::MAX;
    }
    tet2vtx[i_tet].iter_mut().for_each(|v| *v = usize::MAX);
}

/// Candidate for collapsing two adjacent boundary tets into a single pyramid.
/// `i0_node` is the boundary face node of `i_tet`; `i1_node` / `j0_node` identify the shared
/// interior apex vertex.
#[derive(Debug, Clone)]
struct MergeTwoTetsIntoPrm {
    i_tet: usize,
    i0_node: usize,
    i1_node: usize,
    j_tet: usize,
    j0_node: usize,
}

impl MergeTwoTetsIntoPrm {
    /// Returns the 5 vertex indices of the pyramid formed by merging the two tets.
    /// Winding: [base quad (k0,k3,k2,k1), apex k4].
    fn prism_vtxs(&self, tet2vtx: &[[usize; 4]]) -> [usize; 5] {
        use del_geo_core::tet::{FACE2IDX, IDX2NODE};
        let (i_tet, j_tet, i0_node, i1_node, j0_node) = (
            self.i_tet,
            self.j_tet,
            self.i0_node,
            self.i1_node,
            self.j0_node,
        );
        let k4_vtx = tet2vtx[i_tet][i0_node];
        assert_eq!(tet2vtx[j_tet][j0_node], k4_vtx);
        let k0_vtx = tet2vtx[i_tet][i1_node];
        let i0_nofa = (0..3)
            .find(|i| IDX2NODE[FACE2IDX[i0_node] + i] == i1_node)
            .unwrap();
        let i2_node = IDX2NODE[FACE2IDX[i0_node] + (i0_nofa + 1) % 3];
        let i3_node = IDX2NODE[FACE2IDX[i0_node] + (i0_nofa + 2) % 3];
        let j1_node = find_adjacent_face_index(
            &tet2vtx[i_tet],
            i1_node,
            j_tet,
            tet2vtx,
            &FACE2IDX,
            &IDX2NODE,
        );
        let k1_vtx = tet2vtx[i_tet][i2_node];
        let k2_vtx = tet2vtx[j_tet][j1_node];
        let k3_vtx = tet2vtx[i_tet][i3_node];
        [k0_vtx, k3_vtx, k2_vtx, k1_vtx, k4_vtx]
    }
}

/// Scan boundary tet pairs and greedily merge those whose resulting pyramid has a better
/// condition number (>1.3×) than both source tets. Returns `(pyrmd2vtx, consumed_tets)` where
/// `pyrmd2vtx` is a flat list of 5-vertex pyramids and `consumed_tets` is the set of tet indices
/// that were absorbed. Each tet is used at most once.
pub fn make_pyramids_on_boundary(
    tet2vtx: &[[usize; 4]],
    tet2tet: &[usize],
    vtx2xyz: &[[f64; 3]],
) -> (Vec<[usize; 5]>, Vec<[usize; 2]>) {
    let num_tet = tet2vtx.len();
    let mut cands: Vec<MergeTwoTetsIntoPrm> = vec![];
    for i_tet in 0..num_tet {
        let cands_i: Vec<MergeTwoTetsIntoPrm> = (0..4)
            .flat_map(|i0_node| {
                if tet2tet[i_tet * 4 + i0_node] != usize::MAX {
                    return None;
                }
                let i0_vtx = tet2vtx[i_tet][i0_node];
                let res = (0..3)
                    .filter_map(|i| {
                        let i1_node = (i0_node + i) % 4;
                        let j_tet = tet2tet[i_tet * 4 + i1_node];
                        if j_tet == usize::MAX {
                            return None;
                        }
                        let j0_node = (0..4).find(|&i| tet2vtx[j_tet][i] == i0_vtx).unwrap();
                        if tet2tet[j_tet * 4 + j0_node] != usize::MAX {
                            return None;
                        }
                        Some(MergeTwoTetsIntoPrm {
                            i_tet,
                            i0_node,
                            i1_node,
                            j_tet,
                            j0_node,
                        })
                    })
                    .collect::<Vec<MergeTwoTetsIntoPrm>>();
                Some(res)
            })
            .flatten()
            .collect();
        cands.extend_from_slice(&cands_i);
    }

    let cands: Vec<_> = cands
        .into_iter()
        .filter(|cand| {
            let ci = {
                let i_tet = cand.i_tet;
                let p0i = &vtx2xyz[tet2vtx[i_tet][0]];
                let p1i = &vtx2xyz[tet2vtx[i_tet][1]];
                let p2i = &vtx2xyz[tet2vtx[i_tet][2]];
                let p3i = &vtx2xyz[tet2vtx[i_tet][3]];
                1.0 / del_geo_core::tet::condition_number(p0i, p1i, p2i, p3i).unwrap()
            };
            let cj = {
                let j_tet = cand.j_tet;
                let p0j = &vtx2xyz[tet2vtx[j_tet][0]];
                let p1j = &vtx2xyz[tet2vtx[j_tet][1]];
                let p2j = &vtx2xyz[tet2vtx[j_tet][2]];
                let p3j = &vtx2xyz[tet2vtx[j_tet][3]];
                1.0 / del_geo_core::tet::condition_number(p0j, p1j, p2j, p3j).unwrap()
            };
            let c_new = {
                let pnode2vtx = cand.prism_vtxs(tet2vtx);
                let p0 = &vtx2xyz[pnode2vtx[0]];
                let p1 = &vtx2xyz[pnode2vtx[1]];
                let p2 = &vtx2xyz[pnode2vtx[2]];
                let p3 = &vtx2xyz[pnode2vtx[3]];
                let p4 = &vtx2xyz[pnode2vtx[4]];
                use del_geo_core::pyramid::jacobian_determinant_and_conditiona_number as djac_cnd;
                let (d0, c0) = djac_cnd(p0, p1, p2, p3, p4, &[0.5, 0.5, 0.5]).unwrap();
                let (d1, c1) = djac_cnd(p0, p1, p2, p3, p4, &[0.5, 0.5, 0.0]).unwrap();
                let (d2, c2) = djac_cnd(p0, p1, p2, p3, p4, &[0.0, 0.0, 0.0]).unwrap();
                let (d3, c3) = djac_cnd(p0, p1, p2, p3, p4, &[1.0, 0.0, 0.0]).unwrap();
                let (d4, c4) = djac_cnd(p0, p1, p2, p3, p4, &[1.0, 1.0, 0.0]).unwrap();
                let (d5, c5) = djac_cnd(p0, p1, p2, p3, p4, &[0.0, 1.0, 0.0]).unwrap();
                let (c0, c1, c2, c3, c4, c5) =
                    (1.0 / c0, 1.0 / c1, 1.0 / c2, 1.0 / c3, 1.0 / c4, 1.0 / c5);
                let dmin = [d0, d1, d2, d3, d4, d5]
                    .iter()
                    .copied()
                    .min_by(|x, y| x.total_cmp(y));
                dmin.filter(|&d| d > 0.0).and_then(|_| {
                    [c0, c1, c2, c3, c4, c5]
                        .iter()
                        .copied()
                        .min_by(|x, y| x.total_cmp(y))
                })
            };
            //
            let c_old = ci.min(cj);
            c_new.is_some_and(|c| c > c_old * 1.3)
        })
        .collect();
    dbg!(cands.len());

    let mut seen = std::collections::HashSet::<usize>::new();
    let mut pyrmd2vtx: Vec<[usize; 5]> = vec![];
    let mut consumed: Vec<[usize; 2]> = vec![];
    for cand in &cands {
        let i_tet = cand.i_tet;
        let j_tet = cand.j_tet;
        if seen.contains(&i_tet) || seen.contains(&j_tet) {
            continue;
        }
        let pnode2vtx = cand.prism_vtxs(tet2vtx);
        pyrmd2vtx.push(pnode2vtx);
        consumed.push([i_tet, j_tet]);
        seen.insert(i_tet);
        seen.insert(j_tet);
    }
    (pyrmd2vtx, consumed)
}

/// Panic if `tet2vtx`, `tet2tet` and `vtx2tet` are not consistent with each other
///
/// * `tet2tet` - index of the tetrahedron adjacent at the face opposite to each node
///   (`usize::MAX` on the boundary)
/// * `vtx2tet` - index of one of the tetrahedra around each vertex (`usize::MAX` if unreferenced)
pub fn assert_consistency(tet2vtx: &[[usize; 4]], tet2tet: &[[usize; 4]], vtx2tet: &[usize]) {
    use del_geo_core::tet::IDX2NODE;
    assert_eq!(tet2vtx.len(), tet2tet.len());
    let face2vtx = |i_tet: usize, i_face: usize| -> [usize; 3] {
        std::array::from_fn(|i| tet2vtx[i_tet][IDX2NODE[i_face * 3 + i]])
    };
    let mut is_referenced = vec![false; vtx2tet.len()];
    for i_tet in 0..tet2vtx.len() {
        for i_node in 0..4 {
            let i_vtx = tet2vtx[i_tet][i_node];
            is_referenced[i_vtx] = true;
            assert!(!tet2vtx[i_tet][..i_node].contains(&i_vtx));
            let j_tet = tet2tet[i_tet][i_node];
            if j_tet == usize::MAX {
                continue;
            }
            let j_face = tet2tet[j_tet].iter().position(|&k| k == i_tet).unwrap();
            // the shared face has the opposite orientations
            let [i0, i1, i2] = face2vtx(i_tet, i_node);
            let f = face2vtx(j_tet, j_face);
            assert!(f == [i0, i2, i1] || f == [i2, i1, i0] || f == [i1, i0, i2]);
        }
    }
    for (i_vtx, &i_tet) in vtx2tet.iter().enumerate() {
        assert_eq!(is_referenced[i_vtx], i_tet != usize::MAX);
        assert!(i_tet == usize::MAX || tet2vtx[i_tet].contains(&i_vtx));
    }
}

/// Make the arrays for the dynamic change of the topology
///
/// # Return
/// `(tet2tet, vtx2tet)` (see [`assert_consistency`])
pub fn tet2tet_and_vtx2tet(
    tet2vtx: &[[usize; 4]],
    num_vtx: usize,
) -> (Vec<[usize; 4]>, Vec<usize>) {
    use del_geo_core::tet::{FACE2IDX, IDX2NODE};
    let tet2tet = crate::elem2elem::from_uniform_mesh(tet2vtx, &FACE2IDX, &IDX2NODE, num_vtx);
    let mut vtx2tet = vec![usize::MAX; num_vtx];
    for (i_tet, node2vtx) in tet2vtx.iter().enumerate() {
        node2vtx.iter().for_each(|&i_vtx| vtx2tet[i_vtx] = i_tet);
    }
    (tet2tet, vtx2tet)
}

/// Replace a set of tetrahedra with another set that fills the same region
///
/// This is the only operation on the topology that the insertion of a point and the flips need.
///
/// * `cavity` - indices of the tetrahedra to be removed
/// * `new2vtx` - vertices of the new tetrahedra
///
/// The new tetrahedra take over the indices of the removed ones. If there are fewer of them, the
/// last tetrahedra are moved so that the indices are contiguous.
///
/// Panic if the faces on the boundary of the two sets are different, where the mesh is unchanged.
///
/// # Return
/// indices of the new tetrahedra
pub fn replace_tets(
    cavity: &[usize],
    new2vtx: &[[usize; 4]],
    tet2vtx: &mut Vec<[usize; 4]>,
    tet2tet: &mut Vec<[usize; 4]>,
    vtx2tet: &mut [usize],
) -> Vec<usize> {
    use del_geo_core::tet::IDX2NODE;
    let sorted_face = |node2vtx: &[usize; 4], i_face: usize| {
        let mut f: [usize; 3] = std::array::from_fn(|i| node2vtx[IDX2NODE[i_face * 3 + i]]);
        f.sort_unstable();
        f
    };
    let mut cavity = cavity.to_vec();
    cavity.sort_unstable();
    let num_tet = tet2vtx.len();
    let mut new2tet: Vec<usize> = (0..new2vtx.len())
        .map(|i_new| match cavity.get(i_new) {
            Some(&i_tet) => i_tet,
            None => num_tet + i_new - cavity.len(),
        })
        .collect();
    // connect the new tetrahedra with each other
    let mut new2adj = vec![[usize::MAX; 4]; new2vtx.len()];
    let mut face2new = std::collections::HashMap::<[usize; 3], (usize, usize)>::new();
    for (i_new, node2vtx) in new2vtx.iter().enumerate() {
        for i_face in 0..4 {
            let face = sorted_face(node2vtx, i_face);
            if let Some((j_new, j_face)) = face2new.remove(&face) {
                new2adj[i_new][i_face] = new2tet[j_new];
                new2adj[j_new][j_face] = new2tet[i_new];
            } else {
                face2new.insert(face, (i_new, i_face));
            }
        }
    }
    // connect the new tetrahedra with the outside
    let mut outer = vec![]; // (tetrahedron, face, adjacent tetrahedron)
    for &i_tet in &cavity {
        for i_face in 0..4 {
            let j_tet = tet2tet[i_tet][i_face];
            if cavity.binary_search(&j_tet).is_ok() {
                continue;
            }
            let (i_new, i_face_new) = face2new
                .remove(&sorted_face(&tet2vtx[i_tet], i_face))
                .expect("the new tetrahedra do not have a face on the boundary");
            new2adj[i_new][i_face_new] = j_tet;
            if j_tet != usize::MAX {
                let j_face = tet2tet[j_tet].iter().position(|&k| k == i_tet).unwrap();
                outer.push((j_tet, j_face, new2tet[i_new]));
            }
        }
    }
    assert!(face2new.is_empty(), "a face is not on the boundary");
    // update the mesh
    for &i_tet in &cavity {
        for i_vtx in tet2vtx[i_tet] {
            vtx2tet[i_vtx] = usize::MAX;
        }
    }
    tet2vtx.resize(num_tet + new2vtx.len().saturating_sub(cavity.len()), [0; 4]);
    tet2tet.resize(tet2vtx.len(), [usize::MAX; 4]);
    for (j_tet, j_face, i_tet) in outer {
        tet2tet[j_tet][j_face] = i_tet;
    }
    for (i_new, &i_tet) in new2tet.iter().enumerate() {
        tet2vtx[i_tet] = new2vtx[i_new];
        tet2tet[i_tet] = new2adj[i_new];
        for i_vtx in new2vtx[i_new] {
            vtx2tet[i_vtx] = i_tet;
        }
    }
    // delete the unused tetrahedra from the last, so that the one moved is always a valid one
    for &i_tet in cavity.iter().skip(new2vtx.len()).rev() {
        let l_tet = tet2vtx.len() - 1;
        delete_isolated_tet(i_tet, tet2vtx, tet2tet, vtx2tet);
        for j_tet in new2tet.iter_mut().filter(|j_tet| **j_tet == l_tet) {
            *j_tet = i_tet;
        }
    }
    new2tet
}

/// Tetrahedra around an edge
pub struct EdgeRing {
    /// vertices at the start and the end of the edge
    pub edge2vtx: [usize; 2],
    /// tetrahedra around the edge. They are counter-clockwise around the direction of the edge
    pub tets: Vec<usize>,
    /// Vertices opposite to the edge. The vertices of `tets[i]` are `edge2vtx`, `vtxs[i]`, and
    /// `vtxs[(i + 1) % vtxs.len()]`, and its volume is positive in this order
    pub vtxs: Vec<usize>,
}

/// Find the tetrahedra around the edge of a tetrahedron
///
/// The edge is from the node `i_node` to the node `j_node` of `i_tet`.
/// `None` if the edge is on the boundary.
pub fn edge_ring(
    i_tet: usize,
    i_node: usize,
    j_node: usize,
    tet2vtx: &[[usize; 4]],
    tet2tet: &[[usize; 4]],
) -> Option<EdgeRing> {
    use del_geo_core::tet::IDX2NODE;
    assert_ne!(i_node, j_node);
    let edge2vtx = [tet2vtx[i_tet][i_node], tet2vtx[i_tet][j_node]];
    let mut tets = vec![];
    let mut vtxs = vec![];
    let mut j_tet = i_tet;
    loop {
        // node indices such that the volume of `[n0, n1, n2, n3]` is positive
        let n0 = tet2vtx[j_tet].iter().position(|&i| i == edge2vtx[0])?;
        let face = &IDX2NODE[n0 * 3..n0 * 3 + 3];
        let k = face
            .iter()
            .position(|&n| tet2vtx[j_tet][n] == edge2vtx[1])?;
        let n2 = face[(k + 1) % 3];
        tets.push(j_tet);
        vtxs.push(tet2vtx[j_tet][n2]);
        j_tet = tet2tet[j_tet][n2];
        if j_tet == i_tet {
            return Some(EdgeRing {
                edge2vtx,
                tets,
                vtxs,
            });
        }
        if j_tet == usize::MAX {
            return None;
        }
    }
}

/// Delete a tetrahedron that no other tetrahedron and no vertex refers to.
/// The last tetrahedron is moved to the index of the deleted tetrahedron.
fn delete_isolated_tet(
    i_tet: usize,
    tet2vtx: &mut Vec<[usize; 4]>,
    tet2tet: &mut Vec<[usize; 4]>,
    vtx2tet: &mut [usize],
) {
    let l_tet = tet2vtx.len() - 1;
    tet2vtx.swap_remove(i_tet);
    tet2tet.swap_remove(i_tet);
    if i_tet == l_tet {
        return;
    }
    for i_vtx in tet2vtx[i_tet] {
        if vtx2tet[i_vtx] == l_tet {
            vtx2tet[i_vtx] = i_tet;
        }
    }
    for j_tet in tet2tet[i_tet] {
        if j_tet != usize::MAX {
            let j_face = tet2tet[j_tet].iter().position(|&k| k == l_tet).unwrap();
            tet2tet[j_tet][j_face] = i_tet;
        }
    }
}
