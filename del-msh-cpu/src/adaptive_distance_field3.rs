//! Adaptive distance field (ADF) on an octree.
//!
//! Each cell holds the distance values at its 8 corners. A cell is subdivided when the
//! distance values sampled at its 19 non-corner points (12 edge midpoints, 6 face centers
//! and the cell center) are not well approximated by the trilinear interpolation of the
//! corner values.
//!
//! Two builders produce the same tree (up to the order of the nodes):
//! * [`make_child_tree`]: depth-first recursion, evaluating the distance one point at a time.
//! * [`make_tree_level_by_level`]: breadth-first, evaluating all the distinct points of a
//!   level in one batch. This is the layout to port to the GPU.
//!
//! Both share the per-cell functions below ([`sample_positions`], [`lattice_values`],
//! [`need_child`], [`make_children`]).
//!
//! The values of a cell are stored on its 3x3x3 lattice: `lat2dist[i + 3 * j + 9 * k]` with
//! `i`, `j`, `k` in `{0, 1, 2}` meaning `{-hw, 0, +hw}` from the cell center along x, y, z.

pub trait SignedDistanceField3<Real> {
    fn sdf(&self, x: Real, y: Real, z: Real) -> Real;
}

#[derive(Clone, Debug)]
pub struct Node<Real>
where
    Real: num_traits::Float,
{
    cent: [Real; 3],        // セル中心座標
    hw: Real,               // half-width
    corner_dist: [Real; 8], // 8 コーナーの SDF 値
    child_idxs: [usize; 8], // 子ノードのインデックス (-1: なし)
}

impl<Real> Node<Real>
where
    Real: num_traits::Float,
{
    /// 8 頂点の SDF を一括で計算
    pub fn set_corner_dist<S: SignedDistanceField3<Real>>(&mut self, ct: &S) {
        let [cx, cy, cz] = self.cent;
        let hw = self.hw;
        self.corner_dist = [
            ct.sdf(cx - hw, cy - hw, cz - hw),
            ct.sdf(cx + hw, cy - hw, cz - hw),
            ct.sdf(cx + hw, cy + hw, cz - hw),
            ct.sdf(cx - hw, cy + hw, cz - hw),
            ct.sdf(cx - hw, cy - hw, cz + hw),
            ct.sdf(cx + hw, cy - hw, cz + hw),
            ct.sdf(cx + hw, cy + hw, cz + hw),
            ct.sdf(cx - hw, cy + hw, cz + hw),
        ];
    }
}

// ───────── per-cell functions shared by both builders ─────────

/// number of the non-corner sample points of a cell
pub const NUM_SAMPLE: usize = 19;

/// lattice coordinates `[i, j, k]` of the 8 corners, in the order of `del_geo_core::hex::HEX_SIGN`
pub const CORNER2LAT: [[usize; 3]; 8] = [
    [0, 0, 0],
    [2, 0, 0],
    [2, 2, 0],
    [0, 2, 0],
    [0, 0, 2],
    [2, 0, 2],
    [2, 2, 2],
    [0, 2, 2],
];

/// lattice coordinates `[i, j, k]` of the 19 non-corner sample points
pub const SAMPLE2LAT: [[usize; 3]; NUM_SAMPLE] = [
    // 12 edge midpoints
    [1, 0, 0],
    [2, 1, 0],
    [1, 2, 0],
    [0, 1, 0],
    [0, 0, 1],
    [2, 0, 1],
    [2, 2, 1],
    [0, 2, 1],
    [1, 0, 2],
    [2, 1, 2],
    [1, 2, 2],
    [0, 1, 2],
    // 6 face centers
    [1, 0, 1],
    [2, 1, 1],
    [1, 2, 1],
    [0, 1, 1],
    [1, 1, 0],
    [1, 1, 2],
    // cell center
    [1, 1, 1],
];

fn lat_index(lat: &[usize; 3]) -> usize {
    lat[0] + 3 * lat[1] + 9 * lat[2]
}

/// coordinates of a lattice point of the cell
fn lattice_position<Real: num_traits::Float>(
    cent: &[Real; 3],
    hw: Real,
    lat: &[usize; 3],
) -> [Real; 3] {
    std::array::from_fn(|d| match lat[d] {
        0 => cent[d] - hw,
        1 => cent[d],
        _ => cent[d] + hw,
    })
}

/// coordinates of the 19 sample points of the cell, in the order of [`SAMPLE2LAT`]
pub fn sample_positions<Real: num_traits::Float>(
    cent: &[Real; 3],
    hw: Real,
) -> [[Real; 3]; NUM_SAMPLE] {
    SAMPLE2LAT.map(|lat| lattice_position(cent, hw, &lat))
}

/// put the corner values and the sample values together on the 3x3x3 lattice
pub fn lattice_values<Real: num_traits::Float>(
    corner_dist: &[Real; 8],
    sample_dist: &[Real; NUM_SAMPLE],
) -> [Real; 27] {
    let mut lat2dist = [Real::zero(); 27];
    for (lat, &dist) in CORNER2LAT.iter().zip(corner_dist) {
        lat2dist[lat_index(lat)] = dist;
    }
    for (lat, &dist) in SAMPLE2LAT.iter().zip(sample_dist) {
        lat2dist[lat_index(lat)] = dist;
    }
    lat2dist
}

/// trilinear interpolation of the corner values at a lattice point:
/// the average of the corners that agree with `lat` on every axis where `lat` is not the middle
fn interpolate_corners<Real: num_traits::Float>(lat2dist: &[Real; 27], lat: &[usize; 3]) -> Real {
    let mut sum = Real::zero();
    let mut cnt = Real::zero();
    for corner in CORNER2LAT.iter() {
        if (0..3).all(|d| lat[d] == 1 || lat[d] == corner[d]) {
            sum = sum + lat2dist[lat_index(corner)];
            cnt = cnt + Real::one();
        }
    }
    sum / cnt
}

/// decide whether the cell (half-width `hw`) is subdivided, from the values on its lattice
pub fn need_child<Real>(hw: Real, min_hw: Real, max_hw: Real, lat2dist: &[Real; 27]) -> bool
where
    Real: num_traits::Float + 'static,
    f64: num_traits::AsPrimitive<Real>,
{
    use num_traits::AsPrimitive;
    let half: Real = 0.5.as_();
    // 上限を超えているので細分化
    if hw * half > max_hw {
        return true;
    }
    // 最小絶対距離が閾値より大きいならメッシュは無い
    let min_dist = SAMPLE2LAT
        .iter()
        .map(|lat| lat2dist[lat_index(lat)].abs())
        .fold(Real::infinity(), Real::min);
    if min_dist > hw * 1.8.as_() {
        return false;
    }
    if min_dist < min_hw {
        return true;
    }
    // 補間誤差チェック
    let tol = min_hw * 0.8.as_();
    SAMPLE2LAT
        .iter()
        .any(|lat| (lat2dist[lat_index(lat)] - interpolate_corners(lat2dist, lat)).abs() > tol)
}

/// the eight children of the cell; their corner values are taken from the parent's lattice
pub fn make_children<Real>(cent: &[Real; 3], hw: Real, lat2dist: &[Real; 27]) -> [Node<Real>; 8]
where
    Real: num_traits::Float + 'static,
    f64: num_traits::AsPrimitive<Real>,
{
    use del_geo_core::vec3::Vec3;
    use num_traits::AsPrimitive;
    let hw_child = hw * 0.5.as_();
    std::array::from_fn(|i_child| {
        let base = CORNER2LAT[i_child].map(|v| v / 2); // 0 or 1 along each axis
        let offset = del_geo_core::vec3::cast::<f64, Real>(&del_geo_core::hex::HEX_SIGN[i_child]);
        Node {
            cent: offset.scale(hw_child).add(cent),
            hw: hw_child,
            corner_dist: CORNER2LAT.map(|c| {
                lat2dist[lat_index(&[base[0] + c[0] / 2, base[1] + c[1] / 2, base[2] + c[2] / 2])]
            }),
            child_idxs: [usize::MAX; 8],
        }
    })
}

// ───────── depth-first builder ─────────

/// 必要に応じて 8 分木を細分化
pub fn make_child_tree<Real, S: SignedDistanceField3<Real>>(
    ct: &S,
    nodes: &mut Vec<Node<Real>>, // 生成した子ノードを push するバッファ
    i_node: usize,
    min_hw: Real,
    max_hw: Real,
) where
    Real: num_traits::Float + 'static,
    f64: num_traits::AsPrimitive<Real>,
{
    let half = Real::one() / (Real::one() + Real::one());
    // 早期終了: これ以上細かくできない
    if nodes[i_node].hw * half < min_hw {
        nodes[i_node].child_idxs[0] = usize::MAX;
        return;
    }
    let cent = nodes[i_node].cent;
    let hw = nodes[i_node].hw;
    // 辺・面・中心の SDF を計算
    let sample_dist = sample_positions(&cent, hw).map(|p| ct.sdf(p[0], p[1], p[2]));
    let lat2dist = lattice_values(&nodes[i_node].corner_dist, &sample_dist);
    if !need_child(hw, min_hw, max_hw, &lat2dist) {
        nodes[i_node].child_idxs[0] = usize::MAX; // 分割不要
        return;
    }
    // 子ノード生成
    for (i_child, child) in make_children(&cent, hw, &lat2dist).into_iter().enumerate() {
        nodes[i_node].child_idxs[i_child] = nodes.len();
        nodes.push(child);
    }
    for j_node in nodes[i_node].child_idxs {
        make_child_tree(ct, nodes, j_node, min_hw, max_hw);
    }
}

// ───────── breadth-first (level-by-level) builder ─────────

/// Build the tree level by level from the root cell (`cent`, `hw`).
///
/// For each level, the sample points of all the cells are collected, the points shared by
/// neighboring cells are merged, and `eval` is called once with the distinct points. `eval`
/// must return the signed distance of each point, in the same order.
///
/// The nodes are stored in breadth-first order; `nodes[0]` is the root and the eight children
/// of a node are contiguous.
pub fn make_tree_level_by_level<Real, F>(
    cent: [Real; 3],
    hw: Real,
    min_hw: Real,
    max_hw: Real,
    mut eval: F,
) -> Vec<Node<Real>>
where
    Real: num_traits::Float + 'static + Send + Sync,
    f64: num_traits::AsPrimitive<Real>,
    F: FnMut(&[[Real; 3]]) -> Vec<Real>,
{
    use num_traits::AsPrimitive;
    use rayon::prelude::*;
    let root = {
        let corner_dist = eval(&CORNER2LAT.map(|lat| lattice_position(&cent, hw, &lat)));
        assert_eq!(corner_dist.len(), 8);
        Node {
            cent,
            hw,
            corner_dist: std::array::from_fn(|i| corner_dist[i]),
            child_idxs: [usize::MAX; 8],
        }
    };
    let x0 = cent.map(|c| c - hw); // min corner of the root cell
    let mut nodes = vec![root];
    let mut level2node: Vec<usize> = vec![0]; // nodes of the current level
    while !level2node.is_empty() {
        // all the nodes of a level have the same size
        let hw_level = nodes[level2node[0]].hw;
        if hw_level * 0.5.as_() < min_hw {
            break; // これ以上細かくできない (leaves already have child_idxs[0] == usize::MAX)
        }
        // step-1: integer key of every sample point on the lattice of this level
        //         (unit: hw_level, origin: x0). The keys are [z, y, x] so they sort in z-major order.
        let lsample2key: Vec<[u32; 3]> = level2node
            .par_iter()
            .flat_map_iter(|&i_node| {
                let node = &nodes[i_node];
                let lat0: [u32; 3] = std::array::from_fn(|d| {
                    num_traits::cast::<Real, u32>(((node.cent[d] - x0[d]) / hw_level).round())
                        .unwrap()
                        - 1
                });
                SAMPLE2LAT.map(|lat| [2, 1, 0].map(|d| lat0[d] + lat[d] as u32))
            })
            .collect();
        // step-2: merge the points shared by neighboring cells
        let (lsample2uniq, uniq2lsample) = {
            let mut key2lsample: Vec<([u32; 3], usize)> = lsample2key
                .iter()
                .enumerate()
                .map(|(i, &key)| (key, i))
                .collect();
            key2lsample.par_sort_unstable();
            let mut lsample2uniq = vec![0usize; lsample2key.len()];
            let mut uniq2lsample = Vec::<usize>::new();
            for (i, &(key, i_lsample)) in key2lsample.iter().enumerate() {
                if i == 0 || key != key2lsample[i - 1].0 {
                    uniq2lsample.push(i_lsample);
                }
                lsample2uniq[i_lsample] = uniq2lsample.len() - 1;
            }
            (lsample2uniq, uniq2lsample)
        };
        // step-3: evaluate the distance at the distinct points in one batch
        let uniq2xyz: Vec<[Real; 3]> = uniq2lsample
            .par_iter()
            .map(|&i_lsample| {
                let node = &nodes[level2node[i_lsample / NUM_SAMPLE]];
                lattice_position(&node.cent, node.hw, &SAMPLE2LAT[i_lsample % NUM_SAMPLE])
            })
            .collect();
        let uniq2dist = eval(&uniq2xyz);
        assert_eq!(uniq2dist.len(), uniq2xyz.len());
        // step-4: decide the subdivision of each cell and make the children
        let level2children: Vec<Option<[Node<Real>; 8]>> = level2node
            .par_iter()
            .enumerate()
            .map(|(i_level, &i_node)| {
                let node = &nodes[i_node];
                let sample_dist: [Real; NUM_SAMPLE] =
                    std::array::from_fn(|i| uniq2dist[lsample2uniq[i_level * NUM_SAMPLE + i]]);
                let lat2dist = lattice_values(&node.corner_dist, &sample_dist);
                need_child(node.hw, min_hw, max_hw, &lat2dist)
                    .then(|| make_children(&node.cent, node.hw, &lat2dist))
            })
            .collect();
        // step-5: append the children; they make the next level
        let mut next_level2node = vec![];
        for (&i_node, children) in level2node.iter().zip(level2children) {
            let Some(children) = children else {
                continue; // leaf
            };
            for (i_child, child) in children.into_iter().enumerate() {
                nodes[i_node].child_idxs[i_child] = nodes.len();
                next_level2node.push(nodes.len());
                nodes.push(child);
            }
        }
        level2node = next_level2node;
    }
    nodes
}

/// Signed distance at a point and its gradient, by the trilinear interpolation in the leaf cell.
///
/// The gradient is the exact derivative of the interpolated distance inside the leaf, so its norm is
/// only approximately one. Both are discontinuous between leaves of different sizes, by the order of
/// the approximation error of the tree.
///
/// * `nodes` - tree whose root is `nodes[0]`
///
/// # return
/// `(dist, grad)`, or `None` if the point is outside the root cell
pub fn distance_and_gradient<Real>(
    nodes: &[Node<Real>],
    pos: &[Real; 3],
) -> Option<(Real, [Real; 3])>
where
    Real: num_traits::Float,
{
    use del_geo_core::vec3::Vec3;
    let mut node = nodes.first()?;
    // written such that NaN is regarded as outside
    if !(0..3).all(|d| (pos[d] - node.cent[d]).abs() <= node.hw) {
        return None;
    }
    while node.child_idxs[0] != usize::MAX {
        // see `CORNER2LAT` for the order of the children
        let [x, y, z]: [bool; 3] = std::array::from_fn(|d| pos[d] >= node.cent[d]);
        let i_child = match (x, y) {
            (false, false) => 0,
            (true, false) => 1,
            (true, true) => 2,
            (false, true) => 3,
        } + if z { 4 } else { 0 };
        node = &nodes[node.child_idxs[i_child]];
    }
    let pco = pos.sub(&node.cent).scale(Real::one() / node.hw);
    let shape = del_geo_core::hex::shapefunc(&pco);
    let dndr = del_geo_core::hex::dndr(&pco);
    let mut dist = Real::zero();
    let mut grad = [Real::zero(); 3];
    for (i_corner, &corner_dist) in node.corner_dist.iter().enumerate() {
        dist = dist + shape[i_corner] * corner_dist;
        grad.add_in_place(&dndr[i_corner].scale(corner_dist / node.hw));
    }
    Some((dist, grad))
}

#[test]
fn hoge() {
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    //
    struct Sphere {}
    impl SignedDistanceField3<f64> for Sphere {
        fn sdf(&self, x: f64, y: f64, z: f64) -> f64 {
            0.33 - (x * x + y * y + z * z).sqrt()
        }
    }

    let sphere = Sphere {};
    let hw = 1.0;
    let cent = [0., 0., 0.];
    let corner_dist = {
        let mut corner_dist = [0f64; 8];
        for (i_node, dist) in corner_dist.iter_mut().enumerate() {
            let d = del_geo_core::hex::HEX_SIGN[i_node];
            use del_geo_core::vec3::Vec3;
            let pos = d.scale(hw).add(&cent);
            *dist = sphere.sdf(pos[0], pos[1], pos[2]);
        }
        corner_dist
    };
    let node0 = Node {
        hw,
        cent,
        child_idxs: [usize::MAX; 8],
        corner_dist,
    };
    let mut nodes = vec![node0];
    make_child_tree(&sphere, &mut nodes, 0, 0.05, 0.26);
    dbg!(nodes.len());

    let mut tri2xyz = vec![];
    for node in nodes {
        if node.child_idxs[0] != usize::MAX {
            continue;
        }
        del_geo_core::hex::iso_surface(&mut tri2xyz, node.cent, node.hw, &node.corner_dist);
    }
    // the iso-surface lies on the sphere
    assert!(!tri2xyz.is_empty());
    for p in &tri2xyz {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        assert!((r - 0.33).abs() < 0.01, "{r}");
    }
    crate::io::wavefront_obj::save_tri2xyz(
        path_dir_out.join("adaptive_distance_field3__hoge.obj"),
        tri2xyz.as_flattened().as_chunks::<9>().0,
    )
    .unwrap();
}

#[test]
fn level_by_level_matches_depth_first() {
    use std::cell::Cell;
    struct Shape {
        num_eval: Cell<usize>,
    }
    impl SignedDistanceField3<f64> for Shape {
        // union of two spheres, so the tree is not symmetric
        fn sdf(&self, x: f64, y: f64, z: f64) -> f64 {
            self.num_eval.set(self.num_eval.get() + 1);
            let d0 = 0.33 - (x * x + y * y + z * z).sqrt();
            let d1 = 0.2 - ((x - 0.4).powi(2) + (y - 0.1).powi(2) + (z + 0.3).powi(2)).sqrt();
            d0.max(d1)
        }
    }
    let shape = Shape {
        num_eval: Cell::new(0),
    };
    // dyadic center so that the points shared by cells have bit-identical coordinates
    let (cent, hw, min_hw, max_hw) = ([0.125, -0.0625, 0.], 1.0, 0.02, 0.26);
    // depth-first
    let nodes0 = {
        let mut root = Node {
            cent,
            hw,
            corner_dist: [0.; 8],
            child_idxs: [usize::MAX; 8],
        };
        root.set_corner_dist(&shape);
        let mut nodes = vec![root];
        make_child_tree(&shape, &mut nodes, 0, min_hw, max_hw);
        nodes
    };
    let num_eval0 = shape.num_eval.replace(0);
    // level-by-level
    let nodes1 = make_tree_level_by_level(cent, hw, min_hw, max_hw, |xyz| {
        xyz.iter().map(|p| shape.sdf(p[0], p[1], p[2])).collect()
    });
    let num_eval1 = shape.num_eval.get();
    dbg!(nodes0.len(), num_eval0, num_eval1);
    // same set of cells with the same values
    assert_eq!(nodes0.len(), nodes1.len());
    let to_key = |n: &Node<f64>| {
        let is_leaf = n.child_idxs[0] == usize::MAX;
        (n.hw, n.cent, n.corner_dist, is_leaf)
    };
    let mut keys0: Vec<_> = nodes0.iter().map(to_key).collect();
    let mut keys1: Vec<_> = nodes1.iter().map(to_key).collect();
    let cmp = |a: &(f64, [f64; 3], [f64; 8], bool), b: &(f64, [f64; 3], [f64; 8], bool)| {
        (b.0, b.1).partial_cmp(&(a.0, a.1)).unwrap()
    };
    keys0.sort_by(cmp);
    keys1.sort_by(cmp);
    assert_eq!(keys0, keys1);
    // children are linked consistently
    for node in &nodes1 {
        if node.child_idxs[0] == usize::MAX {
            continue;
        }
        for &i_child in &node.child_idxs {
            assert_eq!(nodes1[i_child].hw, node.hw * 0.5);
        }
    }
    assert!(num_eval1 < num_eval0);
}

#[test]
fn leaf_interpolation_error() {
    struct Shape {}
    impl SignedDistanceField3<f64> for Shape {
        fn sdf(&self, x: f64, y: f64, z: f64) -> f64 {
            let d0 = 0.33 - (x * x + y * y + z * z).sqrt();
            let d1 = 0.2 - ((x - 0.4).powi(2) + (y - 0.1).powi(2) + (z + 0.3).powi(2)).sqrt();
            d0.max(d1)
        }
    }
    let shape = Shape {};
    let (min_hw, max_hw) = (0.02, 0.26);
    let nodes = make_tree_level_by_level([0.; 3], 1.0, min_hw, max_hw, |xyz| {
        xyz.iter().map(|p| shape.sdf(p[0], p[1], p[2])).collect()
    });
    // trilinear interpolation of the corner values at a point inside the leaf
    let interpolate = |node: &Node<f64>, p: &[f64; 3]| {
        let t: [f64; 3] = std::array::from_fn(|d| (p[d] - node.cent[d] + node.hw) / (2. * node.hw));
        let mut v = 0.;
        for (c, sign) in del_geo_core::hex::HEX_SIGN.iter().enumerate() {
            let w: f64 = (0..3)
                .map(|d| if sign[d] > 0. { t[d] } else { 1. - t[d] })
                .product();
            v += w * node.corner_dist[c];
        }
        v
    };
    // sample every leaf on a 5x5x5 grid of points
    let ndiv = 4;
    let (mut max_err_near, mut max_err_all) = (0f64, 0f64);
    for node in nodes.iter().filter(|n| n.child_idxs[0] == usize::MAX) {
        for (ix, iy, iz) in itertools::iproduct!(0..=ndiv, 0..=ndiv, 0..=ndiv) {
            let p: [f64; 3] = std::array::from_fn(|d| {
                let k = [ix, iy, iz][d] as f64 / ndiv as f64;
                node.cent[d] - node.hw + 2. * node.hw * k
            });
            let exact = shape.sdf(p[0], p[1], p[2]);
            let err = (interpolate(node, &p) - exact).abs();
            max_err_all = max_err_all.max(err);
            if exact.abs() < 2. * min_hw {
                max_err_near = max_err_near.max(err);
            }
        }
    }
    dbg!(max_err_near, max_err_all);
    // near the surface the leaves are fine, so the error is about min_hw
    // (the crease of the union makes it slightly larger than min_hw)
    assert!(max_err_near < 1.5 * min_hw);
    // far from the surface the leaves are coarse, but the error is still bounded
    assert!(max_err_all < 4. * min_hw);
}

#[test]
fn level_by_level_with_triangle_mesh() {
    use crate::trimesh3_proximity::{signed_distance_with_bvh, PseudoNormals};
    let (tri2vtx, vtx2xyz) = crate::trimesh3_primitive::torus_zup::<usize, f64>(0.5, 0.2, 32, 12);
    let pseudo = PseudoNormals::new(&tri2vtx, &vtx2xyz);
    let node2tri_btree = crate::bvhnodes_topdown_trimesh3::from_triangle_mesh(&tri2vtx, &vtx2xyz);
    let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh::<usize, f64, 3>(
        0,
        &node2tri_btree,
        &tri2vtx,
        &vtx2xyz,
        None,
    );
    let sdf = |xyz: &[[f64; 3]]| {
        signed_distance_with_bvh(
            &tri2vtx,
            &vtx2xyz,
            &pseudo,
            &node2tri_btree,
            &node2aabb,
            xyz,
        )
    };
    let min_hw = 0.02;
    let nodes = make_tree_level_by_level([0.; 3], 1.0, min_hw, 0.26, sdf);
    let mut tri2xyz = vec![];
    for node in nodes.iter().filter(|n| n.child_idxs[0] == usize::MAX) {
        del_geo_core::hex::iso_surface(&mut tri2xyz, node.cent, node.hw, &node.corner_dist);
    }
    {
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out).unwrap();
        crate::io::wavefront_obj::save_tri2xyz(
            path_dir_out.join("adaptive_distance_field3__level_by_level_with_triangle_mesh.obj"),
            tri2xyz.as_flattened().as_chunks::<9>().0,
        )
        .unwrap();
    }
    // the vertices of the iso-surface lie on the mesh
    assert!(!tri2xyz.is_empty());
    let dist = sdf(&tri2xyz);
    let max_dist = dist.iter().fold(0f64, |a, &d| a.max(d.abs()));
    dbg!(nodes.len(), tri2xyz.len() / 3, max_dist);
    assert!(max_dist < min_hw);
}

#[test]
fn test_distance_and_gradient() {
    use del_geo_core::vec3::Vec3;
    use rand::{RngExt, SeedableRng};
    let cent = [0.1, -0.2, 0.3];
    let rad = 0.33;
    let sdf = |p: &[f64; 3]| rad - p.sub(&cent).norm();
    let (min_hw, eps) = (0.01, 1.0e-6);
    let nodes = make_tree_level_by_level([0.; 3], 1.0, min_hw, 0.26, |xyz| {
        xyz.iter().map(sdf).collect()
    });
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    for _ in 0..1000 {
        // points near the surface
        let dir: [f64; 3] = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
        let dir = dir.normalize();
        let p = cent.add(&dir.scale(rad + rng.random_range(-min_hw..min_hw)));
        let (dist, grad) = distance_and_gradient(&nodes, &p).unwrap();
        assert!((dist - sdf(&p)).abs() < 0.2 * min_hw);
        // the distance is positive inside, so the gradient is inward
        assert!(grad.add(&dir).norm() < 0.2, "{grad:?} {dir:?}");
        let q = p.add(&dir.scale(eps));
        let (dist1, _) = distance_and_gradient(&nodes, &q).unwrap();
        assert!(((dist1 - dist) / eps - grad.dot(&dir)).abs() < 1.0e-3);
    }
    assert!(distance_and_gradient(&nodes, &[1.1, 0., 0.]).is_none());
    assert!(distance_and_gradient(&nodes, &[f64::NAN, 0., 0.]).is_none());
}
