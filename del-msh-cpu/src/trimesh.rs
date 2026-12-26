use num_traits::AsPrimitive;
use std::collections::HashMap;

pub fn position_from_barycentric_coordinate<Real, const N: usize>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[Real; N]],
    i_tri: usize,
    r0: Real,
    r1: Real,
) -> [Real; N]
where
    Real: num_traits::Float,
{
    assert!(i_tri < tri2vtx.len());
    let i0 = tri2vtx[i_tri][0];
    let i1 = tri2vtx[i_tri][1];
    let i2 = tri2vtx[i_tri][2];
    let p0 = vtx2xyz[i0];
    let p1 = vtx2xyz[i1];
    let p2 = vtx2xyz[i2];
    let r2 = Real::one() - r0 - r1;
    let mut res = [Real::zero(); N];
    for i in 0..N {
        res[i] = r0 * p0[i] + r1 * p1[i] + r2 * p2[i];
    }
    res
}

pub fn tri2cumsumarea_with_condition<F: Fn(usize) -> bool, Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[Real],
    num_dim: usize,
    tri2isvalid: F,
) -> Vec<Real>
where
    Real: num_traits::Float + std::fmt::Debug + std::ops::MulAssign,
{
    assert!(num_dim == 2 || num_dim == 3);
    let num_tri = tri2vtx.len();
    let mut cumulative_area_sum = Vec::<Real>::with_capacity(num_tri + 1);
    cumulative_area_sum.push(Real::zero());
    for idx_tri in 0..num_tri {
        let a0 = if !tri2isvalid(idx_tri) {
            Real::zero()
        } else if num_dim == 2 {
            crate::trimesh2::to_tri2(idx_tri, tri2vtx, vtx2xyz.as_chunks::<2>().0).area()
        } else {
            crate::trimesh3::to_tri3(tri2vtx, vtx2xyz.as_chunks::<3>().0, idx_tri).area()
        };
        let t0 = cumulative_area_sum[cumulative_area_sum.len() - 1];
        cumulative_area_sum.push(a0 + t0);
    }
    cumulative_area_sum
}

pub fn tri2cumsumarea<Real>(tri2vtx: &[[usize; 3]], vtx2xyz: &[Real], num_dim: usize) -> Vec<Real>
where
    Real: num_traits::Float + std::fmt::Debug + std::ops::MulAssign,
{
    tri2cumsumarea_with_condition(tri2vtx, vtx2xyz, num_dim, |_itri| true)
}

/// sample points uniformly inside triangle mesh
/// * val01_a - uniformly sampled float value `[0,1]`
/// * val01_b - uniformly sampled float value `[0,1]`
/// # Return
/// (i_tri: usize, r0: Real, r1: Real)
pub fn sample_uniformly<Real>(
    tri2cumsumarea: &[Real],
    val01_a: Real,
    val01_b: Real,
) -> (usize, Real, Real)
where
    Real: num_traits::Float + std::fmt::Debug,
{
    let (i_tri_l, r0, _p0) = crate::cumsum::sample(tri2cumsumarea, val01_a);
    if r0 + val01_b > Real::one() {
        let r0a = r0;
        let r1a = val01_b;
        return (i_tri_l, Real::one() - r1a, Real::one() - r0a);
    }
    (i_tri_l, r0, val01_b)
}

pub fn subdivide<Index, Real, const NDIM: usize>(
    trio2vtx: &[[Index; 3]],
    vtx2xyz: &[[Real; NDIM]],
) -> (Vec<[Index; 3]>, Vec<[Real; NDIM]>)
where
    Index: num_traits::PrimInt + num_traits::AsPrimitive<usize> + std::hash::Hash,
    usize: AsPrimitive<Index>,
    Real: num_traits::Float,
{
    let num_vtx = vtx2xyz.len();
    let edge2vtx = crate::edge2vtx::from_triangle_mesh(trio2vtx, num_vtx);
    //
    let trin2wtx = {
        let map_vtx2edge: HashMap<[Index; 2], usize> = edge2vtx
            .iter()
            .enumerate()
            .map(|(i_edge, &node2vtx)| {
                let mut a = node2vtx;
                a.sort();
                (a, i_edge)
            })
            .collect();
        let num_tri_new = trio2vtx.len() * 4;
        let mut trin2wtx = vec![[Index::zero(); 3]; num_tri_new];
        for i_tri_ini in 0..trio2vtx.len() {
            let iv0 = trio2vtx[i_tri_ini][0];
            let iv1 = trio2vtx[i_tri_ini][1];
            let iv2 = trio2vtx[i_tri_ini][2];
            let triedge2wtx = crate::uniform_mesh::find_edges_for_subdiv(
                &[[0, 1], [1, 2], [2, 0]],
                i_tri_ini,
                trio2vtx,
                &map_vtx2edge,
                num_vtx,
            );
            trin2wtx[i_tri_ini * 4] = [iv0, triedge2wtx[0], triedge2wtx[2]];
            trin2wtx[i_tri_ini * 4 + 1] = [iv1, triedge2wtx[1], triedge2wtx[0]];
            trin2wtx[i_tri_ini * 4 + 2] = [iv2, triedge2wtx[2], triedge2wtx[1]];
            trin2wtx[i_tri_ini * 4 + 3] = [triedge2wtx[0], triedge2wtx[1], triedge2wtx[2]];
        }
        trin2wtx
    };
    //
    let half = Real::one() / (Real::one() + Real::one());
    let wtx2xyz = {
        let mut wtx2xyz = Vec::<[Real; NDIM]>::with_capacity(num_vtx + edge2vtx.len());
        wtx2xyz.extend_from_slice(vtx2xyz);
        for [iv0, iv1] in edge2vtx {
            use del_geo_core::vecn::VecN;
            let xyz0 = vtx2xyz[iv0.as_()].add(&vtx2xyz[iv1.as_()]).scale(half);
            wtx2xyz.push(xyz0);
        }
        wtx2xyz
    };
    (trin2wtx, wtx2xyz)
}

#[test]
fn test_subdivide() {
    let path_dir_asset = std::path::Path::new("../asset/");
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    let (tri2vtx, vtx2xyz) = crate::io_wavefront_obj::load_tri_mesh::<_, u32, f32>(
        path_dir_asset.join("bunny_1k.obj"),
        Some(1.0),
    )
    .unwrap();
    let num_edge = crate::edge2vtx::from_triangle_mesh(&tri2vtx, vtx2xyz.len()).len();
    let (tri2vtx1, vtx2xyz1) = subdivide(&tri2vtx, &vtx2xyz);
    assert_eq!(tri2vtx1.len(), tri2vtx.len() * 4);
    assert_eq!(vtx2xyz1.len(), vtx2xyz.len() + num_edge);
    crate::io_wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join("trimesh__subdivide.obj"),
        &tri2vtx1,
        &vtx2xyz1,
    )
    .unwrap();
}
