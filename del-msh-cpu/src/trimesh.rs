use num_traits::AsPrimitive;
use std::collections::HashMap;

/// A point on a triangle mesh represented by a triangle index and barycentric coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointOnTriMesh<Real> {
    pub i_tri: usize,
    /// Weights in the order of `tri2vtx[i_tri]`. Their sum is one.
    pub bc: [Real; 3],
}

impl<Real: num_traits::Float> PointOnTriMesh<Real> {
    /// Uses the weights of the first two vertices and infers the third.
    pub fn from_two_weights(i_tri: usize, r0: Real, r1: Real) -> Self {
        Self {
            i_tri,
            bc: [r0, r1, Real::one() - r0 - r1],
        }
    }

    /// Interpolates the position using the three weights in triangle vertex order.
    pub fn position<Index, const N: usize>(
        &self,
        tri2vtx: &[[Index; 3]],
        vtx2xyz: &[[Real; N]],
    ) -> [Real; N]
    where
        Index: AsPrimitive<usize>,
    {
        let [i0, i1, i2] = tri2vtx[self.i_tri].map(|i| i.as_());
        let [r0, r1, r2] = self.bc;
        std::array::from_fn(|i| r0 * vtx2xyz[i0][i] + r1 * vtx2xyz[i1][i] + r2 * vtx2xyz[i2][i])
    }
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

/// Samples a point uniformly by triangle area using two independent values in `[0, 1]`.
pub fn sample_uniformly<Real>(
    tri2cumsumarea: &[Real],
    val01_a: Real,
    val01_b: Real,
) -> PointOnTriMesh<Real>
where
    Real: num_traits::Float + std::fmt::Debug,
{
    let (i_tri, r0, _) = crate::cumsum::sample(tri2cumsumarea, val01_a);
    if r0 + val01_b > Real::one() {
        PointOnTriMesh::from_two_weights(i_tri, Real::one() - val01_b, Real::one() - r0)
    } else {
        PointOnTriMesh::from_two_weights(i_tri, r0, val01_b)
    }
}

#[test]
fn test_sample_uniformly_and_locate() {
    let tri2vtx = [[0usize, 1, 2], [2, 1, 3]];
    let vtx2xy = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]];
    let areas = tri2cumsumarea(&tri2vtx, vtx2xy.as_flattened(), 2);
    for (a, b, i_tri, bc) in [
        (0.125, 0.5, 0, [0.25, 0.5, 0.25]),
        (0.875, 0.5, 1, [0.5, 0.25, 0.25]),
    ] {
        let point = sample_uniformly(&areas, a, b);
        assert_eq!(point, PointOnTriMesh { i_tri, bc });
        let q = point.position(&tri2vtx, &vtx2xy);
        let found = crate::trimesh2::search_bruteforce_one_triangle_include_input_point(
            &q, &tri2vtx, &vtx2xy,
        );
        assert_eq!(found, Some(point));
    }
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
    let (tri2vtx, vtx2xyz) = crate::io::wavefront_obj::load_tri_mesh::<_, u32, f32>(
        path_dir_asset.join("bunny_1k.obj"),
        Some(1.0),
    )
    .unwrap();
    let num_edge = crate::edge2vtx::from_triangle_mesh(&tri2vtx, vtx2xyz.len()).len();
    let (tri2vtx1, vtx2xyz1) = subdivide(&tri2vtx, &vtx2xyz);
    assert_eq!(tri2vtx1.len(), tri2vtx.len() * 4);
    assert_eq!(vtx2xyz1.len(), vtx2xyz.len() + num_edge);
    crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir_out.join("trimesh__subdivide.obj"),
        &tri2vtx1,
        &vtx2xyz1,
    )
    .unwrap();
}
