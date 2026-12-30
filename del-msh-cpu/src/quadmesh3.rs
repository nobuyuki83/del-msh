/// Returns the surface of the axis-aligned box from `pmin` to `pmax` as
/// eight vertices and twelve outward-facing triangles.
pub fn cuboid_surface<Real: Copy>(
    pmin: [Real; 3],
    pmax: [Real; 3],
) -> (Vec<[usize; 3]>, Vec<[Real; 3]>) {
    let vtx2xyz = (0..8)
        .map(|i| std::array::from_fn(|d| if (i >> d) & 1 == 0 { pmin[d] } else { pmax[d] }))
        .collect();
    let quad2vtx = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ];
    (crate::tri2vtx::from_quad_mesh(&quad2vtx), vtx2xyz)
}
