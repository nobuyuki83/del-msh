use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

/// CUDA version of `del_msh_cpu::mortons::vtx2morton_from_vtx2co`
/// * `vtx2co` - flat array of the 2D or 3D coordinates
/// * `transform_co2unit` - homogeneous transformation with `(num_dim + 1)^2` values
pub fn vtx2morton_from_vtx2co(
    stream: cu::CUstream,
    num_dim: usize,
    vtx2co: &CuVec<f32>,
    transform_co2unit: &CuVec<f32>,
    vtx2morton: &CuVecMut<u32>,
) -> Result<(), String> {
    assert!(num_dim == 2 || num_dim == 3);
    let num_vtx = vtx2morton.n;
    assert_eq!(vtx2co.n, num_vtx * num_dim);
    assert_eq!(transform_co2unit.n, (num_dim + 1) * (num_dim + 1));
    launch(stream, "del_msh::mortons", "vtx2morton", num_vtx, |b| {
        b.arg_u32(num_vtx as u32);
        b.arg_dptr(vtx2co.dptr);
        b.arg_u32(num_dim as u32);
        b.arg_dptr(transform_co2unit.dptr);
        b.arg_dptr(vtx2morton.dptr);
    })
}

#[test]
fn test_vtx2morton_from_vtx2co() {
    use crate::test_util::*;
    use del_msh_cpu::mortons::vtx2morton_from_vtx2co as vtx2morton_cpu;
    let vtx2co = random(6000, 0);
    // from [-1, 1] to [0, 1]
    let mat3 = [0.5, 0., 0., 0., 0.5, 0., 0.5, 0.5, 1.];
    let mat4 = [
        0.5, 0., 0., 0., 0., 0.5, 0., 0., 0., 0., 0.5, 0., 0.5, 0.5, 0.5, 1.,
    ];
    let mut vtx2morton2 = vec![0u32; 3000];
    vtx2morton_cpu::<2>(vtx2co.as_chunks().0, &mat3, &mut vtx2morton2);
    let mut vtx2morton3 = vec![0u32; 2000];
    vtx2morton_cpu::<3>(vtx2co.as_chunks().0, &mat4, &mut vtx2morton3);
    with_stream(|stream| {
        let vtx2co = gpu(&vtx2co);
        for (num_dim, transform, expected) in
            [(2, &mat3[..], vtx2morton2), (3, &mat4[..], vtx2morton3)]
        {
            let vtx2morton = CuVecMut::with_capacity(expected.len()).unwrap();
            vtx2morton_from_vtx2co(stream, num_dim, &vtx2co, &gpu(transform), &vtx2morton).unwrap();
            assert_eq!(cpu(&vtx2morton), expected);
        }
    });
}
