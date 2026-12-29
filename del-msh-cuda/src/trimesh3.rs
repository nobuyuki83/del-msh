use del_cudarc::{cu, CuVec};

/// Unnormalized normal of each triangle (the length is twice the area).
/// CUDA version of `del_msh_cpu::trimesh3::tri2normal`
/// * `stream` - stream in the current CUDA context
pub fn tri2normal(
    stream: cu::CUstream,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    tri2normal: &CuVec<[f32; 3]>,
) -> Result<(), String> {
    assert_eq!(tri2vtx.n, tri2normal.n);
    let num_tri = tri2vtx.n as u32;
    let function = del_cudarc::cache_func::get_function_cached(
        "del_msh::trimesh3",
        crate::kernels::get("trimesh3").unwrap(),
        "tri2normal",
    )?;
    let mut builder = del_cudarc::Builder::new(stream);
    builder.arg_u32(num_tri);
    builder.arg_dptr(tri2vtx.dptr);
    builder.arg_dptr(vtx2xyz.dptr);
    builder.arg_dptr(tri2normal.dptr);
    builder.launch_kernel(
        function,
        del_cudarc::LaunchConfig::from_num_thread_for_max_occupancy(num_tri, function, 0, 0)?,
    )
}

#[test]
fn test_tri2normal() {
    use del_cudarc::cuda_check;
    let mesh = del_msh_cpu::trimesh3_primitive::sphere_yup::<u32, f32>(1.0, 64, 128);
    let (tri2vtx, vtx2xyz) = (mesh.tri2vtx, mesh.vtx2xyz);
    let mut tri2normal_cpu = vec![[0f32; 3]; tri2vtx.len()];
    del_msh_cpu::trimesh3::tri2normal(&tri2vtx, &vtx2xyz, &mut tri2normal_cpu);
    //
    let (dev, _ctx) = del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    let tri2normal_gpu = {
        let tri2vtx = CuVec::from_slice(&tri2vtx).unwrap();
        let vtx2xyz = CuVec::from_slice(&vtx2xyz).unwrap();
        let tri2normal_gpu = CuVec::with_capacity(tri2vtx.n).unwrap();
        tri2normal(stream, &tri2vtx, &vtx2xyz, &tri2normal_gpu).unwrap();
        tri2normal_gpu.copy_to_host().unwrap()
    };
    cuda_check!(cu::cuStreamDestroy_v2(stream)).unwrap();
    cuda_check!(cu::cuDevicePrimaryCtxRelease_v2(dev)).unwrap();
    //
    assert!(!tri2normal_cpu.is_empty());
    assert_eq!(tri2normal_cpu.len(), tri2normal_gpu.len());
    assert!(tri2normal_cpu.iter().flatten().any(|v| v.abs() > 1.0e-4));
    for (a, b) in tri2normal_cpu.iter().zip(&tri2normal_gpu) {
        for i in 0..3 {
            assert!((a[i] - b[i]).abs() < 1.0e-6, "{a:?} {b:?}");
        }
    }
}
