use del_cudarc::{cu, cuda_check, Builder, CuVec, LaunchConfig};

/// Launch a kernel with at least `num_thread` threads
/// * `module` - "del_msh::{name of the file in the `cuda` directory}"
/// * `set_args` - set the arguments of the kernel
pub(crate) fn launch(
    stream: cu::CUstream,
    module: &'static str,
    kernel: &'static str,
    num_thread: usize,
    set_args: impl FnOnce(&mut Builder),
) -> Result<(), String> {
    let num_thread = to_u32(num_thread)?;
    let func = get_function(module, kernel)?;
    let cfg = LaunchConfig::from_num_thread_for_max_occupancy(num_thread, func, 0, 0)?;
    launch_function(stream, func, cfg, set_args)
}

/// The same as [`launch`] but it does not wait for the kernel to finish.
/// Call [`synchronize`] before the arrays used in the kernel are dropped.
pub(crate) fn launch_async(
    stream: cu::CUstream,
    module: &'static str,
    kernel: &'static str,
    num_thread: usize,
    set_args: impl FnOnce(&mut Builder),
) -> Result<(), String> {
    let num_thread = to_u32(num_thread)?;
    let func = get_function(module, kernel)?;
    let cfg = LaunchConfig::from_num_thread_for_max_occupancy(num_thread, func, 0, 0)?;
    let mut builder = Builder::new(stream);
    set_args(&mut builder);
    // the values of the arguments are copied in this function
    cuda_check!(cu::cuLaunchKernel(
        func,
        cfg.grid_dim.0,
        cfg.grid_dim.1,
        cfg.grid_dim.2,
        cfg.block_dim.0,
        cfg.block_dim.1,
        cfg.block_dim.2,
        cfg.shared_mem_bytes,
        stream,
        builder.args.as_mut_ptr(),
        std::ptr::null_mut(),
    ))
}

/// Wait for all the kernels in the stream
pub(crate) fn synchronize(stream: cu::CUstream) -> Result<(), String> {
    cuda_check!(cu::cuStreamSynchronize(stream))
}

/// Launch a kernel with the specified numbers of blocks and threads
pub(crate) fn launch_with_config(
    stream: cu::CUstream,
    module: &'static str,
    kernel: &'static str,
    grid_dim: (u32, u32, u32),
    block_dim: (u32, u32, u32),
    set_args: impl FnOnce(&mut Builder),
) -> Result<(), String> {
    let cfg = LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    };
    launch_function(stream, get_function(module, kernel)?, cfg, set_args)
}

fn get_function(module: &'static str, kernel: &'static str) -> Result<cu::CUfunction, String> {
    let fatbin = module
        .strip_prefix("del_msh::")
        .and_then(crate::kernels::get)
        .ok_or_else(|| format!("missing kernel file: {module}"))?;
    del_cudarc::cache_func::get_function_cached(module, fatbin, kernel)
}

fn launch_function(
    stream: cu::CUstream,
    func: cu::CUfunction,
    cfg: LaunchConfig,
    set_args: impl FnOnce(&mut Builder),
) -> Result<(), String> {
    let mut builder = Builder::new(stream);
    set_args(&mut builder);
    builder.launch_kernel(func, cfg)
}

pub(crate) fn to_u32(n: usize) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| format!("the size {n} exceeds uint32"))
}

/// inverse of the 4x4 matrix on the device
pub(crate) fn inverse_mat4(transform: &CuVec<f32>) -> Result<CuVec<f32>, String> {
    let transform: [f32; 16] = transform
        .copy_to_host()?
        .try_into()
        .map_err(|_| "the transformation must have 16 values")?;
    let inverse = del_geo_core::mat4_col_major::try_inverse_with_pivot(&transform)
        .ok_or("the transformation is singular")?;
    CuVec::from_slice(&inverse)
}
