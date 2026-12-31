//! conversion of the arguments from Python for `del_msh_cuda`

use crate::error::{value_err, OrPyErr};
use del_dlpack::del_cudarc::{self, cu, cuda_check, CuVec, CuVecMut};
use del_dlpack::{dlpack, pyo3::PyResult};

/// Initialize the CUDA driver API and get the stream
#[track_caller]
pub fn stream(stream_ptr: u64) -> PyResult<cu::CUstream> {
    cuda_check!(cu::cuInit(0)).or_runtime_err()?;
    Ok(del_cudarc::stream_from_u64(stream_ptr))
}

/// Read-only view of a tensor on the device as an array of `T`, where `T` is a scalar or a fixed-size array of scalars
/// (e.g., `[f32; 3]` for the tensor with the shape `(n, 3)`). The memory is not freed at drop.
#[track_caller]
pub fn cuvec<T>(tensor: &dlpack::Tensor) -> PyResult<CuVec<T>> {
    let (dptr, n) = dptr_and_len::<T>(tensor)?;
    Ok(CuVec::from_dptr(dptr, n))
}

/// Same as [`cuvec`] for the tensor that is written
#[track_caller]
pub fn cuvec_mut<T>(tensor: &dlpack::Tensor) -> PyResult<CuVecMut<T>> {
    let (dptr, n) = dptr_and_len::<T>(tensor)?;
    Ok(CuVecMut::from_dptr(dptr, n))
}

#[track_caller]
fn dptr_and_len<T>(tensor: &dlpack::Tensor) -> PyResult<(cu::CUdeviceptr, usize)> {
    let num_scalar: i64 = (0..tensor.ndim as usize)
        .map(|i_dim| del_dlpack::get_shape_tensor(tensor, i_dim))
        .product::<Result<i64, String>>()
        .or_value_err("tensor")?;
    let num_byte = num_scalar as usize * (tensor.dtype.bits as usize / 8);
    if !num_byte.is_multiple_of(size_of::<T>()) {
        return Err(value_err(format!(
            "the size of the tensor {num_byte} bytes is not a multiple of {} bytes",
            size_of::<T>()
        )));
    }
    Ok((tensor.data as cu::CUdeviceptr, num_byte / size_of::<T>()))
}
