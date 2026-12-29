//! conversion of the arguments from Python for `del_msh_cuda`

use del_dlpack::del_cudarc::{self, cu, cuda_check, CuVec, CuVecMut};
use del_dlpack::dlpack;

/// Initialize the CUDA driver API and get the stream
pub fn stream(stream_ptr: u64) -> cu::CUstream {
    cuda_check!(cu::cuInit(0)).unwrap();
    del_cudarc::stream_from_u64(stream_ptr)
}

/// Read-only view of a tensor on the device as an array of `T`, where `T` is a scalar or a fixed-size array of scalars
/// (e.g., `[f32; 3]` for the tensor with the shape `(n, 3)`). The memory is not freed at drop.
pub fn cuvec<T>(tensor: &dlpack::Tensor) -> CuVec<T> {
    let (dptr, n) = dptr_and_len::<T>(tensor);
    CuVec::from_dptr(dptr, n)
}

/// Same as [`cuvec`] for the tensor that is written
pub fn cuvec_mut<T>(tensor: &dlpack::Tensor) -> CuVecMut<T> {
    let (dptr, n) = dptr_and_len::<T>(tensor);
    CuVecMut::from_dptr(dptr, n)
}

fn dptr_and_len<T>(tensor: &dlpack::Tensor) -> (cu::CUdeviceptr, usize) {
    let num_scalar: i64 = (0..tensor.ndim as usize)
        .map(|i_dim| del_dlpack::get_shape_tensor(tensor, i_dim).unwrap())
        .product();
    let num_byte = num_scalar as usize * (tensor.dtype.bits as usize / 8);
    assert_eq!(num_byte % size_of::<T>(), 0);
    (tensor.data as cu::CUdeviceptr, num_byte / size_of::<T>())
}
