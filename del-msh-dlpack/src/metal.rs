//! conversion of the arguments from Python for `del_msh_metal`

use crate::error::{value_err, OrPyErr};
use del_dlpack::{dlpack, pyo3::PyResult};
use del_msh_metal::{
    del_objc2_metal::Error, objc2::rc::Retained, Element, MtlVec, MtlVecMut, Queue,
};
use std::sync::OnceLock;

/// Command queue shared by all the functions.
/// This is not the queue of PyTorch: `torch.mps.synchronize()` is necessary before calling the functions.
#[track_caller]
pub fn queue() -> PyResult<&'static Queue> {
    static QUEUE: OnceLock<Result<Retained<Queue>, Error>> = OnceLock::new();
    match QUEUE.get_or_init(del_msh_metal::create_command_queue) {
        Ok(queue) => Ok(queue),
        Err(e) => Err(e).or_runtime_err(),
    }
}

/// Read-only view of a tensor on the device as an array of `T`, where `T` is a scalar or a fixed-size array of scalars
/// (e.g., `[f32; 3]` for the tensor with the shape `(n, 3)`)
#[track_caller]
pub fn mtlvec<T: Element>(tensor: &dlpack::Tensor) -> PyResult<MtlVec<T>> {
    let (byte_offset, n) = offset_and_len::<T>(tensor)?;
    // `data` of a Metal tensor is a pointer to the object of `MTLBuffer`
    unsafe { MtlVec::from_raw(tensor.data, byte_offset, n) }.or_value_err("tensor")
}

/// Same as [`mtlvec`] for the tensor that is written
#[track_caller]
pub fn mtlvec_mut<T: Element>(tensor: &dlpack::Tensor) -> PyResult<MtlVecMut<T>> {
    let (byte_offset, n) = offset_and_len::<T>(tensor)?;
    unsafe { MtlVecMut::from_raw(tensor.data, byte_offset, n) }.or_value_err("tensor")
}

#[track_caller]
fn offset_and_len<T>(tensor: &dlpack::Tensor) -> PyResult<(usize, usize)> {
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
    Ok((tensor.byte_offset as usize, num_byte / size_of::<T>()))
}
