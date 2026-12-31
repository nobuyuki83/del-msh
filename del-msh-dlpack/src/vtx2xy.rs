use crate::error::OrPyErr;
use del_dlpack::{check_2d_tensor, dlpack, slice};
use pyo3::PyResult;

// del-dlpack needs a local dtype marker to check and export float64 tensors.
#[repr(transparent)]
pub(crate) struct Float64(pub f64);

impl del_dlpack::ToDataTypeCode for Float64 {
    fn category() -> dlpack::DataTypeCode {
        dlpack::data_type_codes::FLOAT
    }
}

pub(crate) fn positions_f64(tensor: &dlpack::Tensor) -> PyResult<&[[f64; 2]]> {
    check_2d_tensor::<Float64>(tensor, -1, 2, dlpack::device_type_codes::CPU)
        .or_value_err("tensor")?;
    let data = slice!(tensor, f64).or_value_err("tensor")?;
    Ok(data.as_chunks::<2>().0)
}
