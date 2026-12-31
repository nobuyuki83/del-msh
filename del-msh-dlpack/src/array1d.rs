use crate::error::{unsupported_device, value_err, OrPyErr};
use del_dlpack::dlpack;
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(array1d_permute, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(array1d_argsort, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        array1d_has_duplicate_sorted_array,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(array1d_unique_for_sorted_array, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(array1d_unique_jdx2val_jdx2idx, m)?)?;
    Ok(())
}

#[pyo3::pyfunction]
pub fn array1d_permute(
    _py: Python<'_>,
    old2val: &Bound<'_, PyAny>,
    new2old: &Bound<'_, PyAny>,
    new2val: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let old2val = del_dlpack::get_managed_tensor_from_pyany(old2val)?;
    let new2old = del_dlpack::get_managed_tensor_from_pyany(new2old)?;
    let new2val = del_dlpack::get_managed_tensor_from_pyany(new2val)?;
    let n = del_dlpack::get_shape_tensor(old2val, 0).or_value_err("old2val")?;
    let device = old2val.ctx.device_type;
    //
    del_dlpack::check_1d_tensor::<u32>(old2val, n, device).or_value_err("old2val")?;
    del_dlpack::check_1d_tensor::<u32>(new2old, n, device).or_value_err("new2old")?;
    del_dlpack::check_1d_tensor::<u32>(new2val, n, device).or_value_err("new2val")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let old2val =
                unsafe { del_dlpack::slice_from_tensor::<u32>(old2val) }.or_value_err("old2val")?;
            let new2old =
                unsafe { del_dlpack::slice_from_tensor::<u32>(new2old) }.or_value_err("new2old")?;
            let new2val = unsafe { del_dlpack::slice_from_tensor_mut::<u32>(new2val) }
                .or_value_err("new2val")?;
            for i_new in 0..n as usize {
                new2val[i_new] = old2val[new2old[i_new] as usize];
            }
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_cudarc::{cu, cuda_check};
            use del_dlpack::del_cudarc;
            cuda_check!(cu::cuInit(0)).or_runtime_err()?;
            let stream = del_cudarc::stream_from_u64(stream_ptr);
            let old2val =
                del_cudarc::CuVec::<u32>::from_dptr(old2val.data as cu::CUdeviceptr, n as usize);
            let new2old =
                del_cudarc::CuVec::<u32>::from_dptr(new2old.data as cu::CUdeviceptr, n as usize);
            let new2val =
                del_cudarc::CuVecMut::<u32>::from_dptr(new2val.data as cu::CUdeviceptr, n as usize);
            del_cudarc::array1d::permute(stream, &new2val, &new2old, &old2val);
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}

fn sort_by_key(data: &mut [u32], v: &mut [u32]) {
    let len = data.len();
    fn quicksort(d: &mut [u32], lo: usize, hi: usize, v: &mut [u32]) {
        if lo >= hi {
            return;
        }
        let mut i = lo;
        for j in lo..hi {
            if d[j] < d[hi] {
                d.swap(i, j);
                v.swap(i, j);
                i += 1;
            }
        }
        d.swap(i, hi);
        v.swap(i, hi);
        if i > 0 {
            quicksort(d, lo, i - 1, v);
        }
        quicksort(d, i + 1, hi, v);
    }
    if len > 1 {
        quicksort(data, 0, len - 1, v);
    }
}

#[pyo3::pyfunction]
pub fn array1d_argsort(
    _py: Python<'_>,
    idx2val: &Bound<'_, PyAny>,
    jdx2idx: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let idx2val = del_dlpack::get_managed_tensor_from_pyany(idx2val)?;
    let jdx2idx = del_dlpack::get_managed_tensor_from_pyany(jdx2idx)?;
    //
    let n = del_dlpack::get_shape_tensor(jdx2idx, 0).or_value_err("jdx2idx")?;
    let device = jdx2idx.ctx.device_type;
    //
    del_dlpack::check_1d_tensor::<u32>(jdx2idx, n, device).or_value_err("jdx2idx")?;
    del_dlpack::check_1d_tensor::<u32>(idx2val, n, device).or_value_err("idx2val")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let idx2val = unsafe { del_dlpack::slice_from_tensor_mut::<u32>(idx2val) }
                .or_value_err("idx2val")?;
            let jdx2idx = unsafe { del_dlpack::slice_from_tensor_mut::<u32>(jdx2idx) }
                .or_value_err("jdx2idx")?;
            jdx2idx
                .iter_mut()
                .enumerate()
                .for_each(|(iv, idx)| *idx = iv as u32);
            // jdx2idx.sort_by_key(|iv| idx2val[*iv as usize]);
            sort_by_key(idx2val, jdx2idx);
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_cudarc::{cu, cuda_check};
            use del_dlpack::del_cudarc;
            cuda_check!(cu::cuInit(0)).or_runtime_err()?;
            let stream = del_cudarc::stream_from_u64(stream_ptr);
            //
            let jdx2idx =
                del_cudarc::CuVecMut::<u32>::from_dptr(jdx2idx.data as cu::CUdeviceptr, n as usize);
            del_cudarc::array1d::set_consecutive_sequence(stream, &jdx2idx);
            let idx2val =
                del_cudarc::CuVecMut::<u32>::from_dptr(idx2val.data as cu::CUdeviceptr, n as usize);
            /*
            del_cudarc::sort_by_key_u32::radix_sort_by_key_u32(stream, &idx2val, &jdx2idx)
                .or_runtime_err()?;
             */
            del_cudarc::sort_by_key_thrust::sort_u32_by_u32_key(stream, &idx2val, &jdx2idx)
                .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}

#[pyo3::pyfunction]
pub fn array1d_has_duplicate_sorted_array(
    _py: Python<'_>,
    idx2val: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<bool> {
    let idx2val = del_dlpack::get_managed_tensor_from_pyany(idx2val)?;
    let n = del_dlpack::get_shape_tensor(idx2val, 0).or_value_err("idx2val")?;
    let device = idx2val.ctx.device_type;
    //
    del_dlpack::check_1d_tensor::<u32>(idx2val, n, device).or_value_err("idx2val")?;
    //
    let res = match device {
        dlpack::device_type_codes::CPU => {
            let idx2val =
                unsafe { del_dlpack::slice_from_tensor::<u32>(idx2val) }.or_value_err("idx2val")?;
            (0..idx2val.len() - 1).any(|idx| idx2val[idx] == idx2val[idx + 1])
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_cudarc::{cu, cuda_check};
            use del_dlpack::del_cudarc;
            cuda_check!(cu::cuInit(0)).or_runtime_err()?;
            let stream = del_cudarc::stream_from_u64(stream_ptr);
            let idx2val =
                del_cudarc::CuVec::<u32>::from_dptr(idx2val.data as cu::CUdeviceptr, n as usize);
            del_cudarc::sorted_array1d::has_duplicates(stream, &idx2val)
        }
        _ => return Err(unsupported_device(device)),
    };

    Ok(res)
}

#[pyo3::pyfunction]
pub fn array1d_unique_for_sorted_array(
    _py: Python<'_>,
    idx2val: &Bound<'_, PyAny>,
    idx2jdx: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let idx2val = del_dlpack::get_managed_tensor_from_pyany(idx2val)?;
    let idx2jdx = del_dlpack::get_managed_tensor_from_pyany(idx2jdx)?;
    let n = del_dlpack::get_shape_tensor(idx2val, 0).or_value_err("idx2val")?;
    let device = idx2val.ctx.device_type;
    //
    del_dlpack::check_1d_tensor::<u32>(idx2val, n, device).or_value_err("idx2val")?;
    del_dlpack::check_1d_tensor::<u32>(idx2jdx, n, device).or_value_err("idx2jdx")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::array1d::unique_for_sorted_array(
                del_dlpack::slice!(idx2val, u32).or_value_err("idx2val")?,
                del_dlpack::slice_mut!(idx2jdx, u32).or_value_err("idx2jdx")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_cudarc::{cu, cuda_check};
            use del_dlpack::del_cudarc;
            cuda_check!(cu::cuInit(0)).or_runtime_err()?;
            let stream = del_cudarc::stream_from_u64(stream_ptr);
            let idx2val =
                del_cudarc::CuVec::<u32>::from_dptr(idx2val.data as cu::CUdeviceptr, n as usize);
            let idx2jdx =
                del_cudarc::CuVecMut::<u32>::from_dptr(idx2jdx.data as cu::CUdeviceptr, n as usize);
            del_cudarc::sorted_array1d::unique(stream, &idx2val, &idx2jdx);
        }
        _ => {
            return Err(unsupported_device(device));
        }
    }
    Ok(())
}

#[pyo3::pyfunction]
pub fn array1d_unique_jdx2val_jdx2idx(
    _py: Python<'_>,
    idx2val: &Bound<'_, PyAny>,
    idx2jdx: &Bound<'_, PyAny>,
    jdx2val: &Bound<'_, PyAny>,
    jdx2idx_offset: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let idx2val = del_dlpack::get_managed_tensor_from_pyany(idx2val)?;
    let idx2jdx = del_dlpack::get_managed_tensor_from_pyany(idx2jdx)?;
    let jdx2val = del_dlpack::get_managed_tensor_from_pyany(jdx2val)?;
    let jdx2idx_offset = del_dlpack::get_managed_tensor_from_pyany(jdx2idx_offset)?;
    let num_idx = del_dlpack::get_shape_tensor(idx2val, 0).or_value_err("idx2val")?;
    let num_jdx = del_dlpack::get_shape_tensor(jdx2val, 0).or_value_err("jdx2val")?;
    let device = idx2val.ctx.device_type;
    //
    del_dlpack::check_1d_tensor::<u32>(idx2val, num_idx, device).or_value_err("idx2val")?;
    del_dlpack::check_1d_tensor::<u32>(idx2jdx, num_idx, device).or_value_err("idx2jdx")?;
    del_dlpack::check_1d_tensor::<u32>(jdx2val, num_jdx, device).or_value_err("jdx2val")?;
    del_dlpack::check_1d_tensor::<u32>(jdx2idx_offset, num_jdx + 1, device)
        .or_value_err("jdx2idx_offset")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let jdx2idx_offset =
                unsafe { del_dlpack::slice_from_tensor_mut::<u32>(jdx2idx_offset) }
                    .or_value_err("jdx2idx_offset")?;
            let idx2jdx =
                unsafe { del_dlpack::slice_from_tensor::<u32>(idx2jdx) }.or_value_err("idx2jdx")?;
            del_msh_cpu::map_idx::inverse(idx2jdx, jdx2idx_offset);
            let idx2val =
                unsafe { del_dlpack::slice_from_tensor::<u32>(idx2val) }.or_value_err("idx2val")?;
            let jdx2val = unsafe { del_dlpack::slice_from_tensor_mut::<u32>(jdx2val) }
                .or_value_err("jdx2val")?;
            for jdx in 0..num_jdx as usize {
                let idx = jdx2idx_offset[jdx] as usize;
                if idx >= num_idx as usize {
                    return Err(value_err(format!("idx2jdx has no entry for {jdx}")));
                }
                jdx2val[jdx] = idx2val[idx];
            }
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_cudarc::{cu, cuda_check};
            use del_dlpack::del_cudarc;
            cuda_check!(cu::cuInit(0)).or_runtime_err()?;
            let stream = del_cudarc::stream_from_u64(stream_ptr);
            let idx2jdx = del_cudarc::CuVec::<u32>::from_dptr(
                idx2jdx.data as cu::CUdeviceptr,
                num_idx as usize,
            );
            let jdx2idx_offset = del_cudarc::CuVecMut::<u32>::from_dptr(
                jdx2idx_offset.data as cu::CUdeviceptr,
                num_jdx as usize + 1,
            );
            del_cudarc::offset_array::inverse_map(stream, &idx2jdx, &jdx2idx_offset);
            let idx2val = del_cudarc::CuVec::<u32>::from_dptr(
                idx2val.data as cu::CUdeviceptr,
                num_idx as usize,
            );
            let jdx2val = del_cudarc::CuVecMut::<u32>::from_dptr(
                jdx2val.data as cu::CUdeviceptr,
                num_jdx as usize,
            );
            del_cudarc::array1d::permute(stream, &jdx2val, &jdx2idx_offset, &idx2val);
        }
        _ => {
            return Err(unsupported_device(device));
        }
    }
    Ok(())
}
