use crate::error::{unsupported_device, value_err, OrPyErr};
use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(
        quad_oct_tree_bnodes_and_bnode2depth_and_bnode2onode_and_idx2bnode,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        quad_oct_tree_make_tree_from_binary_radix_tree,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(quad_oct_tree_aggregate, m)?)?;
    Ok(())
}

// binary_radix_tree_and_depth(&idx2morton, NDIM, max_depth, &mut bnodes, &mut bnode2depth);
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn quad_oct_tree_bnodes_and_bnode2depth_and_bnode2onode_and_idx2bnode(
    _py: Python<'_>,
    idx2morton: &Bound<'_, PyAny>,
    num_dim: usize,
    max_depth: usize,
    bnodes: &Bound<'_, PyAny>,
    bnode2depth: &Bound<'_, PyAny>,
    bnode2onode: &Bound<'_, PyAny>,
    idx2bnode: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let idx2morton = get_tensor(idx2morton)?;
    let bnodes = get_tensor(bnodes)?;
    let bnode2depth = get_tensor(bnode2depth)?;
    let bnode2onode = get_tensor(bnode2onode)?;
    let idx2bnode = get_tensor(idx2bnode)?;
    //
    let num_idx = shape(idx2morton, 0).or_value_err("idx2morton")?;
    let num_bnode = num_idx - 1;
    let device = idx2morton.ctx.device_type;
    //
    chk1::<u32>(idx2morton, num_idx, device).or_value_err("idx2morton")?;
    chk2::<u32>(bnodes, num_bnode, 3, device).or_value_err("bnodes")?;
    chk1::<u32>(bnode2depth, num_bnode, device).or_value_err("bnode2depth")?;
    chk1::<u32>(bnode2onode, num_bnode, device).or_value_err("bnode2onode")?;
    chk1::<u32>(idx2bnode, num_idx, device).or_value_err("idx2bnode")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let bnodes = slice_mut!(bnodes, u32).or_value_err("bnodes")?;
            let bnode2depth = slice_mut!(bnode2depth, u32).or_value_err("bnode2depth")?;
            del_msh_cpu::quad_oct_tree::binary_radix_tree_and_depth(
                slice!(idx2morton, u32).or_value_err("idx2morton")?,
                num_dim,
                max_depth,
                bnodes.as_chunks_mut::<3>().0,
                bnode2depth,
            );
            del_msh_cpu::quad_oct_tree::bnode2onode_and_idx2bnode(
                bnodes.as_chunks::<3>().0,
                bnode2depth,
                slice_mut!(bnode2onode, u32).or_value_err("bnode2onode")?,
                slice_mut!(idx2bnode, u32).or_value_err("idx2bnode")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::quad_oct_tree::binary_radix_tree_and_depth(
                stream(stream_ptr)?,
                &cuvec(idx2morton)?,
                num_dim,
                max_depth,
                &cuvec_mut(bnodes)?,
                &cuvec_mut(bnode2depth)?,
            )
            .or_runtime_err()?;
            del_msh_cuda::quad_oct_tree::bnode2onode_and_idx2bnode(
                stream(stream_ptr)?,
                &cuvec(bnodes)?,
                &cuvec(bnode2depth)?,
                &cuvec_mut(bnode2onode)?,
                &cuvec_mut(idx2bnode)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn quad_oct_tree_make_tree_from_binary_radix_tree(
    _py: Python<'_>,
    bnodes: &Bound<'_, PyAny>,
    bnode2onode: &Bound<'_, PyAny>,
    bnode2depth: &Bound<'_, PyAny>,
    idx2bnode: &Bound<'_, PyAny>,
    idx2morton: &Bound<'_, PyAny>,
    num_dim: usize,
    max_depth: usize,
    onodes: &Bound<'_, PyAny>,
    onode2depth: &Bound<'_, PyAny>,
    onode2center: &Bound<'_, PyAny>,
    idx2onode: &Bound<'_, PyAny>,
    idx2center: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let bnodes = get_tensor(bnodes)?;
    let bnode2onode = get_tensor(bnode2onode)?;
    let bnode2depth = get_tensor(bnode2depth)?;
    let idx2bnode = get_tensor(idx2bnode)?;
    let idx2morton = get_tensor(idx2morton)?;
    //
    let onodes = get_tensor(onodes)?;
    let onode2depth = get_tensor(onode2depth)?;
    let onode2center = get_tensor(onode2center)?;
    let idx2onode = get_tensor(idx2onode)?;
    let idx2center = get_tensor(idx2center)?;
    //
    let num_bnode = shape(bnodes, 0).or_value_err("bnodes")?;
    let num_idx = num_bnode + 1;
    let device = bnodes.ctx.device_type;
    //
    chk2::<u32>(bnodes, num_bnode, 3, device).or_value_err("bnodes")?;
    chk1::<u32>(bnode2onode, num_bnode, device).or_value_err("bnode2onode")?;
    chk1::<u32>(bnode2depth, num_bnode, device).or_value_err("bnode2depth")?;
    let num_onode = shape(onodes, 0).or_value_err("onodes")?;
    let num_link = shape(onodes, 1).or_value_err("onodes")?;
    if num_dim != 2 && num_dim != 3 {
        return Err(value_err(format!("unsupported num_dim: {num_dim}")));
    }
    if num_link != 1 + (1 << num_dim) {
        return Err(value_err(format!(
            "onodes must have {} columns but has {num_link}",
            1 + (1 << num_dim)
        )));
    }
    chk2::<u32>(onodes, num_onode, num_link, device).or_value_err("onodes")?;
    chk1::<u32>(onode2depth, num_onode, device).or_value_err("onode2depth")?;
    chk2::<f32>(onode2center, num_onode, num_dim as i64, device).or_value_err("onode2center")?;
    chk1::<u32>(idx2onode, num_idx, device).or_value_err("idx2onode")?;
    chk2::<f32>(idx2center, num_idx, num_dim as i64, device).or_value_err("idx2center")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            macro_rules! call_cpu {
                ($ndim:expr, $nlink:expr) => {
                    del_msh_cpu::quad_oct_tree::make_tree_from_binary_radix_tree::<$ndim, $nlink>(
                        slice!(bnodes, u32)
                            .or_value_err("bnodes")?
                            .as_chunks::<3>()
                            .0,
                        slice!(bnode2onode, u32).or_value_err("bnode2onode")?,
                        slice!(bnode2depth, u32).or_value_err("bnode2depth")?,
                        slice!(idx2bnode, u32).or_value_err("idx2bnode")?,
                        slice!(idx2morton, u32).or_value_err("idx2morton")?,
                        num_onode as usize,
                        max_depth,
                        slice_mut!(onodes, u32)
                            .or_value_err("onodes")?
                            .as_chunks_mut::<$nlink>()
                            .0,
                        slice_mut!(onode2depth, u32).or_value_err("onode2depth")?,
                        slice_mut!(onode2center, f32)
                            .or_value_err("onode2center")?
                            .as_chunks_mut::<$ndim>()
                            .0,
                        slice_mut!(idx2onode, u32).or_value_err("idx2onode")?,
                        slice_mut!(idx2center, f32)
                            .or_value_err("idx2center")?
                            .as_chunks_mut::<$ndim>()
                            .0,
                    )
                };
            }
            match num_dim {
                2 => call_cpu!(2, 5),
                3 => call_cpu!(3, 9),
                _ => return Err(value_err(format!("unsupported num_dim: {}", num_dim))),
            }
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::quad_oct_tree::make_tree_from_binary_radix_tree(
                stream(stream_ptr)?,
                num_dim,
                &cuvec(bnodes)?,
                &cuvec(bnode2onode)?,
                &cuvec(bnode2depth)?,
                &cuvec(idx2bnode)?,
                &cuvec(idx2morton)?,
                max_depth,
                &cuvec_mut(onodes)?,
                &cuvec_mut(onode2depth)?,
                &cuvec_mut(onode2center)?,
                &cuvec_mut(idx2onode)?,
                &cuvec_mut(idx2center)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn quad_oct_tree_aggregate(
    _py: Python<'_>,
    idx2val: &Bound<'_, PyAny>,
    idx2onode: &Bound<'_, PyAny>,
    onodes: &Bound<'_, PyAny>,
    onode2aggval: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let idx2val = get_tensor(idx2val)?;
    let idx2onode = get_tensor(idx2onode)?;
    let onodes = get_tensor(onodes)?;
    let onode2aggval = get_tensor(onode2aggval)?;
    //
    let num_idx = shape(idx2val, 0).or_value_err("idx2val")?;
    let num_vdim = shape(idx2val, 1).or_value_err("idx2val")?;
    let num_onode = shape(onodes, 0).or_value_err("onodes")?;
    let num_link = shape(onodes, 1).or_value_err("onodes")?;
    let device = idx2val.ctx.device_type;
    //
    chk2::<f32>(idx2val, num_idx, num_vdim, device).or_value_err("idx2val")?;
    chk1::<u32>(idx2onode, num_idx, device).or_value_err("idx2onode")?;
    chk2::<u32>(onodes, num_onode, num_link, device).or_value_err("onodes")?;
    chk2::<f32>(onode2aggval, num_onode, num_vdim, device).or_value_err("onode2aggval")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::quad_oct_tree::aggregate(
                num_vdim as usize,
                slice!(idx2val, f32).or_value_err("idx2val")?,
                slice!(idx2onode, u32).or_value_err("idx2onode")?,
                num_link as usize,
                slice!(onodes, u32).or_value_err("onodes")?,
                slice_mut!(onode2aggval, f32).or_value_err("onode2aggval")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::quad_oct_tree::aggregate(
                stream(stream_ptr)?,
                num_vdim as usize,
                &cuvec(idx2val)?,
                &cuvec(idx2onode)?,
                num_link as usize,
                &cuvec(onodes)?,
                &cuvec_mut(onode2aggval)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}
