use crate::error::{unsupported_device, value_err, OrPyErr};
use del_dlpack::{
    check_2d_tensor as chk2, dlpack, get_managed_tensor_from_pyany as get_tensor,
    get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(bvhnode2aabb_update_aabb, m)?)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[pyo3::pyfunction]
pub fn bvhnode2aabb_update_aabb(
    _py: Python<'_>,
    node2aabb: &Bound<'_, PyAny>,
    i_node: usize,
    node2elem_btree: &Bound<'_, PyAny>,
    elem2vtx: &Bound<'_, PyAny>,
    vtx2xyz0: &Bound<'_, PyAny>,
    vtx2xyz1: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let node2aabb = get_tensor(node2aabb)?;
    let node2elem_btree = get_tensor(node2elem_btree)?;
    let elem2vtx = get_tensor(elem2vtx)?;
    let vtx2xyz0 = get_tensor(vtx2xyz0)?;
    let vtx2xyz1 = get_tensor(vtx2xyz1)?;
    //
    let device = node2aabb.ctx.device_type;
    let num_vtx0 = shape(vtx2xyz0, 0).or_value_err("vtx2xyz0")?;
    let num_vtx1 = shape(vtx2xyz1, 0).or_value_err("vtx2xyz1")?;
    let num_dim = shape(vtx2xyz0, 1).or_value_err("vtx2xyz0")?;
    let num_node = shape(node2aabb, 0).or_value_err("node2aabb")?;
    let num_elem = shape(elem2vtx, 0).or_value_err("elem2vtx")?;
    let num_noel = shape(elem2vtx, 1).or_value_err("elem2vtx")?;
    //
    chk2::<f32>(node2aabb, num_node, num_dim * 2, device).or_value_err("node2aabb")?;
    chk2::<u32>(node2elem_btree, num_node, 3, device).or_value_err("node2elem_btree")?;
    chk2::<f32>(vtx2xyz0, num_vtx0, num_dim, device).or_value_err("vtx2xyz0")?;
    chk2::<f32>(vtx2xyz1, num_vtx1, num_dim, device).or_value_err("vtx2xyz1")?;
    chk2::<u32>(elem2vtx, num_elem, num_noel, device).or_value_err("elem2vtx")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let vtx2xyz0 = slice!(vtx2xyz0, f32)
                .or_value_err("vtx2xyz0")?
                .as_chunks::<3>()
                .0;
            let vtx2xyz1 = slice!(vtx2xyz1, f32)
                .or_value_err("vtx2xyz1")?
                .as_chunks::<3>()
                .0;
            let vtx2xyz1 = if vtx2xyz0.len() == vtx2xyz1.len() {
                Some(vtx2xyz1)
            } else {
                None
            };
            match (num_dim, num_noel) {
                (3, 3) => {
                    del_msh_cpu::bvhnode2aabb3::update_for_uniform_mesh_with_bvh::<u32, f32, 3>(
                        slice_mut!(node2aabb, f32)
                            .or_value_err("node2aabb")?
                            .as_chunks_mut::<6>()
                            .0,
                        i_node,
                        slice!(node2elem_btree, u32)
                            .or_value_err("node2elem_btree")?
                            .as_chunks::<3>()
                            .0,
                        slice!(elem2vtx, u32)
                            .or_value_err("elem2vtx")?
                            .as_chunks::<3>()
                            .0,
                        vtx2xyz0,
                        vtx2xyz1,
                    );
                }
                _ => {
                    return Err(value_err(format!(
                        "unsupported pair of num_dim {num_dim} and num_noel {num_noel}"
                    )))
                }
            }
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::bvhnode2aabb3::update_for_trimesh_with_bvh(
                stream(stream_ptr)?,
                &cuvec_mut(node2aabb)?,
                &cuvec(node2elem_btree)?,
                &cuvec(elem2vtx)?,
                &cuvec(vtx2xyz0)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}
