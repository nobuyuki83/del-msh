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
    let num_vtx0 = shape(vtx2xyz0, 0).unwrap();
    let num_vtx1 = shape(vtx2xyz1, 0).unwrap();
    let num_dim = shape(vtx2xyz0, 1).unwrap();
    let num_node = shape(node2aabb, 0).unwrap();
    let num_elem = shape(elem2vtx, 0).unwrap();
    let num_noel = shape(elem2vtx, 1).unwrap();
    //
    chk2::<f32>(node2aabb, num_node, num_dim * 2, device).unwrap();
    chk2::<u32>(node2elem_btree, num_node, 3, device).unwrap();
    chk2::<f32>(vtx2xyz0, num_vtx0, num_dim, device).unwrap();
    chk2::<f32>(vtx2xyz1, num_vtx1, num_dim, device).unwrap();
    chk2::<u32>(elem2vtx, num_elem, num_noel, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let vtx2xyz0 = slice!(vtx2xyz0, f32).unwrap().as_chunks::<3>().0;
            let vtx2xyz1 = slice!(vtx2xyz1, f32).unwrap().as_chunks::<3>().0;
            let vtx2xyz1 = if vtx2xyz0.len() == vtx2xyz1.len() {
                Some(vtx2xyz1)
            } else {
                None
            };
            match (num_dim, num_noel) {
                (3, 3) => {
                    del_msh_cpu::bvhnode2aabb3::update_for_uniform_mesh_with_bvh::<u32, f32, 3>(
                        slice_mut!(node2aabb, f32).unwrap().as_chunks_mut::<6>().0,
                        i_node,
                        slice!(node2elem_btree, u32).unwrap().as_chunks::<3>().0,
                        slice!(elem2vtx, u32).unwrap().as_chunks::<3>().0,
                        vtx2xyz0,
                        vtx2xyz1,
                    );
                }
                _ => {
                    todo!()
                }
            }
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::bvhnode2aabb3::update_for_trimesh_with_bvh(
                stream(stream_ptr),
                &cuvec_mut(node2aabb),
                &cuvec(node2elem_btree),
                &cuvec(elem2vtx),
                &cuvec(vtx2xyz0),
            )
            .unwrap();
        }
        _ => {
            todo!()
        }
    }
    Ok(())
}
