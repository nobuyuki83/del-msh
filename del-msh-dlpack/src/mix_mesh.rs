use crate::error::{unsupported_device, value_err, OrPyErr};
use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(mix_mesh_to_polyhedron_mesh, m)?)?;
    Ok(())
}

#[pyfunction]
fn mix_mesh_to_polyhedron_mesh(
    _py: Python<'_>,
    tet2vtx: &Bound<'_, PyAny>,
    pyrmd2vtx: &Bound<'_, PyAny>,
    prism2vtx: &Bound<'_, PyAny>,
    hex2vtx: &Bound<'_, PyAny>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let tet2vtx = get_tensor(tet2vtx)?;
    let pyrmd2vtx = get_tensor(pyrmd2vtx)?;
    let prism2vtx = get_tensor(prism2vtx)?;
    let hex2vtx = get_tensor(hex2vtx)?;
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let device = tet2vtx.ctx.device_type;
    //
    let num_tet = shape(tet2vtx, 0).or_value_err("tet2vtx")?;
    let num_pyrmd = shape(pyrmd2vtx, 0).or_value_err("pyrmd2vtx")?;
    let num_prism = shape(prism2vtx, 0).or_value_err("prism2vtx")?;
    let num_hex = shape(hex2vtx, 0).or_value_err("hex2vtx")?;
    let num_elem = shape(elem2idx_offset, 0).or_value_err("elem2idx_offset")? - 1;
    let num_idx = shape(idx2vtx, 0).or_value_err("idx2vtx")?;
    //
    if num_elem != num_tet + num_pyrmd + num_prism + num_hex {
        return Err(value_err(format!(
            "elem2idx_offset has {num_elem} elements, which is different from the total of the input meshes"
        )));
    }
    if num_idx != num_tet * 4 + num_pyrmd * 5 + num_prism * 6 + num_hex * 8 {
        return Err(value_err(format!(
            "the size of idx2vtx {num_idx} is different from the total of the input meshes"
        )));
    }
    chk2::<u32>(tet2vtx, num_tet, 4, device).or_value_err("tet2vtx")?;
    chk2::<u32>(pyrmd2vtx, num_pyrmd, 5, device).or_value_err("pyrmd2vtx")?;
    chk2::<u32>(prism2vtx, num_prism, 6, device).or_value_err("prism2vtx")?;
    chk2::<u32>(hex2vtx, num_hex, 8, device).or_value_err("hex2vtx")?;
    chk1::<u32>(elem2idx_offset, num_elem + 1, device).or_value_err("elem2idx_offset")?;
    chk1::<u32>(idx2vtx, num_idx, device).or_value_err("idx2vtx")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::mixed_mesh::to_polyhedron_mesh(
                slice!(tet2vtx, u32)
                    .or_value_err("tet2vtx")?
                    .as_chunks::<4>()
                    .0,
                slice!(pyrmd2vtx, u32)
                    .or_value_err("pyrmd2vtx")?
                    .as_chunks::<5>()
                    .0,
                slice!(prism2vtx, u32)
                    .or_value_err("prism2vtx")?
                    .as_chunks::<6>()
                    .0,
                slice!(hex2vtx, u32)
                    .or_value_err("hex2vtx")?
                    .as_chunks::<8>()
                    .0,
                slice_mut!(elem2idx_offset, u32).or_value_err("elem2idx_offset")?,
                slice_mut!(idx2vtx, u32).or_value_err("idx2vtx")?,
            );
        }
        _ => return Err(unsupported_device(device)),
    }

    Ok(())
}
