use crate::error::OrPyErr;
use del_dlpack::{
    check_2d_tensor as chk2, dlpack, get_managed_tensor_from_pyany as get_tensor,
    get_shape_tensor as shape, make_capsule_from_vec as capsule, slice,
};
use pyo3::prelude::PyModule;
use pyo3::{pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(io_vtk_write_mix_mesh, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        io_vtk_write_points_with_velocity,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(io_vtk_load_tet_mesh, m)?)?;
    Ok(())
}

#[pyfunction]
fn io_vtk_write_mix_mesh(
    _py: Python<'_>,
    path: String,
    vtx2xyz: &Bound<'_, PyAny>,
    tet2vtx: &Bound<'_, PyAny>,
    pyrmd2vtx: &Bound<'_, PyAny>,
    prism2vtx: &Bound<'_, PyAny>,
    hex2vtx: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let tet2vtx = get_tensor(tet2vtx)?;
    let pyrmd2vtx = get_tensor(pyrmd2vtx)?;
    let prism2vtx = get_tensor(prism2vtx)?;
    let hex2vtx = get_tensor(hex2vtx)?;
    //
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    let num_tet = shape(tet2vtx, 0).or_value_err("tet2vtx")?;
    let num_pyrmd = shape(pyrmd2vtx, 0).or_value_err("pyrmd2vtx")?;
    let num_prism = shape(prism2vtx, 0).or_value_err("prism2vtx")?;
    let num_hex = shape(hex2vtx, 0).or_value_err("hex2vtx")?;
    //
    chk2::<f32>(vtx2xyz, num_vtx, 3, dlpack::device_type_codes::CPU).or_value_err("vtx2xyz")?;
    chk2::<u32>(tet2vtx, num_tet, 4, dlpack::device_type_codes::CPU).or_value_err("tet2vtx")?;
    chk2::<u32>(pyrmd2vtx, num_pyrmd, 5, dlpack::device_type_codes::CPU)
        .or_value_err("pyrmd2vtx")?;
    chk2::<u32>(prism2vtx, num_prism, 6, dlpack::device_type_codes::CPU)
        .or_value_err("prism2vtx")?;
    chk2::<u32>(hex2vtx, num_hex, 8, dlpack::device_type_codes::CPU).or_value_err("hex2vtx")?;
    //
    let vtx2xyz = slice!(vtx2xyz, f32).or_value_err("vtx2xyz")?;
    let tet2vtx = slice!(tet2vtx, u32).or_value_err("tet2vtx")?;
    let pyrmd2vtx = slice!(pyrmd2vtx, u32).or_value_err("pyrmd2vtx")?;
    let prism2vtx = slice!(prism2vtx, u32).or_value_err("prism2vtx")?;
    let hex2vtx = slice!(hex2vtx, u32).or_value_err("hex2vtx")?;
    //
    let mut file = std::fs::File::create(&path)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{path}: {e}")))?;
    del_msh_cpu::io::vtk::write_vtk_points(&mut file, "vtx2xyz", vtx2xyz.as_chunks::<3>().0)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{path}: {e}")))?;
    del_msh_cpu::io::vtk::write_vtk_cells_mix::<u32>(
        &mut file,
        tet2vtx.as_chunks::<4>().0,
        pyrmd2vtx.as_chunks::<5>().0,
        prism2vtx.as_chunks::<6>().0,
        hex2vtx.as_chunks::<8>().0,
    )
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{path}: {e}")))?;
    Ok(())
}

#[pyfunction]
fn io_vtk_write_points_with_velocity(
    _py: Python<'_>,
    path: String,
    vtx2xyz: &Bound<'_, PyAny>,
    vtx2velocity: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let vtx2velocity = get_tensor(vtx2velocity)?;
    //
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, dlpack::device_type_codes::CPU).or_value_err("vtx2xyz")?;
    chk2::<f32>(vtx2velocity, num_vtx, 3, dlpack::device_type_codes::CPU)
        .or_value_err("vtx2velocity")?;
    //
    let mut file = std::fs::File::create(&path)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{path}: {e}")))?;
    del_msh_cpu::io::vtk::write_vtk_points_with_velocity(
        &mut file,
        slice!(vtx2xyz, f32)
            .or_value_err("vtx2xyz")?
            .as_chunks::<3>()
            .0,
        slice!(vtx2velocity, f32)
            .or_value_err("vtx2velocity")?
            .as_chunks::<3>()
            .0,
    )
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{path}: {e}")))?;
    Ok(())
}

#[pyfunction]
fn io_vtk_load_tet_mesh(
    py: Python<'_>,
    path: String,
) -> PyResult<(pyo3::Py<PyAny>, pyo3::Py<PyAny>)> {
    let path = std::path::Path::new(&path);
    let (tet2vtx, vtx2xyz) = del_msh_cpu::io::vtk::load_tet_mesh(path);
    let num_tet = tet2vtx.len() as i64;
    let num_vtx = vtx2xyz.len() as i64;
    let tet2vtx_u32: Vec<u32> = tet2vtx
        .into_flattened()
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let tet2vtx = capsule(py, vec![num_tet, 4], tet2vtx_u32);
    let vtx2xyz = capsule(py, vec![num_vtx, 3], vtx2xyz.into_flattened());
    Ok((tet2vtx, vtx2xyz))
}
