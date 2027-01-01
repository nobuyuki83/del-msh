use crate::error::OrPyErr;
use del_dlpack::{dlpack, make_capsule_from_vec as capsule};
use pyo3::prelude::PyModule;
use pyo3::{pyfunction, Bound, Py, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(io_wavefront_obj_load, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(io_wavefront_obj_save_tri_mesh, m)?)?;
    Ok(())
}

#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn io_wavefront_obj_load(
    py: Python<'_>,
    path_file: std::path::PathBuf,
) -> PyResult<(
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
    Vec<String>,
    Py<PyAny>,
    Vec<String>,
    String,
)> {
    let mut obj = del_msh_cpu::io::wavefront_obj::WavefrontObj::<u32, f32>::new();
    obj.load(&path_file).map_err(|e| {
        pyo3::exceptions::PyIOError::new_err(format!("{}: {e:#}", path_file.display()))
    })?;

    let indices = |data: Vec<u32>| capsule(py, vec![data.len() as i64], data);
    Ok((
        capsule(
            py,
            vec![obj.vtx2xyz.len() as i64, 3],
            obj.vtx2xyz.into_flattened(),
        ),
        capsule(
            py,
            vec![obj.vtx2uv.len() as i64, 2],
            obj.vtx2uv.into_flattened(),
        ),
        capsule(
            py,
            vec![obj.vtx2nrm.len() as i64, 3],
            obj.vtx2nrm.into_flattened(),
        ),
        indices(obj.elem2idx),
        indices(obj.idx2vtx_xyz),
        indices(obj.idx2vtx_uv),
        indices(obj.idx2vtx_nrm),
        indices(obj.elem2group),
        obj.group2name,
        indices(obj.elem2mtl),
        obj.mtl2name,
        obj.mtl_file_name,
    ))
}

#[pyfunction]
pub fn io_wavefront_obj_save_tri_mesh(
    _py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    path: String,
) -> PyResult<()> {
    let tri2vtx = del_dlpack::get_managed_tensor_from_pyany(tri2vtx)?;
    let vtx2xyz = del_dlpack::get_managed_tensor_from_pyany(vtx2xyz)?;
    let num_tri = del_dlpack::get_shape_tensor(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = del_dlpack::get_shape_tensor(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    //
    del_dlpack::check_2d_tensor::<u32>(tri2vtx, num_tri, 3, dlpack::device_type_codes::CPU)
        .or_value_err("tri2vtx")?;
    del_dlpack::check_2d_tensor::<f32>(vtx2xyz, num_vtx, 3, dlpack::device_type_codes::CPU)
        .or_value_err("vtx2xyz")?;
    //
    let tri2vtx =
        unsafe { del_dlpack::slice_from_tensor::<u32>(tri2vtx) }.or_value_err("tri2vtx")?;
    let vtx2xyz =
        unsafe { del_dlpack::slice_from_tensor::<f32>(vtx2xyz) }.or_value_err("vtx2xyz")?;
    del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path,
        tri2vtx.as_chunks::<3>().0,
        vtx2xyz.as_chunks::<3>().0,
    )
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    Ok(())
}
