use del_dlpack::{
    check_1d_tensor, check_2d_tensor, dlpack::device_type_codes::CPU,
    get_managed_tensor_from_pyany as get_tensor, make_capsule_from_vec as capsule, slice,
};
use pyo3::exceptions::{PyIOError, PyOverflowError, PyValueError};
use pyo3::prelude::*;

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(polyline_vtx2xyz_from_helix, m)?)?;
    m.add_function(wrap_pyfunction!(polyline_vtx2framex_from_vtx2xyz, m)?)?;
    m.add_function(wrap_pyfunction!(polyline_vtx2vtx_rods, m)?)?;
    m.add_function(wrap_pyfunction!(polyline_save_wavefront_obj, m)?)?;
    Ok(())
}

fn positions<'a>(vtx2xyz: &'a Bound<PyAny>) -> PyResult<&'a [[f32; 3]]> {
    let tensor = get_tensor(vtx2xyz)?;
    check_2d_tensor::<f32>(tensor, -1, 3, CPU).map_err(PyValueError::new_err)?;
    let data = slice!(tensor, f32).ok_or_else(|| PyValueError::new_err("invalid vtx2xyz"))?;
    Ok(data.as_chunks::<3>().0)
}

#[pyfunction]
fn polyline_vtx2xyz_from_helix(
    py: Python,
    num_vtx: usize,
    elen: f32,
    rad: f32,
    pitch: f32,
) -> Py<PyAny> {
    let xyz = del_msh_cpu::polyline3::helix(num_vtx, elen, rad, pitch);
    capsule(py, vec![num_vtx as i64, 3], xyz.into_flattened())
}

#[pyfunction]
fn polyline_vtx2framex_from_vtx2xyz(py: Python, vtx2xyz: &Bound<PyAny>) -> PyResult<Py<PyAny>> {
    let xyz = positions(vtx2xyz)?;
    if xyz.len() < 2 {
        return Err(PyValueError::new_err(
            "frames require at least two vertices",
        ));
    }
    let frames = del_msh_cpu::polyline3::vtx2framex(xyz);
    Ok(capsule(
        py,
        vec![frames.len() as i64, 3],
        frames.into_flattened(),
    ))
}

#[pyfunction]
fn polyline_vtx2vtx_rods(py: Python, hair2root: &Bound<PyAny>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let tensor = get_tensor(hair2root)?;
    // Keep the original NumPy uintp interface alongside the usual uint32 indices.
    let use_u32 = del_dlpack::is_equal::<u32>(&tensor.dtype);
    let converted;
    let roots = if use_u32 {
        check_1d_tensor::<u32>(tensor, -1, CPU).map_err(PyValueError::new_err)?;
        let data = slice!(tensor, u32).ok_or_else(|| PyValueError::new_err("invalid hair2root"))?;
        converted = data.iter().map(|&i| i as usize).collect::<Vec<_>>();
        converted.as_slice()
    } else {
        check_1d_tensor::<usize>(tensor, -1, CPU).map_err(PyValueError::new_err)?;
        slice!(tensor, usize).ok_or_else(|| PyValueError::new_err("invalid hair2root"))?
    };
    if roots.first() != Some(&0) || roots.windows(2).any(|w| w[1].saturating_sub(w[0]) < 2) {
        return Err(PyValueError::new_err(
            "hair2root must start at zero and contain at least two vertices per strand",
        ));
    }
    let (offsets, neighbors) = del_msh_cpu::polyline::vtx2vtx_rods(roots);
    let to_capsule = |data: Vec<usize>| -> PyResult<Py<PyAny>> {
        let shape = vec![data.len() as i64];
        if use_u32 {
            let values = data
                .into_iter()
                .map(u32::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| PyOverflowError::new_err("rod adjacency exceeds uint32"))?;
            Ok(capsule(py, shape, values))
        } else {
            Ok(capsule(py, shape, data))
        }
    };
    Ok((to_capsule(offsets)?, to_capsule(neighbors)?))
}

#[pyfunction]
fn polyline_save_wavefront_obj(vtx2xyz: &Bound<PyAny>, path: String) -> PyResult<()> {
    let xyz = positions(vtx2xyz)?;
    if xyz.is_empty() {
        return Err(PyValueError::new_err("cannot export an empty polyline"));
    }
    del_msh_cpu::io_wavefront_obj::save_vtx2xyz_as_polyline(path, xyz)
        .map_err(|e| PyIOError::new_err(e.to_string()))
}
