use crate::vtx2xy::{positions_f64, Float64};
use del_dlpack::{
    check_2d_tensor, dlpack, get_managed_tensor_from_pyany as get_tensor,
    make_capsule_from_vec as capsule, slice,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(polyloop2_area, m)?)?;
    m.add_function(wrap_pyfunction!(polyloop2_tesselation2d, m)?)?;
    m.add_function(wrap_pyfunction!(polyloop3_tube_mesh_avoid_intersection, m)?)?;
    Ok(())
}

fn positions_f32(tensor: &dlpack::Tensor) -> PyResult<&[[f32; 2]]> {
    check_2d_tensor::<f32>(tensor, -1, 2, dlpack::device_type_codes::CPU)
        .map_err(PyValueError::new_err)?;
    let data = slice!(tensor, f32).ok_or_else(|| PyValueError::new_err("invalid vtx2xy"))?;
    Ok(data.as_chunks::<2>().0)
}

#[pyfunction]
fn polyloop2_area(vtx2xy: &Bound<PyAny>) -> PyResult<f64> {
    let tensor = get_tensor(vtx2xy)?;
    if del_dlpack::is_equal::<Float64>(&tensor.dtype) {
        Ok(del_msh_cpu::polyloop2::area(positions_f64(tensor)?))
    } else {
        Ok(f64::from(del_msh_cpu::polyloop2::area(positions_f32(
            tensor,
        )?)))
    }
}

#[pyfunction]
fn polyloop2_tesselation2d(
    py: Python,
    vtx2xy: &Bound<PyAny>,
    resolution_edge: f32,
    resolution_face: f32,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let points = positions_f32(get_tensor(vtx2xy)?)?;
    if points.len() < 3 || points.as_flattened().iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(
            "expected at least three finite vertices",
        ));
    }
    if points.first() == points.last() || points.windows(2).any(|w| w[0] == w[1]) {
        return Err(PyValueError::new_err(
            "the loop must not contain zero-length edges",
        ));
    }
    if let Some((e0, e1)) = del_msh_cpu::polyloop2::find_intersecting_edges(points) {
        return Err(PyValueError::new_err(format!(
            "the loop must not intersect or touch itself, but the edges {e0} and {e1} do"
        )));
    }
    let points_f64: Vec<[f64; 2]> = points.iter().map(|p| p.map(f64::from)).collect();
    if del_msh_cpu::polyloop2::area(&points_f64) <= 0. {
        return Err(PyValueError::new_err("the loop must be counterclockwise"));
    }
    // The CPU mesher squares its length threshold. Disable interior refinement
    // for the original Python API's default and near-zero resolutions.
    let target = if resolution_face > 1.0e-10 {
        resolution_face
    } else {
        f32::INFINITY
    };
    let (tri2vtx, vtx2xy) = del_msh_cpu::trimesh2_dynamic::meshing_from_polyloop2::<u32, f32>(
        points,
        resolution_edge,
        target,
    );
    Ok((
        capsule(py, vec![tri2vtx.len() as i64, 3], tri2vtx.into_flattened()),
        capsule(py, vec![vtx2xy.len() as i64, 2], vtx2xy.into_flattened()),
    ))
}

/// Tube mesh around a closed 3D loop. Around each loop vertex, eight points move by `step`
/// perpendicular to the loop, then `num_iter` more steps away from the loop.
/// `vtx2xyz` is (num_vtx, 3) float32 or float64, without a repeated endpoint.
/// Returns `tri2vtx` (num_vtx * 16, 3) uint32 and `vtx2xyz` (num_vtx * 8, 3) of the same dtype.
/// The computation is done in float64.
#[pyfunction]
fn polyloop3_tube_mesh_avoid_intersection(
    py: Python,
    vtx2xyz: &Bound<PyAny>,
    step: f64,
    num_iter: usize,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let tensor = get_tensor(vtx2xyz)?;
    let cpu = dlpack::device_type_codes::CPU;
    let is_f64 = del_dlpack::is_equal::<Float64>(&tensor.dtype);
    let vtx2xyz: Vec<[f64; 3]> = if is_f64 {
        check_2d_tensor::<Float64>(tensor, -1, 3, cpu).map_err(PyValueError::new_err)?;
        let v = slice!(tensor, f64).ok_or_else(|| PyValueError::new_err("invalid vtx2xyz"))?;
        v.as_chunks::<3>().0.to_vec()
    } else {
        check_2d_tensor::<f32>(tensor, -1, 3, cpu).map_err(PyValueError::new_err)?;
        let v = slice!(tensor, f32).ok_or_else(|| PyValueError::new_err("invalid vtx2xyz"))?;
        v.as_chunks::<3>()
            .0
            .iter()
            .map(|p| p.map(f64::from))
            .collect()
    };
    if vtx2xyz.len() < 3 || vtx2xyz.as_flattened().iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(
            "expected at least three finite vertices",
        ));
    }
    if vtx2xyz.first() == vtx2xyz.last() || vtx2xyz.windows(2).any(|w| w[0] == w[1]) {
        return Err(PyValueError::new_err(
            "the loop must not contain zero-length edges",
        ));
    }
    let vtx2bin = del_msh_cpu::polyloop3::smooth_frame(&vtx2xyz);
    let (tri2vtx, vtx2xyz1) =
        del_msh_cpu::polyloop3::tube_mesh_avoid_intersection(&vtx2xyz, &vtx2bin, step, num_iter);
    let num_tri = tri2vtx.len() as i64;
    let num_vtx1 = vtx2xyz1.len() as i64;
    let tri2vtx: Vec<u32> = tri2vtx.as_flattened().iter().map(|&i| i as u32).collect();
    let vtx2xyz1 = vtx2xyz1.into_flattened();
    Ok((
        capsule(py, vec![num_tri, 3], tri2vtx),
        if is_f64 {
            capsule(
                py,
                vec![num_vtx1, 3],
                vtx2xyz1.into_iter().map(Float64).collect(),
            )
        } else {
            capsule(
                py,
                vec![num_vtx1, 3],
                vtx2xyz1.into_iter().map(|x| x as f32).collect(),
            )
        },
    ))
}
