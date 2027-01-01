// raise a Python exception with the functions in `error.rs` instead of a panic
#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::todo)]

use del_dlpack::pyo3;
//
use pyo3::prelude::PyModuleMethods;
use pyo3::{types::PyModule, Bound, PyResult, Python};

mod array1d;
mod bvhnode2aabb;
#[cfg(feature = "cuda")]
mod cuda;
mod differentiable_antialias;
mod edge2elem;
mod edge2vtx;
mod edgegrad;
mod error;
mod grid2_partially_fixed;
mod io_cfd_mesh_txt;
mod io_nastran;
mod io_off;
mod io_vtk;
mod io_wavefront_obj;
mod kdtree;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
mod mix_mesh;
mod mortons;
mod nbody;
mod offset_array;
mod pix2depth;
mod pix2tri;
mod polygon_mesh;
mod polygon_mesh3;
mod polyhedron_mesh;
mod polyline;
mod polyloop;
mod quad_oct_tree;
mod sparse_solver;
mod trimesh;
mod trimesh3;
mod trimesh3_bem;
mod trimesh3_primitive;
mod uniform_mesh;
mod vtx2color_pbd;
mod vtx2elem;
mod vtx2vtx;
mod vtx2xy;

#[pyo3::pymodule]
#[pyo3(name = "del_msh_dlpack")]
fn del_msh_dlpack_(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(get_cuda_driver_version, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(get_ptx_compiler_version, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(is_metal_supported, m)?)?;
    trimesh::add_functions(_py, m)?;
    sparse_solver::add_functions(_py, m)?;
    trimesh3::add_functions(_py, m)?;
    pix2tri::add_functions(_py, m)?;
    pix2depth::add_functions(_py, m)?;
    trimesh3_primitive::add_functions(_py, m)?;
    edge2vtx::add_functions(_py, m)?;
    edge2elem::add_functions(_py, m)?;
    vtx2vtx::add_functions(_py, m)?;
    vtx2elem::add_functions(_py, m)?;
    vtx2color_pbd::add_functions(_py, m)?;
    kdtree::add_functions(_py, m)?;
    mix_mesh::add_functions(_py, m)?;
    mortons::add_functions(_py, m)?;
    array1d::add_functions(_py, m)?;
    quad_oct_tree::add_functions(_py, m)?;
    polyhedron_mesh::add_functions(_py, m)?;
    polygon_mesh::add_functions(_py, m)?;
    polygon_mesh3::add_functions(_py, m)?;
    polyline::add_functions(_py, m)?;
    polyloop::add_functions(_py, m)?;
    offset_array::add_functions(_py, m)?;
    bvhnode2aabb::add_functions(_py, m)?;
    differentiable_antialias::add_functions(_py, m)?;
    nbody::add_functions(_py, m)?;
    io_nastran::add_functions(_py, m)?;
    io_wavefront_obj::add_functions(_py, m)?;
    io_off::add_functions(_py, m)?;
    io_cfd_mesh_txt::add_functions(_py, m)?;
    io_vtk::add_functions(_py, m)?;
    edgegrad::add_functions(_py, m)?;
    grid2_partially_fixed::add_functions(_py, m)?;
    trimesh3_bem::add_functions(_py, m)?;
    uniform_mesh::add_functions(_py, m)?;
    Ok(())
}

// --------------------------------

#[pyo3::pyfunction]
pub fn get_cuda_driver_version() -> PyResult<(u32, u32)> {
    #[cfg(feature = "cuda")]
    {
        use crate::error::OrPyErr;
        use del_dlpack::del_cudarc::{cu, cuda_check};
        cuda_check!(cu::cuInit(0)).or_runtime_err()?;
        let mut version: i32 = 0;
        cuda_check!(cu::cuDriverGetVersion(&mut version)).or_runtime_err()?;
        let major = (version / 1000) as u32;
        let minor = ((version % 1000) / 10) as u32;
        return Ok((major, minor));
    }
    #[allow(unreachable_code)]
    Ok((u32::MAX, u32::MAX))
}

#[pyo3::pyfunction]
pub fn get_ptx_compiler_version() -> PyResult<(i32, i32, i32)> {
    #[cfg(feature = "cuda")]
    {
        let a = del_dlpack::del_cudarc::get_ptx_compiler_version();
        return Ok(a);
    }
    #[allow(unreachable_code)]
    Ok((-1, -1, -1))
}

/// Whether this package is built with Metal
#[pyo3::pyfunction]
pub fn is_metal_supported() -> bool {
    cfg!(all(feature = "metal", target_os = "macos"))
}
