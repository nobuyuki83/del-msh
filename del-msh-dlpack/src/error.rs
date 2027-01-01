//! Python exceptions with the location in the Rust code (e.g., `[del-msh-dlpack/src/vtx2vtx.rs:46]`)
//!
//! Call the functions with `#[track_caller]` directly.
//! The location is wrong if they are passed as a function: write `.map_err(|e| value_err(e))` instead of `.map_err(value_err)`.

use del_dlpack::{dlpack, pyo3};
use pyo3::{
    exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError},
    PyErr, PyResult,
};
use std::{fmt::Display, panic::Location};

fn with_location(msg: impl Display, loc: &Location) -> String {
    format!("{msg} [{}:{}]", loc.file(), loc.line())
}

/// `ValueError` for an invalid argument
#[track_caller]
pub fn value_err(msg: impl Display) -> PyErr {
    PyValueError::new_err(with_location(msg, Location::caller()))
}

/// `NotImplementedError` for a device that is not supported in this function or in this build
#[track_caller]
pub fn unsupported_device(device: dlpack::DeviceTypeCode) -> PyErr {
    let msg = if device == dlpack::device_type_codes::GPU && !cfg!(feature = "cuda") {
        "GPU not supported (compile with --features cuda)".to_string()
    } else if device == dlpack::device_type_codes::METAL
        && !cfg!(all(feature = "metal", target_os = "macos"))
    {
        "METAL not supported (compile with --features metal on macOS)".to_string()
    } else {
        format!(
            "this function does not support the device {} (type code: {device})",
            del_dlpack::device_type_code_to_str(device)
        )
    };
    PyNotImplementedError::new_err(with_location(msg, Location::caller()))
}

pub trait OrPyErr<T> {
    /// Raise `ValueError` for the argument `name`
    fn or_value_err(self, name: &str) -> PyResult<T>;
    /// Raise `RuntimeError`, for the failures that are not caused by the arguments (e.g., CUDA and Metal)
    #[cfg_attr(
        not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))),
        allow(dead_code)
    )]
    fn or_runtime_err(self) -> PyResult<T>;
}

impl<T, E: Display> OrPyErr<T> for Result<T, E> {
    #[track_caller]
    fn or_value_err(self, name: &str) -> PyResult<T> {
        let loc = Location::caller();
        self.map_err(|e| PyValueError::new_err(with_location(format_args!("{name}: {e}"), loc)))
    }

    #[track_caller]
    fn or_runtime_err(self) -> PyResult<T> {
        let loc = Location::caller();
        self.map_err(|e| PyRuntimeError::new_err(with_location(e, loc)))
    }
}
