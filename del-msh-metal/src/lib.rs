#![cfg(target_os = "macos")]

//! Metal implementation of the mesh operations, callable from Rust.
//!
//! The modules and the functions have the same names as the CPU version in `del_msh_cpu`.
//! * The first argument `queue` is a command queue. The functions return after the GPU finished the computation.
//! * Arrays are on the device of the queue. The arrays that the function writes are [`MtlVecMut`],
//!   and the others are [`MtlVec`]. The size of the arrays is checked, but the indices in them are not.

pub use del_objc2_metal::{self, objc2, objc2_metal};

mod kernels;
pub mod linear_solver;
#[cfg(test)]
mod test_util;
pub mod tetmesh_solid;
pub mod trimesh2_solid;
pub mod vtx2vtx;

pub use del_objc2_metal::{create_command_queue, Element, MtlVec, MtlVecMut, Queue};
