#![cfg(feature = "cuda")]

//! CUDA implementation of the mesh operations, callable from Rust.
//!
//! The modules and the functions have the same names as the CPU version in `del_msh_cpu`.
//! * The first argument `stream` is a stream in the current CUDA context.
//! * Arrays are on the device. The arrays that the function writes are `CuVecMut`, and the others are `CuVec`.
//!   The size of the arrays is checked, but the indices in them are not.
//! * A 4x4 transformation is a `CuVec<f32>` with 16 values in the column-major order.

pub use del_cudarc;

pub mod antialias;
pub mod bvhnode2aabb3;
pub mod bvhnodes_morton;
pub mod edge2elem;
pub mod edge2vtx;
pub mod edgegrad;
pub mod elem2center;
pub mod grid2_partially_fixed;
pub mod kernels;
mod launch;
pub mod mortons;
pub mod nbody;
pub mod pix2depth;
pub mod pix2tri;
pub mod polygon_mesh3;
pub mod polyhedron_mesh;
pub mod quad_oct_tree;
#[cfg(test)]
mod test_util;
pub mod tetmesh_pbd;
pub mod trimesh3;
pub mod trimesh3_bem;
pub mod vtx2color_pbd;
pub mod vtx2elem;
pub mod vtx2vtx;
