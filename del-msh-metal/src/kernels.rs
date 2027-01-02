//! Source code of the kernels, which are compiled at run time so that Xcode is not necessary for the build

use del_objc2_metal::Module;

pub(crate) const VTX2VTX: Module = Module {
    name: "vtx2vtx",
    source: include_str!("../metal/vtx2vtx.metal"),
};

pub(crate) const LINEAR_SOLVER_CG: Module = Module {
    name: "linear_solver/cg",
    source: include_str!("../metal/linear_solver/cg.metal"),
};

pub(crate) const LINEAR_SOLVER_SPARSE_SQUARE: Module = Module {
    name: "linear_solver/sparse_square",
    source: include_str!("../metal/linear_solver/sparse_square.metal"),
};

pub(crate) const TRIMESH2_SOLID: Module = Module {
    name: "trimesh2_solid",
    source: include_str!("../metal/trimesh2_solid.metal"),
};

pub(crate) const TETMESH_SOLID: Module = Module {
    name: "tetmesh_solid",
    source: include_str!("../metal/tetmesh_solid.metal"),
};
