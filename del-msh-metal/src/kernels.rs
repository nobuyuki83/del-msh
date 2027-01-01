//! Source code of the kernels, which are compiled at run time so that Xcode is not necessary for the build

use del_objc2_metal::Module;

pub(crate) const VTX2VTX: Module = Module {
    name: "vtx2vtx",
    source: include_str!("../metal/vtx2vtx.metal"),
};
