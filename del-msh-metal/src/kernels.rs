//! Source code of the kernels, which are compiled at run time so that Xcode is not necessary for the build

/// * `module` - name of the file in the `metal` directory
pub(crate) fn get(module: &str) -> Option<&'static str> {
    match module {
        "array1d" => Some(include_str!("../metal/array1d.metal")),
        "vtx2vtx" => Some(include_str!("../metal/vtx2vtx.metal")),
        _ => None,
    }
}
