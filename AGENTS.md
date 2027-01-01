# AGENTS.md

## Code organization

- Primitive-wise operations (computations on a single geometric primitive such as a point, line/edge, triangle, or tetrahedron, e.g., an analytic kernel integral over a triangle) go into `del-geo-core` (the `del-geo` repository at `../del-geo`), not into this repository.
- This repository (`del-msh`) handles mesh-level operations (topology, BVH, iteration over many elements) and calls the primitive-wise functions in `del-geo-core`.
- While developing a new `del-geo-core` function, use the path dependency in the workspace `Cargo.toml` temporarily. Switch it to the git dependency when committing (see "Committing changes" step 1), and to the published version only when `del-geo-core` is released.

### Matching names across crates

Keep the source file names and the function names in `del-msh-cpu`, `del-msh-cuda`, `del-msh-metal`, and `del-msh-dlpack`
the same as much as possible, so that the implementations of one operation are easy to find in every crate.

- When adding an operation to `del-msh-cuda`, `del-msh-metal` or `del-msh-dlpack`, use the file name and the function name of its `del-msh-cpu` counterpart.
- In `del-msh-dlpack`, prefix the function name with the file name, because all the functions are registered in a single Python module.
- When renaming a file or a function in one crate, rename its counterparts in the other crates too.

| Crate | File | Function |
| --- | --- | --- |
| `del-msh-cpu` | `src/vtx2vtx.rs` | `laplacian_smoothing` |
| `del-msh-cuda` | `src/vtx2vtx.rs` (kernel in `cuda/vtx2vtx.cu`) | `laplacian_smoothing` |
| `del-msh-metal` | `src/vtx2vtx.rs` (kernel in `metal/vtx2vtx.metal`) | `laplacian_smoothing` |
| `del-msh-dlpack` | `src/vtx2vtx.rs` | `vtx2vtx_laplacian_smoothing` |

## Mesh array naming conventions

Use `source2target` for mesh array parameters and local variables. The source identifies
the entity that indexes the array, and the target describes what each entry stores.

| Array name | Indexed by | Each entry stores |
| --- | --- | --- |
| `vtx2xyz` | Vertex | 3D coordinates `[x, y, z]` |
| `vtx2xy` | Vertex | 2D coordinates `[x, y]` |
| `tri2vtx` | Triangle | Three vertex indices `[i0, i1, i2]` |

To distinguish positions at the start and end of a motion, use `vtx2xyz_start` and `vtx2xyz_end`.

### Offset array naming conventions

When a source has a variable number of targets, store them as a pair of arrays (as in the CSR format):
an offset array and an array that lists the targets. Add the `_offset` suffix to the offset array.

| Array name | Indexed by | Each entry stores |
| --- | --- | --- |
| `color2idx_offset` | Color (length: number of colors + 1) | Start position in `idx2vtx` |
| `idx2vtx` | Position in the list | Vertex index |

The vertices of `i_color` are `idx2vtx[color2idx_offset[i_color]..color2idx_offset[i_color + 1]]`.

### BVH array naming conventions

Index BVH arrays by node. Use the `_btree` suffix for the binary tree topology
and choose the name according to the type of element referenced by each leaf.

| Array name | Contents |
| --- | --- |
| `node2tri_btree` | BVH topology with a triangle index in each leaf |
| `node2edge_btree` | BVH topology with an edge index in each leaf |
| `node2elem_btree` | BVH topology with an element index in each leaf, for code shared across element types |
| `node2aabb` | Axis-aligned bounding box of each node, in the same node order as the topology |

## Output files of tests

Tests of `del-msh-cpu` write files directly in `target/out_del_msh_cpu/` with the name
`{source file name}__{test name}.{ext}`, separated by a double underscore.

- Omit the `test_` prefix of the test name (keep names such as `test0` as they are), and do not include the module name.
- If a test writes several files, append `__{detail}` (e.g., the case name, resolution, or frame number).
- When renaming a source file or a test, rename its output files too.

| Test | Output file |
| --- | --- |
| `test_subdivide` in `trimesh.rs` | `trimesh__subdivide.obj` |
| `test_dynamic_rollup` in `trimesh3_shell.rs` | `trimesh3_shell__dynamic_rollup__40.pc2` |

## Committing changes

When asked to commit, follow these steps in order:

1. Check if there is no local external dependency specified by path outside this workspace.
   - For `del-geo` (`del-geo-core` in the workspace `Cargo.toml`, `del-geo-core` and `del-geo-cpp-headers` in `del-msh-cuda/Cargo.toml`):
     do not bump or release `del-geo`. Instead, push `del-geo` first, then switch the path dependency to the
     git dependency of the "for GitHub push" section (e.g., `del-geo-core = { git = "https://github.com/nobuyuki83/del-geo.git", version = "0.1.43"}`),
     run `cargo update -p "git+https://github.com/nobuyuki83/del-geo.git#del-geo-core@<version>"`, and
     `cargo clean -p` the same spec so that the build of the older commit (same version) is not reused.
   - For `del-objc2-metal` in the workspace `Cargo.toml`: push `del-objc2-metal` first, then switch to the git dependency
     in the same way, and run `cargo update -p del-objc2-metal`.
   - Abort if there is any other such external dependency.
2. Run `cargo fmt`.
3. Run `cargo clippy --all-targets -- -D warnings`.
   - If it reports warnings or errors, abort and ask the user to fix automatically.
3. Stage all changes, including new and deleted files, with `git add -A`.
4. Commit with a message that summarizes the changes:
   - First line: a concise summary of about 50 characters, in English, imperative mood
     (e.g. "Add BVH refit for deformed meshes").
   - If needed, add a blank line followed by bullet points explaining what changed and why.

## Pushing changes

**Do not push unless the user explicitly says "push". Exception: the "Version up" procedure may push a tag.**

When asked to push:

1. First execute the procedure in "Committing changes".
2. Run `git push`.


## Version up

1. Check if `cargo publish` is possible by looking at the dependencies in Cargo.toml files. The dependent crate should be published in crates io.
2. Commit the change following "committing changes", abort if there is any errors
3. Check GitHub and check the CI passes or not. If CI does not succeed, abort.
4. Increment the version for "del-msh-cpu" and "del-msh-dlpack"
5. create the tag with the version name (e.g., "v0.1.50") and push the tag
6. Check GitHub and check the CI passes or not. If CI does not succeed, abort.
7. Generate release note in mark down format such that the user can put it on GitHub.