# del-msh-dlpack

[![license](https://img.shields.io/github/license/nobuyuki83/del-msh)](https://github.com/nobuyuki83/del-msh/blob/main/LICENSE)

Python bindings 🐍 of [del-msh](https://github.com/nobuyuki83/del-msh), a mesh processing library in Rust 🦀 for computer graphics research 🧑‍🔬 and prototyping 🪚.

- Meshes are plain PyTorch tensors or NumPy arrays, which are passed to Rust without copying through [DLPack](https://github.com/dmlc/dlpack).
- Many functions run both on the CPU and on the GPU (CUDA). The device of the input tensors decides where the computation runs.
- Rendering functions such as depth, silhouette and interpolation are differentiable with PyTorch autograd.

> [!WARNING]
> This package is in its initial development phase. The API may change without notice.

## Installation

Python 3.10 or later is required. The package is not on PyPI. PyTorch and NumPy are not installed automatically, so install the ones you use.

### Prebuilt wheels (Windows, CUDA)

Download the wheel for your Python and CUDA versions from the [releases](https://github.com/nobuyuki83/del-msh/releases), and install it with `pip install`.
For example, `cu128-cp312` in the file name means CUDA 12.8 and Python 3.12.

### Build from source

Install [Rust](https://rustup.rs/), activate a Python virtual environment, and run:

```sh
git clone https://github.com/nobuyuki83/del-msh.git
cd del-msh/del-msh-dlpack
pip install maturin torch numpy
maturin develop --release
```

To use the GPU, install the [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) and add the `cuda` feature:

```sh
maturin develop --release --features cuda
```

- **Linux**: `nvcc` must be in `PATH`. The toolkit is expected at `/usr/local/cuda`. Leave `CUDA_PATH` unset.
- **Windows**: set `CUDA_PATH` to the directory of the toolkit. If `nvcc` does not find the C++ compiler, set `NVCC_CCBIN` to the directory of `cl.exe`.

To use the GPU of a Mac, add the `metal` feature. Xcode is not necessary. PyTorch 2.10 or later is required.

```sh
maturin develop --release --features metal
```

Metal is supported only in `graph_screened_poisson`, `laplacian_smoothing` and `multiply_graph_laplacian` of `Vtx2Vtx` for now.
Pass tensors on the device `"mps"`.

## Example

Render the depth of a torus, and compute the gradient of a loss with respect to the vertex positions.

```python
import torch
import del_msh_dlpack.Mat44.torch as Mat44
import del_msh_dlpack.Pix2Depth.torch as Pix2Depth
import del_msh_dlpack.Pix2Tri.torch as Pix2Tri
import del_msh_dlpack.TriMesh3.torch as TriMesh3

device = "cpu"  # "cuda" if the package is built with the `cuda` feature

# tri2vtx: (num_tri, 3) uint32, vtx2xyz: (num_vtx, 3) float32
tri2vtx, vtx2xyz = TriMesh3.torus(1.0, 0.3, 64, 32)
tri2vtx, vtx2xyz = tri2vtx.to(device), vtx2xyz.to(device)
vtx2xyz.requires_grad = True

# find the triangle at each pixel by ray casting with a bounding volume hierarchy (BVH)
img_shape = (128, 128)  # width, height
transform_world2ndc = Mat44.from_uniform_scale(0.7, device)
transform_ndc2world = transform_world2ndc.inverse().contiguous()
node2tri_btree, node2aabb = TriMesh3.make_bvhnodes_bvhnode2aabb(tri2vtx, vtx2xyz)
pix2tri = Pix2Tri.by_raycasting(
    tri2vtx, vtx2xyz, node2tri_btree, node2aabb, transform_ndc2world, img_shape
)

# differentiable depth
pix2depth = Pix2Depth.AutogradFunction.apply(
    vtx2xyz, pix2tri, tri2vtx, transform_ndc2world
)
loss = pix2depth.square().sum()
loss.backward()
print(pix2depth.shape, vtx2xyz.grad.shape)
```

The topology functions also accept NumPy arrays through the `numpy` submodules.

```python
import numpy as np
import del_msh_dlpack.Vtx2Vtx.numpy as Vtx2Vtx

# two triangles sharing an edge
tri2vtx = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.uint32)
vtx2idx, idx2vtx = Vtx2Vtx.from_uniform_mesh(tri2vtx, 4, False)
print(idx2vtx[vtx2idx[0] : vtx2idx[1]])  # neighbors of vertex 0
```

More examples are in the [tests](https://github.com/nobuyuki83/del-msh/tree/main/del-msh-dlpack/tests), including the optimization of shapes from images (`test_shapeopt_*.py`).

## Conventions

Each module has a `torch` submodule, a `numpy` submodule, or both (e.g., `del_msh_dlpack.TriMesh3.torch`).

Arrays are named `source2target`: the source is what indexes the array, and the target is what each entry stores.

| Array | Shape | Each entry stores |
| --- | --- | --- |
| `vtx2xyz` | `(num_vtx, 3)` float32 | 3D coordinates |
| `tri2vtx` | `(num_tri, 3)` uint32 | three vertex indices |
| `pix2tri` | `(height, width)` uint32 | triangle index at the pixel, or the maximum of uint32 for the background |
| `node2tri_btree` | `(num_node, 3)` uint32 | BVH topology with a triangle index in each leaf |
| `node2aabb` | `(num_node, 6)` float32 | axis-aligned bounding box |

Variable-length adjacency is stored as a pair of arrays, an offset array and an index array (as in the compressed sparse row format).
For example, the neighbors of vertex `i` are `idx2vtx[vtx2idx[i]:vtx2idx[i + 1]]`.

Indices are `uint32`, coordinates are mostly `float32`, and arrays must be contiguous.

## Features

| Category | Functionality | Modules |
| --- | --- | --- |
| Mesh generation | sphere, torus, capsule, cylinder, hemisphere | `TriMesh3` |
| | triangulation of a 2D loop, tube around a 3D loop | `PolyLoop` |
| Topology | adjacency of vertices, edges and elements | `Vtx2Vtx`, `Vtx2Elem`, `Edge2Vtx`, `Edge2Elem`, `UniformMesh` |
| | vertex coloring | `Vtx2Color` |
| | subdivision, extraction, unification of indices | `TriMesh`, `PolygonMesh`, `PolyhedronMesh` |
| Input / output | OBJ, OFF, VTK, Nastran | `IoWavefrontObj`, `IoOff`, `IoVtk`, `TriMesh3` |
| Spatial search | bounding volume hierarchy (BVH), quadtree / octree, Kd-tree | `TriMesh3`, `Mortons`, `QuadOctTree`, `KdTree` |
| | nearest face, element containing a point | `PolygonMesh3`, `PolyhedronMesh` |
| Geometry processing | normal, area, cotangent Laplacian, sampling | `TriMesh3`, `TriMesh` |
| | smoothing on a graph and on a grid | `Vtx2Vtx`, `Grid2PartiallyFixed` |
| Rendering | ray casting, rasterization, interpolation, depth | `Pix2Tri`, `Pix2Depth` |
| | silhouette gradient, antialiasing | `EdgeGrad`, `DifferentiableAntialias` |
| | transformation matrices, cameras | `Mat44`, `PerspectiveCamera`, `Vtx2Xyz` |
| Numerical methods | N-body summation, boundary element method, sparse matrix | `NBody`, `TriMesh3_Bem`, `SparseSquare` |

Some of the functions run only on the CPU. They raise an exception for tensors on the GPU.

## Errors

An invalid argument raises an exception with the name of the argument and the location in the Rust code.

```text
ValueError: vtx2ave: ... mismatch first size 3 should be 2 [del-msh-dlpack/src/vtx2vtx.rs:111]
```

| Exception | Cause |
| --- | --- |
| `ValueError` | the shape, the data type or the device of an array is wrong |
| `NotImplementedError` | the device is not supported, or the package is built without the `cuda` or `metal` feature |
| `RuntimeError` | CUDA or Metal failed |

Many of the `torch` functions check the arguments in Python first, and raise `AssertionError`.

## Test

```sh
pip install pytest pillow
python -m pytest
```

## Related projects

- [del-msh-cpu](https://crates.io/crates/del-msh-cpu): the Rust crate with the CPU implementation
- [del-dlpack](https://github.com/nobuyuki83/del-dlpack): exchange of tensors between Rust and Python

## License

[MIT](https://github.com/nobuyuki83/del-msh/blob/main/LICENSE)
