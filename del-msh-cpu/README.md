# del-msh-cpu

[![crates.io](https://img.shields.io/crates/v/del-msh-cpu.svg)](https://crates.io/crates/del-msh-cpu)
[![docs.rs](https://docs.rs/del-msh-cpu/badge.svg)](https://docs.rs/del-msh-cpu)
[![license](https://img.shields.io/crates/l/del-msh-cpu.svg)](https://github.com/nobuyuki83/del-msh/blob/main/LICENSE)

A mesh processing library in Rust 🦀 for computer graphics research 🧑‍🔬 and prototyping 🪚.

Meshes are plain arrays such as `&[[usize; 3]]` and `&[[f32; 3]]`, not a dedicated mesh class,
so the functions are easy to combine with your own data structures.

> [!WARNING]
> This crate is in its initial development phase. Releases in the 0.1.x series do not obey SemVer, and the API may change without notice.

## Installation

```sh
cargo add del-msh-cpu
```

## Example

Make a sphere, compute its normals and vertex adjacency, shoot a ray at it, and save it as a Wavefront OBJ file.

```rust
use del_msh_cpu::trimesh3_intersection_ray::TriMesh3WithBvhRef;
use del_msh_cpu::{
    bvhnode2aabb3, bvhnodes_morton, io, trimesh3, trimesh3_intersection_ray,
    trimesh3_primitive, vtx2vtx,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // sphere with radius 1, 16 divisions in latitude and 32 divisions in longitude
    let mesh = trimesh3_primitive::sphere_yup::<usize, f32>(1.0, 16, 32);

    let vtx2nrm = trimesh3::vtx2normal(mesh.as_ref());
    println!("normal of vertex 0: {:?}", vtx2nrm[0]);

    // the neighbors of vertex `i` are `idx2vtx[vtx2idx[i]..vtx2idx[i + 1]]`
    let (vtx2idx, idx2vtx) = vtx2vtx::from_uniform_mesh(&mesh.tri2vtx, mesh.vtx2xyz.len(), false);
    println!(
        "neighbors of vertex 0: {:?}",
        &idx2vtx[vtx2idx[0]..vtx2idx[1]]
    );

    // accelerate the ray query with a bounding volume hierarchy (BVH)
    let node2tri_btree = bvhnodes_morton::from_triangle_mesh(&mesh.tri2vtx, &mesh.vtx2xyz);
    let node2aabb = bvhnode2aabb3::from_uniform_mesh_with_bvh(
        0,
        &node2tri_btree,
        &mesh.tri2vtx,
        &mesh.vtx2xyz,
        None,
    );
    let mesh_bvh = TriMesh3WithBvhRef {
        tri2vtx: &mesh.tri2vtx,
        vtx2xyz: &mesh.vtx2xyz,
        node2tri_btree: &node2tri_btree,
        node2aabb: &node2aabb,
    };
    let (ray_org, ray_dir) = ([0.1, 0.2, 5.0], [0.0, 0.0, -1.0]);
    if let Some((t, point)) = trimesh3_intersection_ray::first_intersection_ray(
        &ray_org,
        &ray_dir,
        &mesh_bvh,
        0,
        f32::MAX,
    ) {
        println!("hit triangle {} at distance {}", point.i_tri, t);
    }

    io::wavefront_obj::save_tri2vtx_vtx2xyz("sphere.obj", &mesh.tri2vtx, &mesh.vtx2xyz)?;
    Ok(())
}
```

## Naming convention

Arrays are named `source2target`: the source is what indexes the array, and the target is what each entry stores.

| Array | Indexed by | Each entry stores |
| --- | --- | --- |
| `vtx2xyz` | vertex | 3D coordinates `[x, y, z]` |
| `vtx2xy` | vertex | 2D coordinates `[x, y]` |
| `tri2vtx` | triangle | three vertex indices |
| `node2tri_btree` | BVH node | BVH topology with a triangle index in each leaf |
| `node2aabb` | BVH node | axis-aligned bounding box |

Variable-length adjacency is stored as a pair of arrays, an offset array and an index array (as in the compressed sparse row format).

## Features

| Category | Functionality | Modules |
| --- | --- | --- |
| Mesh generation | sphere, cylinder, capsule, torus, geodesic polyhedron, etc. | `trimesh3_primitive` |
| | tetrahedral mesh from a signed distance field | `isosurface_stuffing` |
| | 2D triangle meshing, Voronoi diagram, convex hull | `trimesh2_meshing`, `voronoi2`, `convexhull2` |
| | 3D convex hull | `convexhull3` |
| | 3D triangle mesh re-meshing (simplification with quadric error, edge collapse, Delaunay flip, vertex insertion) | `trimesh3_meshing`, `trimesh_topology` |
| Topology | adjacency of vertices, edges and elements | `vtx2vtx`, `vtx2elem`, `edge2vtx`, `elem2elem` |
| | vertex coloring for the parallel Gauss-Seidel method | `vtx2color` |
| | connected components, Loop subdivision | `elem2group`, `trimesh3_subdiv_loop` |
| Input / output | OBJ, OFF, PLY, VTK, Nastran, SVG, PC2 | `io_*` |
| Spatial search | bounding volume hierarchy (BVH), Kd-tree | `bvhnodes_morton`, `bvhnode2aabb3`, `kdtree2` |
| Geometric query | ray intersection, signed distance | `trimesh3_intersection_ray`, `trimesh3_proximity` |
| | self-intersection, continuous collision detection | `trimesh3_intersection`, `trimesh3_intersection_time` |
| Geometry processing | normal, curvature, cotangent Laplacian, sampling | `trimesh3`, `trimesh3_sampling` |
| | smooth cross field | `trimesh3_4rotsym` |
| | cage-based deformation by 3D mean value coordinates | `trimesh3_cagedef` |
| | hierarchical clustering of vertices | `trimesh3_clustering_binary` |
| Simulation | thin shell, elastic solid, plate bending | `trimesh3_shell`, `trimesh2_solid`, `tetmesh_solid`, `hexmesh3_solidhyper`, `trimesh2_plate_bending` |
| | elastic rods, rigid body | `polyline3s`, `rigid3` |
| | elastic bodies with contact by Position Based Dynamics | `tetmesh_pbd` |
| Rendering | ray casting, silhouette gradient, antialiasing | `trimesh3_raycast`, `edgegrad`, `antialias` |

See the [API documentation](https://docs.rs/del-msh-cpu) for the full list.

## Related projects

- [del-geo-core](https://crates.io/crates/del-geo-core): computations on single geometric primitives, used by this crate
- [del-msh-dlpack](https://github.com/nobuyuki83/del-msh/tree/main/del-msh-dlpack): Python bindings through DLPack

## License

[MIT](https://github.com/nobuyuki83/del-msh/blob/main/LICENSE)
