// topology
pub mod edge2elem;
pub mod edge2vtx;
pub mod elem2elem;
pub mod tri2vtx;
pub mod unify_index;
pub mod vtx2cluster;
pub mod vtx2color_pbd;
pub mod vtx2elem;
pub mod vtx2vtx;

// functions specific to type of mesh
pub mod hexmesh3_solidhyper;
pub mod isosurface_stuffing;
pub mod map_idx;
pub mod mixed_mesh;
pub mod polygon_mesh;
pub mod polygon_mesh2;
pub mod polygon_mesh3;
pub mod polyhedron_mesh;
pub mod polyline;
pub mod polyline2;
pub mod polyline3;
pub mod polyline3s;
pub mod polyloop;
pub mod polyloop2;
pub mod polyloop3;
pub mod polyloop3s;
pub mod quadmesh;
pub mod quadmesh2;
pub mod quadmesh3;
pub mod tetmesh;
pub mod tetmesh_from_surface;
pub mod tetmesh_meshing;
pub mod tetmesh_pbd;
pub mod trimesh2;
pub mod trimesh2_plate_bending;
pub mod trimesh2_solid;
pub mod trimesh3;
pub mod trimesh3_4rotsym;
pub mod trimesh3_approx_distance;
pub mod trimesh3_arap;
pub mod trimesh3_cagedef;
pub mod trimesh3_clustering_binary;
pub mod trimesh3_laplacian_deformation;
pub mod trimesh3_primitive;
pub mod trimesh3_sampling;
pub mod trimesh3_shell;
pub mod trimesh3_shell_elastoplastic;
pub mod trimesh3_subdiv_loop;

// regular grid
pub mod grid2;
pub mod grid2_partially_fixed;

// function for points
pub mod vtx2point;
pub mod vtx2xn;
pub mod vtx2xy;
pub mod vtx2xyz;

// misc functions general to mesh type
pub mod dijkstra;
pub mod elem2center;
pub mod elem2group;
pub mod extract;
pub mod unindex;

// io
pub mod io_cfd_mesh_txt;
pub mod io_nastran;
pub mod io_off;
pub mod io_pc2;
pub mod io_ply;
pub mod io_svg;
pub mod io_vtk;
pub mod io_wavefront_obj;

// search
pub mod bvhnode2aabb2;
pub mod bvhnode2aabb3;
pub mod bvhnodes;
pub mod bvhnodes_morton;
pub mod bvhnodes_topdown_trimesh3;
pub mod kdtree2;
pub mod search_bvh2;

// self intersection
pub mod trimesh3_intersection;
pub mod trimesh3_intersection_ray;
pub mod trimesh3_intersection_time;
pub mod trimesh3_move_avoid_intersection;
pub mod trimesh3_proximity;

// misc
pub mod convexhull2;
pub mod convexhull2_intersection;
pub mod convexhull3;
pub mod cumsum;
pub mod polygon_polyhedron_mesh;
pub mod rigid3;
pub mod trimesh;
pub mod trimesh2_fem_solid_linear;
pub mod trimesh2_meshing;
pub mod trimesh3_meshing;
pub mod trimesh_topology;

pub mod uniform_mesh;
pub mod voronoi2;

// image related functions
pub mod edgegrad;
pub mod pix2depth;
pub mod pix2nrm;
pub mod pix2occlusion;
pub mod pix2tex;
pub mod pix2tri;
pub mod trimesh3_raycast;

pub mod alias_table;
pub mod antialias;
pub mod array1d;
pub mod mortons;

// spatial volumetric
pub mod adaptive_distance_field3;
pub mod linear_solver;
pub mod nbody;
pub mod quad_oct_tree;
pub mod trimesh3_bem;
