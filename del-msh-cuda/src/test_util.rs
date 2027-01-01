use del_cudarc::{cu, cuda_check, CuVec, CuVecMut};
use del_geo_core::{mat3_col_major, mat4_col_major};

/// Call `f` with a new stream.
/// The primary context is not released because the cached kernels are shared by the tests running in parallel.
pub fn with_stream(f: impl FnOnce(cu::CUstream)) {
    del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    f(stream);
    cuda_check!(cu::cuStreamDestroy_v2(stream)).unwrap();
}

pub fn gpu<T>(v: &[T]) -> CuVecMut<T> {
    CuVecMut::from_slice(v).unwrap()
}

pub fn cpu<T: Copy>(v: &CuVec<T>) -> Vec<T> {
    v.copy_to_host().unwrap()
}

/// check that the maximum difference is less than `tol` times the maximum magnitude of `expected`
pub fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(scale > 0. && scale.is_finite(), "scale: {scale}");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol * scale,
            "{i}: {a} {b} (scale: {scale})"
        );
    }
}

pub fn random(num: usize, seed: u64) -> Vec<f32> {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(seed);
    (0..num).map(|_| rng.random_range(-1f32..1f32)).collect()
}

pub fn random3(num: usize, seed: u64) -> Vec<[f32; 3]> {
    random(num * 3, seed).as_chunks::<3>().0.to_vec()
}

/// A sphere seen from a perspective camera
pub struct Scene {
    pub tri2vtx: Vec<[u32; 3]>,
    pub vtx2xyz: Vec<[f32; 3]>,
    pub node2tri_btree: Vec<[u32; 3]>,
    pub node2aabb: Vec<[f32; 6]>,
    /// (width, height)
    pub img_shape: (usize, usize),
    pub world2ndc: [f32; 16],
    pub ndc2world: [f32; 16],
    pub world2pix: [f32; 16],
    pub pix2tri: Vec<u32>,
}

impl Scene {
    pub fn new() -> Self {
        let mesh = del_msh_cpu::trimesh3_primitive::sphere_yup::<u32, f32>(0.8, 32, 32);
        let (tri2vtx, vtx2xyz) = (mesh.tri2vtx, mesh.vtx2xyz);
        let node2tri_btree = del_msh_cpu::bvhnodes_morton::from_triangle_mesh(&tri2vtx, &vtx2xyz);
        let node2aabb = del_msh_cpu::bvhnode2aabb3::from_uniform_mesh_with_bvh(
            0,
            &node2tri_btree,
            &tri2vtx,
            &vtx2xyz,
            None,
        );
        let img_shape = (120, 90);
        let aspect = img_shape.0 as f32 / img_shape.1 as f32;
        let projection = mat4_col_major::camera_perspective_blender(aspect, 24., 0.3, 10., true);
        let modelview = mat4_col_major::camera_external_blender(&[0.1, 0.05, 2.5], 0., 0., 0.);
        let world2ndc = mat4_col_major::mult_mat_col_major(&projection, &modelview);
        let ndc2world = mat4_col_major::try_inverse_with_pivot(&world2ndc).unwrap();
        let ndc2pix = mat3_col_major::from_transform_ndc2pix(img_shape);
        let ndc2pix = mat4_col_major::from_mat3_col_major_adding_z(&ndc2pix);
        let world2pix = mat4_col_major::mult_mat_col_major(&ndc2pix, &world2ndc);
        let mut pix2tri = vec![u32::MAX; img_shape.0 * img_shape.1];
        del_msh_cpu::pix2tri::pix2tri_by_raycast(
            &mut pix2tri,
            &tri2vtx,
            &vtx2xyz,
            &node2tri_btree,
            &node2aabb,
            img_shape,
            &ndc2world,
        );
        assert!(pix2tri.contains(&u32::MAX));
        assert!(pix2tri.iter().any(|&i| i != u32::MAX));
        Self {
            tri2vtx,
            vtx2xyz,
            node2tri_btree,
            node2aabb,
            img_shape,
            world2ndc,
            ndc2world,
            world2pix,
            pix2tri,
        }
    }

    pub fn num_pix(&self) -> usize {
        self.pix2tri.len()
    }

    /// vertices and triangles of the edges
    pub fn edges(&self) -> (Vec<[u32; 2]>, Vec<[u32; 2]>) {
        let num_vtx = self.vtx2xyz.len();
        let edge2vtx = del_msh_cpu::edge2vtx::from_triangle_mesh(&self.tri2vtx, num_vtx);
        let edge2tri =
            del_msh_cpu::edge2elem::from_edge2vtx_of_tri2vtx(&edge2vtx, &self.tri2vtx, num_vtx);
        (edge2vtx, edge2tri)
    }

    pub fn contour(&self) -> Vec<[u32; 2]> {
        let (edge2vtx, edge2tri) = self.edges();
        del_msh_cpu::edge2vtx::contour_for_triangle_mesh(
            &self.tri2vtx,
            &self.vtx2xyz,
            &self.world2ndc,
            &edge2vtx,
            &edge2tri,
        )
    }

    /// 1 inside the silhouette, 0 outside
    pub fn occupancy(&self) -> Vec<f32> {
        let occ = |&i: &u32| if i == u32::MAX { 0. } else { 1. };
        self.pix2tri.iter().map(occ).collect()
    }
}

/// `(elem2idx_offset, idx2vtx, vtx2xyz)` of a mesh with tetrahedra, pyramids, prisms and hexahedra
pub fn polyhedron_mesh() -> (Vec<u32>, Vec<u32>, Vec<[f32; 3]>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../asset/cfd_mesh.txt");
    let mesh = del_msh_cpu::io::cfd_mesh_txt::read::<_, u32>(path).unwrap();
    let num_elem =
        mesh.tet2vtx.len() + mesh.pyrmd2vtx.len() + mesh.prism2vtx.len() + mesh.hex2vtx.len();
    let num_idx = mesh.tet2vtx.len() * 4
        + mesh.pyrmd2vtx.len() * 5
        + mesh.prism2vtx.len() * 6
        + mesh.hex2vtx.len() * 8;
    let mut elem2idx_offset = vec![0u32; num_elem + 1];
    let mut idx2vtx = vec![0u32; num_idx];
    del_msh_cpu::mixed_mesh::to_polyhedron_mesh(
        &mesh.tet2vtx,
        &mesh.pyrmd2vtx,
        &mesh.prism2vtx,
        &mesh.hex2vtx,
        &mut elem2idx_offset,
        &mut idx2vtx,
    );
    let (elem2idx_offset, idx2vtx, vtx2xyz) =
        del_msh_cpu::polyhedron_mesh::subdivide(&elem2idx_offset, &idx2vtx, &mesh.vtx2xyz);
    (
        elem2idx_offset,
        idx2vtx,
        vtx2xyz.as_chunks::<3>().0.to_vec(),
    )
}

/// BVH topology and AABBs of a polygon or polyhedron mesh
pub fn bvh(
    elem2idx_offset: &[u32],
    idx2vtx: &[u32],
    vtx2xyz: &[[f32; 3]],
) -> (Vec<[u32; 3]>, Vec<[f32; 6]>) {
    let elem2center =
        del_msh_cpu::elem2center::from_polygon_mesh_as_points(elem2idx_offset, idx2vtx, vtx2xyz);
    let node2elem_btree = del_msh_cpu::bvhnodes_morton::from_vtx2xyz(&elem2center);
    let node2aabb = del_msh_cpu::bvhnode2aabb3::from_polygon_polyhedron_mesh_with_bvh(
        0,
        &node2elem_btree,
        elem2idx_offset,
        idx2vtx,
        vtx2xyz,
    );
    (node2elem_btree, node2aabb)
}
