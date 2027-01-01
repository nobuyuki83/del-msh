//! Implementation shared by the tests `bunnystack3_*.rs`, where Stanford bunnies are dropped in a
//! spherical container and stack with friction: the scene, the output files and the checks.
//! This is also used by the tests in `del-msh-cuda`.

// each test uses only a part of this module
#![allow(dead_code)]

use del_geo_core::mat3_col_major;
use del_geo_core::vec3::Vec3;

pub const GRAVITY: f64 = 9.8;
pub const DENSITY: f64 = 1000.;
/// Coulomb friction coefficient
pub const FRICTION: f64 = 0.3;
/// longest side of a bunny
pub const SIZE: f64 = 0.48;

/// fixed rigid sphere. The bunnies are inside
#[derive(Clone)]
pub struct Container {
    pub center: [f64; 3],
    pub rad: f64,
}

pub const CONTAINER: Container = Container {
    center: [0.; 3],
    rad: 1.,
};

/// parameters of the contact in Incremental Potential Contact
pub struct Contact {
    /// distance where the contact force starts
    pub dhat: f64,
    /// stiffness of the barrier
    pub stiff: f64,
    /// Coulomb friction coefficient
    pub friction: f64,
    /// sliding speed where the friction reaches the Coulomb limit
    pub eps_velocity: f64,
}

pub const CONTACT: Contact = Contact {
    dhat: 0.01,
    stiff: 1.0e6,
    friction: FRICTION,
    eps_velocity: 1.0e-2,
};

impl Container {
    pub fn wdwddw_barrier(
        &self,
        contact: &Contact,
        p: &[f64; 3],
    ) -> Option<(f64, [f64; 3], [f64; 9])> {
        del_geo_core::sphere::wdwddw_barrier_inside(
            self.rad,
            &self.center,
            p,
            contact.dhat,
            contact.stiff,
        )
    }

    /// contact force acting on a vertex
    pub fn force(&self, contact: &Contact, p: &[f64; 3]) -> [f64; 3] {
        let (_, dw, _) = self.wdwddw_barrier(contact, p).unwrap();
        dw.scale(-1.)
    }
}

/// Initial rotation matrix (column-major) and translation of each bunny.
/// The bunnies are at the center and the vertices of a regular icosahedron.
pub fn transforms() -> Vec<([f64; 9], [f64; 3])> {
    let rad = 0.64;
    let mut centers = vec![[0.; 3], [0., 0., -rad], [0., 0., rad]];
    for i in 0..10 {
        let t = std::f64::consts::PI * i as f64 / 5.;
        let sign = if i % 2 == 0 { -1. } else { 1. };
        centers.push([2. * t.cos(), 2. * t.sin(), sign].scale(rad / 5f64.sqrt()));
    }
    centers
        .into_iter()
        .enumerate()
        .map(|(i, center)| {
            let [rx, ry, rz] = [0.9, 1.7, 2.3].map(|v| v * i as f64);
            (mat3_col_major::from_bryant_angles(rx, ry, rz), center)
        })
        .collect()
}

/// Tetrahedral mesh of the Stanford bunny whose longest side is [`SIZE`]
/// * `ndiv` - resolution of the background lattice
#[allow(clippy::type_complexity)]
pub fn bunny_tet_mesh(ndiv: usize) -> anyhow::Result<(Vec<[usize; 4]>, Vec<[f64; 3]>)> {
    use del_msh_cpu::{isosurface_stuffing, trimesh3_proximity};
    // leave a margin around the bunny in the unit cube
    let size = 0.9;
    let (tri2vtx, vtx2xyz) = del_msh_cpu::io::wavefront_obj::load_tri_mesh::<_, usize, f64>(
        "../asset/bunny_1k.obj",
        Some(size),
    )?;
    let pseudo_normals = trimesh3_proximity::PseudoNormals::new(&tri2vtx, &vtx2xyz);
    let node2tri_btree =
        del_msh_cpu::bvhnodes_topdown_trimesh3::from_triangle_mesh(&tri2vtx, &vtx2xyz);
    let node2aabb = del_msh_cpu::bvhnode2aabb3::from_uniform_mesh_with_bvh(
        0,
        &node2tri_btree,
        &tri2vtx,
        &vtx2xyz,
        None,
    );
    let (lattice_tet2vtx, lattice_vtx2xyz) =
        isosurface_stuffing::bcc_lattice(ndiv, 1. / ndiv as f64, &[-0.5; 3]);
    let lattice_vtx2sdf = trimesh3_proximity::signed_distance_with_bvh(
        &tri2vtx,
        &vtx2xyz,
        &pseudo_normals,
        &node2tri_btree,
        &node2aabb,
        &lattice_vtx2xyz,
    );
    let (tet2vtx, vtx2xyz, _) =
        isosurface_stuffing::from_lattice(&lattice_tet2vtx, &lattice_vtx2xyz, &lattice_vtx2sdf);
    let vtx2xyz: Vec<_> = vtx2xyz
        .iter()
        .map(|p| p.scale(1. / size).scale(SIZE))
        .collect();
    println!("a bunny: {} vtx, {} tet", vtx2xyz.len(), tet2vtx.len());
    Ok((tet2vtx, vtx2xyz))
}

/// Save the motion of the bunnies, checking that they neither intersect nor leave the container.
///
/// The initial surface is saved as an OBJ file, its motion as a PC2 file, and the container as an
/// OBJ file.
pub struct Recorder {
    container: Container,
    /// triangles on the surface
    tri2vtx: Vec<[usize; 3]>,
    vtx2body: Vec<usize>,
    /// vertices on the surface in the ascending order
    vtxsurf2vtx: Vec<usize>,
    cache: del_msh_cpu::io::pc2::Writer,
}

impl Recorder {
    /// * `path_stem` - path of the output files without the extension
    /// * `tri2vtx` - triangles on the surfaces of all the bunnies
    /// * `vtx2body` - index of the bunny
    /// * `vtx2xyz_ini` - initial positions, which are recorded as the first frame
    pub fn new(
        path_stem: &str,
        container: &Container,
        tri2vtx: Vec<[usize; 3]>,
        vtx2body: Vec<usize>,
        vtx2xyz_ini: &[[f64; 3]],
    ) -> anyhow::Result<Self> {
        use del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz;
        if let Some(dir) = std::path::Path::new(path_stem).parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut vtxsurf2vtx = tri2vtx.as_flattened().to_vec();
        vtxsurf2vtx.sort_unstable();
        vtxsurf2vtx.dedup();
        let cache = del_msh_cpu::io::pc2::Writer::new(
            format!("{path_stem}.pc2"),
            vtxsurf2vtx.len(),
            1.0,
            1.0,
        )?;
        let mut res = Self {
            container: container.clone(),
            tri2vtx,
            vtx2body,
            vtxsurf2vtx,
            cache,
        };
        let vtx2vtxsurf = |i_vtx| res.vtxsurf2vtx.binary_search(&i_vtx).unwrap();
        let tri2vtxsurf: Vec<_> = res.tri2vtx.iter().map(|t| t.map(vtx2vtxsurf)).collect();
        save_tri2vtx_vtx2xyz(
            format!("{path_stem}.obj"),
            &tri2vtxsurf,
            &res.surface_vtx2xyz(vtx2xyz_ini),
        )?;
        let sphere_mesh =
            del_msh_cpu::trimesh3_primitive::sphere_yup::<usize, f64>(container.rad, 32, 32);
        save_tri2vtx_vtx2xyz(
            format!("{path_stem}__container.obj"),
            &sphere_mesh.tri2vtx,
            &sphere_mesh.vtx2xyz,
        )?;
        res.write_frame(vtx2xyz_ini)?;
        Ok(res)
    }

    /// positions without the internal vertices
    fn surface_vtx2xyz(&self, vtx2xyz: &[[f64; 3]]) -> Vec<[f64; 3]> {
        self.vtxsurf2vtx.iter().map(|&i| vtx2xyz[i]).collect()
    }

    pub fn write_frame(&mut self, vtx2xyz: &[[f64; 3]]) -> anyhow::Result<()> {
        self.assert_valid(vtx2xyz);
        let vtxsurf2xyz = self.surface_vtx2xyz(vtx2xyz);
        self.cache.write_frame(vtxsurf2xyz.as_flattened())?;
        Ok(())
    }

    pub fn finish(self) -> anyhow::Result<()> {
        self.cache.finish()?;
        Ok(())
    }

    /// check that the bunnies neither intersect nor leave the container
    fn assert_valid(&self, vtx2xyz: &[[f64; 3]]) {
        use del_msh_cpu::bvhnode2aabb3::{from_uniform_mesh_with_bvh, search_pairs};
        for p in vtx2xyz {
            assert!(p.sub(&self.container.center).norm() < self.container.rad);
        }
        let vtx2xyz_f32: Vec<_> = vtx2xyz.iter().map(|p| p.map(|v| v as f32)).collect();
        let btree = del_msh_cpu::bvhnodes_morton::from_triangle_mesh(&self.tri2vtx, &vtx2xyz_f32);
        let aabb = from_uniform_mesh_with_bvh(0, &btree, &self.tri2vtx, vtx2xyz, None);
        for (i_tri, j_tri) in search_pairs(&btree, &aabb, &btree, &aabb, 1.0e-10) {
            let (i, j) = (self.tri2vtx[i_tri], self.tri2vtx[j_tri]);
            let (i_body, j_body) = (self.vtx2body[i[0]], self.vtx2body[j[0]]);
            if i_body >= j_body {
                continue;
            }
            let ([p0, p1, p2], [q0, q1, q2]) = (i.map(|i| &vtx2xyz[i]), j.map(|j| &vtx2xyz[j]));
            assert!(
                del_geo_core::tri3::intersection_against_tri3(p0, p1, p2, q0, q1, q2).is_none(),
                "the bunnies {i_body} and {j_body} intersect"
            );
        }
    }
}

/// Check that the bunnies almost come to rest.
/// One of them can keep rocking slowly on its round back.
///
/// * `speed_rms` - root mean square of the speed weighted by the mass
pub fn assert_at_rest(speed_rms: f64) {
    println!("root mean square of the speed: {speed_rms}");
    assert!(speed_rms < 0.05);
}

/// Check that the bunnies are stacked, i.e., some of them are lifted by the others
///
/// * `body2support` - vertical force from the container divided by the weight of a bunny
pub fn assert_stacked(body2support: &[f64]) {
    println!("ratio of the weight directly supported by the container: {body2support:.2?}");
    assert!(body2support.iter().filter(|&&ratio| ratio < 0.5).count() >= 2);
}

/// Total force and torque from the container
#[derive(Default)]
pub struct Support {
    pub force: [f64; 3],
    /// sum of the magnitude of the friction
    pub force_friction: f64,
    /// around the center of the container
    pub torque: [f64; 3],
}

impl Support {
    /// * `p` - position of the vertex
    /// * `force_normal` - normal force acting on the vertex
    /// * `friction` - friction acting on the vertex
    pub fn add(
        &mut self,
        container: &Container,
        p: &[f64; 3],
        force_normal: &[f64; 3],
        friction: &[f64; 3],
    ) {
        let force = force_normal.add(friction);
        self.force.add_in_place(&force);
        self.force_friction += friction.norm();
        self.torque
            .add_in_place(&p.sub(&container.center).cross(&force));
    }

    /// check that the force and the torque balance with the gravity
    pub fn assert_balanced(&self, container: &Container, weight: f64, center_of_mass: &[f64; 3]) {
        let com = center_of_mass.sub(&container.center);
        let (force, force_friction, torque) = (&self.force, self.force_friction, &self.torque);
        println!("weight: {weight}, force: {force:?}, friction: {force_friction}");
        println!("center of mass: {com:?}, torque: {torque:?}");
        // the container supports the weight, and a part of the support is the friction
        let force_gravity = [0., 0., -weight];
        assert!(force.add(&force_gravity).norm() < 1.0e-2 * weight);
        assert!(force_friction > 1.0e-2 * weight);
        // the torque of the friction balances with that of the gravity
        let torque_gravity = com.cross(&force_gravity);
        assert!(torque.add(&torque_gravity).norm() < 1.0e-2 * weight * container.rad);
    }
}
