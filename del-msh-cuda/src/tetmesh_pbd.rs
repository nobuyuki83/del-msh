//! CUDA version of [`del_msh_cpu::tetmesh_pbd`]

use crate::launch::{launch, launch_async, synchronize};
use del_cudarc::{cu, CuVec, CuVecMut};
use del_msh_cpu::tetmesh_pbd as pbd_cpu;

const MODULE: &str = "del_msh::tetmesh_pbd";

/// This needs to be the same as `Params` in `tetmesh_pbd.cu`
#[repr(C)]
struct DeviceParams {
    dt: f32,
    gravity: [f32; 3],
    lambda: f32,
    myu: f32,
    thickness: f32,
    stiff_contact: f32,
    friction: f32,
    eps_velocity: f32,
    container_center: [f32; 3],
    container_rad: f32,
    omega: f32,
}

/// parameters on the device
pub struct Params {
    params: CuVec<DeviceParams>,
    margin: f32,
    num_iter: usize,
    /// transformation from the bounding box of the container to the unit cube
    transform_xyz2unit: CuVec<f32>,
}

impl Params {
    pub fn new(params: &pbd_cpu::Params) -> Result<Self, String> {
        let p = params;
        let (c, r) = (p.container_center.map(|v| v as f32), p.container_rad as f32);
        let aabb = [c[0] - r, c[1] - r, c[2] - r, c[0] + r, c[1] + r, c[2] + r];
        let transform = del_geo_core::mat4_col_major::from_aabb3_fit_into_unit(&aabb);
        let params = DeviceParams {
            dt: p.dt as f32,
            gravity: p.gravity.map(|v| v as f32),
            lambda: p.lambda as f32,
            myu: p.myu as f32,
            thickness: p.thickness as f32,
            stiff_contact: p.stiff_contact as f32,
            friction: p.friction as f32,
            eps_velocity: p.eps_velocity as f32,
            container_center: c,
            container_rad: r,
            omega: p.omega as f32,
        };
        Ok(Self {
            // additional margin because the motion is changed by the constraints
            margin: 2. * params.thickness,
            params: CuVec::from_slice(&[params])?,
            num_iter: p.num_iter,
            transform_xyz2unit: CuVec::from_slice(&transform)?,
        })
    }
}

/// Elastic bodies on the device. The arrays of the connectivity are flat
pub struct Mesh {
    pub vtx2body: CuVec<u32>,
    pub vtx2mass: CuVec<f32>,
    pub vtx2issurf: CuVec<u32>,
    pub tet2vtx: CuVec<u32>,
    /// gradient of the shape functions in the undeformed configuration
    pub tet2dndx: CuVec<[[f32; 3]; 4]>,
    pub tet2volume: CuVec<f32>,
    pub tri2vtx: CuVec<u32>,
    pub edge2vtx: CuVec<u32>,
    pub vtxsurf2vtx: CuVec<u32>,
}

/// contacts between two bodies on the device
pub struct Pairs {
    /// flat array with four vertices for each pair
    pub pair2vtx: CuVec<u32>,
    pub pair2coeff: CuVec<[f32; 4]>,
    pub pair2normal: CuVec<[f32; 3]>,
}

/// values fixed during the iterations of a time step
pub struct Step<'a> {
    pub mesh: &'a Mesh,
    pub params: &'a Params,
    pub vtx2xyz_start: &'a CuVec<[f32; 3]>,
    /// positions after the time step without the constraints
    pub vtx2trg: &'a CuVec<[f32; 3]>,
    pub pairs: &'a Pairs,
    /// Vertices of each color. The offset is on the host to launch the kernels
    pub color2jdx: Vec<u32>,
    pub jdx2vtx: CuVec<u32>,
    /// constraints, i.e., the tetrahedra followed by the pairs
    elem2vtx: CuVec<u32>,
    /// constraints around the vertices, which are in the order of the color
    color2kdx: Vec<u32>,
    jdx2kdx: CuVec<u32>,
    /// index of the constraint and the node of the vertex in it
    kdx2elemnode: CuVec<[u32; 2]>,
    // work arrays, which change in each iteration
    tet2rot: CuVecMut<[f32; 9]>,
    pair2stiff: CuVecMut<f32>,
    vtx2stiff: CuVecMut<f32>,
    /// gradient and hessian of the constraints w.r.t. the vertices
    kdx2dwddw: CuVecMut<[f32; 9]>,
}

impl Mesh {
    pub fn new(mesh: &pbd_cpu::Mesh) -> Result<Self, String> {
        fn from_f64(v: &[f64]) -> Result<CuVec<f32>, String> {
            CuVec::from_slice(&v.iter().map(|&v| v as f32).collect::<Vec<_>>())
        }
        fn from_usize(v: &[usize]) -> Result<CuVec<u32>, String> {
            CuVec::from_slice(&v.iter().map(|&v| v as u32).collect::<Vec<_>>())
        }
        let tet2dndx: Vec<_> = mesh
            .tet2dndx
            .iter()
            .map(|dndx| dndx.map(|v| v.map(|v| v as f32)))
            .collect();
        let vtx2issurf: Vec<_> = mesh.vtx2issurf.iter().map(|&v| v as u32).collect();
        Ok(Self {
            vtx2body: from_usize(&mesh.vtx2body)?,
            vtx2mass: from_f64(&mesh.vtx2mass)?,
            vtx2issurf: CuVec::from_slice(&vtx2issurf)?,
            tet2vtx: from_usize(mesh.tet2vtx.as_flattened())?,
            tet2dndx: CuVec::from_slice(&tet2dndx)?,
            tet2volume: from_f64(&mesh.tet2volume)?,
            tri2vtx: from_usize(mesh.tri2vtx.as_flattened())?,
            edge2vtx: from_usize(mesh.edge2vtx.as_flattened())?,
            vtxsurf2vtx: from_usize(mesh.vtxsurf2vtx.as_flattened())?,
        })
    }

    /// CUDA version of `del_msh_cpu::tetmesh_pbd::Mesh::find_pairs`.
    /// The order of the pairs is different from the CPU version, but it is deterministic.
    pub fn find_pairs(
        &self,
        stream: cu::CUstream,
        vtx2xyz0: &CuVec<[f32; 3]>,
        vtx2xyz1: &CuVec<[f32; 3]>,
        margin: f32,
        transform_xyz2unit: &CuVec<f32>,
    ) -> Result<Pairs, String> {
        assert_eq!(vtx2xyz0.n, self.vtx2body.n);
        assert_eq!(vtx2xyz1.n, self.vtx2body.n);
        let bvh = |elem2vtx: &CuVec<u32>, num_node: usize| {
            let elem2center = CuVecMut::<[f32; 3]>::with_capacity(elem2vtx.n / num_node)?;
            crate::elem2center::from_uniform_mesh_as_points(
                stream,
                elem2vtx,
                3,
                &CuVec::from_dptr(vtx2xyz0.dptr, vtx2xyz0.n * 3),
                &CuVecMut::from_dptr(elem2center.dptr, elem2center.n * 3),
            )?;
            let node2elem_btree =
                crate::bvhnodes_morton::from_vtx2xyz(stream, &elem2center, transform_xyz2unit)?;
            let node2aabb = CuVecMut::<[f32; 6]>::with_capacity(node2elem_btree.n)?;
            crate::bvhnode2aabb3::update_for_uniform_mesh_with_bvh(
                stream,
                &node2aabb,
                &node2elem_btree,
                elem2vtx,
                vtx2xyz0,
                Some(vtx2xyz1),
            )?;
            Ok::<_, String>((node2elem_btree, node2aabb))
        };
        let (num_vtxsurf, num_edge) = (self.vtxsurf2vtx.n, self.edge2vtx.n / 2);
        let bvh_tri = bvh(&self.tri2vtx, 3)?;
        let bvh_edge = bvh(&self.edge2vtx, 2)?;
        // Find the pairs for the vertices followed by the edges.
        // Only the number of the pairs is computed if `pairs` is `None`
        let search = |elem2idx: &CuVecMut<u32>, pairs: Option<&Pairs>| {
            let launch = |kernel,
                          num_elem,
                          i_elem: usize,
                          elem2vtx_a: &CuVec<u32>,
                          elem2vtx_b: &CuVec<u32>,
                          bvh: &(CuVecMut<[u32; 3]>, CuVecMut<[f32; 6]>)| {
                launch(stream, MODULE, kernel, num_elem, |b| {
                    b.arg_u32(num_elem as u32);
                    b.arg_dptr(elem2vtx_a.dptr);
                    b.arg_dptr(elem2vtx_b.dptr);
                    b.arg_dptr(bvh.0.dptr);
                    b.arg_dptr(bvh.1.dptr);
                    b.arg_dptr(self.vtx2body.dptr);
                    b.arg_dptr(vtx2xyz0.dptr);
                    b.arg_dptr(vtx2xyz1.dptr);
                    b.arg_f32(margin);
                    b.arg_dptr(elem2idx.dptr + (i_elem * size_of::<u32>()) as u64);
                    b.arg_dptr(pairs.map_or(0, |p| p.pair2vtx.dptr));
                    b.arg_dptr(pairs.map_or(0, |p| p.pair2coeff.dptr));
                    b.arg_dptr(pairs.map_or(0, |p| p.pair2normal.dptr));
                })
            };
            launch(
                "tetmesh_pbd_find_pairs_vtx_tri",
                num_vtxsurf,
                0,
                &self.vtxsurf2vtx,
                &self.tri2vtx,
                &bvh_tri,
            )?;
            launch(
                "tetmesh_pbd_find_pairs_edge_edge",
                num_edge,
                num_vtxsurf,
                &self.edge2vtx,
                &self.edge2vtx,
                &bvh_edge,
            )
        };
        let elem2npair = CuVecMut::<u32>::alloc_zeros(num_vtxsurf + num_edge + 1, stream)?;
        search(&elem2npair, None)?;
        let elem2idx = CuVecMut::<u32>::with_capacity(elem2npair.n)?;
        del_cudarc::cumsum::exclusive_scan(stream, &elem2npair, &elem2idx);
        let num_pair = elem2idx.last()? as usize;
        let pairs = Pairs {
            pair2vtx: CuVecMut::with_capacity(num_pair * 4)?.into(),
            pair2coeff: CuVecMut::with_capacity(num_pair)?.into(),
            pair2normal: CuVecMut::with_capacity(num_pair)?.into(),
        };
        if num_pair > 0 {
            search(&elem2idx, Some(&pairs))?;
        }
        Ok(pairs)
    }

    /// CUDA version of `del_msh_cpu::tetmesh_pbd::Mesh::step`
    ///
    /// # Return
    /// the number of the contact pairs and the number of the colors
    pub fn step(
        &self,
        stream: cu::CUstream,
        params: &Params,
        vtx2xyz: &CuVecMut<[f32; 3]>,
        vtx2velo: &CuVecMut<[f32; 3]>,
    ) -> Result<(usize, usize), String> {
        let num_vtx = self.vtx2body.n;
        assert_eq!(vtx2xyz.n, num_vtx);
        assert_eq!(vtx2velo.n, num_vtx);
        let vtx2xyz_start = CuVecMut::<[f32; 3]>::with_capacity(num_vtx)?;
        del_cudarc::memcpy_d2d_32(vtx2xyz_start.dptr, vtx2xyz.dptr, num_vtx * 3, stream)?;
        let vtx2trg = CuVecMut::<[f32; 3]>::with_capacity(num_vtx)?;
        launch(stream, MODULE, "tetmesh_pbd_predict", num_vtx, |b| {
            b.arg_u32(num_vtx as u32);
            b.arg_dptr(params.params.dptr);
            b.arg_dptr(vtx2xyz_start.dptr);
            b.arg_dptr(vtx2velo.dptr);
            b.arg_dptr(vtx2trg.dptr);
        })?;
        let pairs = self.find_pairs(
            stream,
            &vtx2xyz_start,
            &vtx2trg,
            params.margin,
            &params.transform_xyz2unit,
        )?;
        let step = Step::new(stream, self, params, &vtx2xyz_start, &vtx2trg, &pairs)?;
        del_cudarc::memcpy_d2d_32(vtx2xyz.dptr, vtx2trg.dptr, num_vtx * 3, stream)?;
        step.iterate(stream, vtx2xyz, params.num_iter)?;
        launch(stream, MODULE, "tetmesh_pbd_velocity", num_vtx, |b| {
            b.arg_u32(num_vtx as u32);
            b.arg_dptr(params.params.dptr);
            b.arg_dptr(vtx2xyz_start.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(vtx2velo.dptr);
        })?;
        Ok((pairs.pair2coeff.n, step.color2jdx.len() - 1))
    }
}

impl<'a> Step<'a> {
    /// CUDA version of `del_msh_cpu::tetmesh_pbd::Step::new`.
    /// The coloring is the same as the CPU version if the pairs are the same.
    pub fn new(
        stream: cu::CUstream,
        mesh: &'a Mesh,
        params: &'a Params,
        vtx2xyz_start: &'a CuVec<[f32; 3]>,
        vtx2trg: &'a CuVec<[f32; 3]>,
        pairs: &'a Pairs,
    ) -> Result<Self, String> {
        let num_vtx = mesh.vtx2body.n;
        assert_eq!(vtx2xyz_start.n, num_vtx);
        assert_eq!(vtx2trg.n, num_vtx);
        let (num_tet, num_pair) = (mesh.tet2volume.n, pairs.pair2coeff.n);
        let num_elem = num_tet + num_pair;
        let elem2vtx = CuVecMut::<u32>::with_capacity(num_elem * 4)?;
        del_cudarc::memcpy_d2d_32(elem2vtx.dptr, mesh.tet2vtx.dptr, num_tet * 4, stream)?;
        let dptr = elem2vtx.dptr + (num_tet * size_of::<[u32; 4]>()) as u64;
        del_cudarc::memcpy_d2d_32(dptr, pairs.pair2vtx.dptr, num_pair * 4, stream)?;
        let (vtx2idx, idx2elem) =
            crate::vtx2elem::from_uniform_mesh(stream, &elem2vtx, num_elem, num_vtx)?;
        let (num_color, vtx2color) = crate::vtx2color_pbd::from_uniform_mesh_with_vtx2elem(
            stream, &elem2vtx, num_elem, &vtx2idx, &idx2elem, 0,
        )?;
        let (color2jdx, jdx2vtx) = crate::vtx2color_pbd::color2vtx(stream, &vtx2color, num_color)?;
        let color2jdx = color2jdx.copy_to_host()?;
        let jdx2nkdx = CuVecMut::<u32>::alloc_zeros(num_vtx + 1, stream)?;
        launch(stream, MODULE, "tetmesh_pbd_jdx2nkdx", num_vtx, |b| {
            b.arg_u32(num_vtx as u32);
            b.arg_dptr(jdx2vtx.dptr);
            b.arg_dptr(vtx2idx.dptr);
            b.arg_dptr(jdx2nkdx.dptr);
        })?;
        let jdx2kdx = CuVecMut::<u32>::with_capacity(num_vtx + 1)?;
        del_cudarc::cumsum::exclusive_scan(stream, &jdx2nkdx, &jdx2kdx);
        let kdx2elemnode = CuVecMut::<[u32; 2]>::with_capacity(idx2elem.n)?;
        launch(stream, MODULE, "tetmesh_pbd_kdx2elem", num_vtx, |b| {
            b.arg_u32(num_vtx as u32);
            b.arg_dptr(jdx2vtx.dptr);
            b.arg_dptr(vtx2idx.dptr);
            b.arg_dptr(idx2elem.dptr);
            b.arg_dptr(elem2vtx.dptr);
            b.arg_dptr(jdx2kdx.dptr);
            b.arg_dptr(kdx2elemnode.dptr);
        })?;
        let color2kdx = {
            let jdx2kdx = jdx2kdx.copy_to_host()?;
            color2jdx.iter().map(|&jdx| jdx2kdx[jdx as usize]).collect()
        };
        Ok(Self {
            mesh,
            params,
            vtx2xyz_start,
            vtx2trg,
            pairs,
            color2jdx,
            jdx2vtx: jdx2vtx.into(),
            elem2vtx: elem2vtx.into(),
            color2kdx,
            jdx2kdx: jdx2kdx.into(),
            kdx2dwddw: CuVecMut::with_capacity(kdx2elemnode.n)?,
            kdx2elemnode: kdx2elemnode.into(),
            tet2rot: CuVecMut::with_capacity(num_tet)?,
            pair2stiff: CuVecMut::with_capacity(num_pair)?,
            vtx2stiff: CuVecMut::with_capacity(num_vtx)?,
        })
    }

    /// CUDA version of `del_msh_cpu::tetmesh_pbd::Step::iterate` repeated `num_iter` times
    pub fn iterate(
        &self,
        stream: cu::CUstream,
        vtx2xyz: &CuVecMut<[f32; 3]>,
        num_iter: usize,
    ) -> Result<(), String> {
        assert_eq!(vtx2xyz.n, self.mesh.vtx2body.n);
        // All the arrays are alive until the synchronization, which is done also for an error
        let result = (0..num_iter).try_for_each(|_iter| self.iterate_async(stream, vtx2xyz));
        synchronize(stream)?;
        result
    }

    fn iterate_async(
        &self,
        stream: cu::CUstream,
        vtx2xyz: &CuVecMut<[f32; 3]>,
    ) -> Result<(), String> {
        let (mesh, pairs) = (self.mesh, self.pairs);
        let params = &self.params.params;
        let (num_vtx, num_tet, num_pair) = (vtx2xyz.n, mesh.tet2volume.n, pairs.pair2coeff.n);
        launch_async(stream, MODULE, "tetmesh_pbd_tet2rot", num_tet, |b| {
            b.arg_u32(num_tet as u32);
            b.arg_dptr(mesh.tet2vtx.dptr);
            b.arg_dptr(mesh.tet2dndx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(self.tet2rot.dptr);
        })?;
        if num_pair > 0 {
            launch_async(stream, MODULE, "tetmesh_pbd_pair2stiff", num_pair, |b| {
                b.arg_u32(num_pair as u32);
                b.arg_dptr(params.dptr);
                b.arg_dptr(pairs.pair2vtx.dptr);
                b.arg_dptr(pairs.pair2coeff.dptr);
                b.arg_dptr(pairs.pair2normal.dptr);
                b.arg_dptr(self.vtx2xyz_start.dptr);
                b.arg_dptr(vtx2xyz.dptr);
                b.arg_dptr(self.pair2stiff.dptr);
            })?;
        }
        launch_async(stream, MODULE, "tetmesh_pbd_vtx2stiff", num_vtx, |b| {
            b.arg_u32(num_vtx as u32);
            b.arg_dptr(params.dptr);
            b.arg_dptr(mesh.vtx2issurf.dptr);
            b.arg_dptr(self.vtx2xyz_start.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(self.vtx2stiff.dptr);
        })?;
        // The positions of the vertices of the other colors are read, but they are not written because the
        // vertices sharing a constraint have different colors
        for (jdxs, kdxs) in std::iter::zip(self.color2jdx.windows(2), self.color2kdx.windows(2)) {
            let (num_jdx, num_kdx) = (jdxs[1] - jdxs[0], kdxs[1] - kdxs[0]);
            launch_async(
                stream,
                MODULE,
                "tetmesh_pbd_kdx2dwddw",
                num_kdx as usize,
                |b| {
                    b.arg_u32(kdxs[0]);
                    b.arg_u32(num_kdx);
                    b.arg_dptr(self.kdx2elemnode.dptr);
                    b.arg_dptr(params.dptr);
                    b.arg_u32(num_tet as u32);
                    b.arg_dptr(self.elem2vtx.dptr);
                    b.arg_dptr(mesh.tet2dndx.dptr);
                    b.arg_dptr(mesh.tet2volume.dptr);
                    b.arg_dptr(pairs.pair2coeff.dptr);
                    b.arg_dptr(pairs.pair2normal.dptr);
                    b.arg_dptr(self.tet2rot.dptr);
                    b.arg_dptr(self.pair2stiff.dptr);
                    b.arg_dptr(self.vtx2xyz_start.dptr);
                    b.arg_dptr(vtx2xyz.dptr);
                    b.arg_dptr(self.kdx2dwddw.dptr);
                },
            )?;
            launch_async(
                stream,
                MODULE,
                "tetmesh_pbd_update_vertices",
                num_jdx as usize,
                |b| {
                    b.arg_u32(jdxs[0]);
                    b.arg_u32(num_jdx);
                    b.arg_dptr(self.jdx2vtx.dptr);
                    b.arg_dptr(self.jdx2kdx.dptr);
                    b.arg_dptr(self.kdx2elemnode.dptr);
                    b.arg_dptr(self.kdx2dwddw.dptr);
                    b.arg_dptr(params.dptr);
                    b.arg_u32(num_tet as u32);
                    b.arg_dptr(mesh.vtx2mass.dptr);
                    b.arg_dptr(mesh.vtx2issurf.dptr);
                    b.arg_dptr(self.vtx2stiff.dptr);
                    b.arg_dptr(self.vtx2xyz_start.dptr);
                    b.arg_dptr(self.vtx2trg.dptr);
                    b.arg_dptr(vtx2xyz.dptr);
                },
            )?;
        }
        Ok(())
    }
}
