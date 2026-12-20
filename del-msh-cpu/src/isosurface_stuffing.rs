//! Tetrahedral mesh generation from a signed distance field by isosurface stuffing
//! (Labelle & Shewchuk, "Isosurface Stuffing: Fast Tetrahedral Meshes with Good Dihedral Angles", 2007).
//!
//! The mesh is generated in three steps so that the signed distance can be evaluated in a batch
//! (e.g., [`crate::trimesh3_proximity::signed_distance_with_bvh`]):
//! 1. [`bcc_lattice`]: make a background lattice of tetrahedra,
//! 2. evaluate the signed distance at the lattice points (**positive inside**),
//! 3. [`from_lattice`]: warp the lattice points near the surface onto it and clip the lattice.

/// Body-centered cubic (BCC) lattice of tetrahedra over `ndiv^3` cubic cells of `elen` width
/// whose minimum corner is `org`.
///
/// Returns `(tet2vtx, vtx2xyz)`. The cell corners come first (`(ndiv + 1)^3` of them, `x` fastest)
/// followed by the cell centers (`ndiv^3`). Each pair of adjacent cell centers makes 4 tetrahedra
/// with the shared face and each face on the boundary of the lattice makes 2 tetrahedra with the
/// center. All the tetrahedra have positive volume.
pub fn bcc_lattice<Real>(
    ndiv: usize,
    elen: Real,
    org: &[Real; 3],
) -> (Vec<[usize; 4]>, Vec<[Real; 3]>)
where
    Real: num_traits::Float + 'static,
    usize: num_traits::AsPrimitive<Real>,
{
    use num_traits::AsPrimitive;
    let half = Real::one() / (Real::one() + Real::one());
    let nc = ndiv + 1;
    let num_corner = nc * nc * nc;
    let mut vtx2xyz = Vec::with_capacity(num_corner + ndiv * ndiv * ndiv);
    for iz in 0..nc {
        for iy in 0..nc {
            for ix in 0..nc {
                vtx2xyz.push([
                    org[0] + ix.as_() * elen,
                    org[1] + iy.as_() * elen,
                    org[2] + iz.as_() * elen,
                ]);
            }
        }
    }
    for iz in 0..ndiv {
        for iy in 0..ndiv {
            for ix in 0..ndiv {
                vtx2xyz.push([
                    org[0] + (ix.as_() + half) * elen,
                    org[1] + (iy.as_() + half) * elen,
                    org[2] + (iz.as_() + half) * elen,
                ]);
            }
        }
    }
    let corner = |ix: usize, iy: usize, iz: usize| iz * nc * nc + iy * nc + ix;
    let center = |ix: usize, iy: usize, iz: usize| num_corner + iz * ndiv * ndiv + iy * ndiv + ix;
    // corners of a face in a cyclic order: -x, +x, -y, +y, -z, +z (corner `i` is at bit (x,y,z) of `i`)
    const FACE2CORNER: [[usize; 4]; 6] = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ];
    let mut tet2vtx = Vec::with_capacity(ndiv * ndiv * ndiv * 12);
    let mut push = |t: [usize; 4], vtx2xyz: &[[Real; 3]]| {
        let v = del_geo_core::tet::volume(
            &vtx2xyz[t[0]],
            &vtx2xyz[t[1]],
            &vtx2xyz[t[2]],
            &vtx2xyz[t[3]],
        );
        tet2vtx.push(if v > Real::zero() {
            t
        } else {
            [t[1], t[0], t[2], t[3]]
        });
    };
    for iz in 0..ndiv {
        for iy in 0..ndiv {
            for ix in 0..ndiv {
                let ip_c = center(ix, iy, iz);
                let cell2vtx: [usize; 8] = std::array::from_fn(|i| {
                    corner(ix + (i & 1), iy + ((i >> 1) & 1), iz + ((i >> 2) & 1))
                });
                for (iface, face) in FACE2CORNER.iter().enumerate() {
                    let f = face.map(|i| cell2vtx[i]);
                    let (dim, sign) = (iface / 2, iface % 2);
                    let ixyz = [ix, iy, iz];
                    let is_boundary = if sign == 0 {
                        ixyz[dim] == 0
                    } else {
                        ixyz[dim] == ndiv - 1
                    };
                    if is_boundary {
                        // half pyramids
                        push([ip_c, f[0], f[1], f[2]], &vtx2xyz);
                        push([ip_c, f[2], f[3], f[0]], &vtx2xyz);
                        continue;
                    }
                    if sign == 0 {
                        continue; // the face is visited from the other cell
                    }
                    let mut jxyz = ixyz;
                    jxyz[dim] += 1;
                    let ip_ca = center(jxyz[0], jxyz[1], jxyz[2]);
                    for ie in 0..4 {
                        push([ip_c, ip_ca, f[ie], f[(ie + 1) % 4]], &vtx2xyz);
                    }
                }
            }
        }
    }
    (tet2vtx, vtx2xyz)
}

/// Make a tetrahedral mesh of the region where `lattice_vtx2sdf > 0` by clipping a lattice of tetrahedra.
///
/// * `lattice_tet2vtx` - tetrahedra of the lattice with positive volume (e.g., from [`bcc_lattice`])
/// * `lattice_vtx2xyz` - positions of the lattice points
/// * `lattice_vtx2sdf` - signed distance at the lattice points, **positive inside**
///
/// A lattice point is moved onto the surface if the surface crosses one of its edges closer than
/// `0.3` times the length of the shortest crossed edge. The other crossed edges get a new vertex
/// at the crossing.
///
/// Returns `(tet2vtx, vtx2xyz, vtx2is_on_surface)`. The vertices are the lattice points inside or
/// moved onto the surface (in the order of the lattice) followed by the new vertices on the edges.
pub fn from_lattice<Real>(
    lattice_tet2vtx: &[[usize; 4]],
    lattice_vtx2xyz: &[[Real; 3]],
    lattice_vtx2sdf: &[Real],
) -> (Vec<[usize; 4]>, Vec<[Real; 3]>, Vec<bool>)
where
    Real: num_traits::Float + 'static,
{
    use del_geo_core::vec3::Vec3;
    let num_lat = lattice_vtx2xyz.len();
    assert_eq!(lattice_vtx2sdf.len(), num_lat);
    let (vtx2idx, idx2vtx) =
        crate::vtx2vtx::from_uniform_mesh::<usize, 4>(lattice_tet2vtx, num_lat, false);
    // 0: on the surface, 1: outside, 2: inside
    let mut flag: Vec<u8> = lattice_vtx2sdf
        .iter()
        .map(|&s| if s < Real::zero() { 1 } else { 2 })
        .collect();
    let is_cut = |f0: u8, f1: u8| f0 != f1 && f0 != 0 && f1 != 0;
    let cut = |xyz: &[[Real; 3]], i0: usize, i1: usize| {
        let (s0, s1) = (lattice_vtx2sdf[i0], lattice_vtx2sdf[i1]);
        let r0 = s1 / (s1 - s0);
        xyz[i0].scale(r0).add(&xyz[i1].scale(Real::one() - r0))
    };
    // warp the lattice points near the surface onto it (sequentially, as the flags change)
    let mut xyz_lat = lattice_vtx2xyz.to_vec();
    let ratio_warp = Real::from(0.3).unwrap();
    for ip in 0..num_lat {
        let mut min_len: Option<Real> = None;
        let mut min_dist: Option<(Real, [Real; 3])> = None;
        for &jp in &idx2vtx[vtx2idx[ip]..vtx2idx[ip + 1]] {
            if !is_cut(flag[ip], flag[jp]) {
                continue;
            }
            let len = xyz_lat[ip].sub(&xyz_lat[jp]).norm();
            let (si, sj) = (lattice_vtx2sdf[ip], lattice_vtx2sdf[jp]);
            let dist = len * si / (si - sj);
            if min_dist.is_none_or(|(d, _)| dist < d) {
                min_dist = Some((dist, cut(&xyz_lat, ip, jp)));
            }
            if min_len.is_none_or(|l| len < l) {
                min_len = Some(len);
            }
        }
        let (Some((dist, pos)), Some(len)) = (min_dist, min_len) else {
            continue;
        };
        if dist > len * ratio_warp {
            continue;
        }
        xyz_lat[ip] = pos;
        flag[ip] = 0;
    }
    // output vertices: the lattice points not outside, then the points on the crossed edges
    let mut lat2vtx = vec![usize::MAX; num_lat];
    let mut vtx2xyz = Vec::new();
    let mut vtx2is_on_surface = Vec::new();
    for ip in 0..num_lat {
        if flag[ip] == 1 {
            continue;
        }
        lat2vtx[ip] = vtx2xyz.len();
        vtx2xyz.push(xyz_lat[ip]);
        vtx2is_on_surface.push(flag[ip] == 0);
    }
    let mut edge2vtx = std::collections::HashMap::<(usize, usize), usize>::new();
    for ip in 0..num_lat {
        for &jp in &idx2vtx[vtx2idx[ip]..vtx2idx[ip + 1]] {
            if ip > jp || !is_cut(flag[ip], flag[jp]) {
                continue;
            }
            edge2vtx.insert((ip, jp), vtx2xyz.len());
            vtx2xyz.push(cut(&xyz_lat, ip, jp));
            vtx2is_on_surface.push(true);
        }
    }
    // clip the lattice tetrahedra
    let mut tet2vtx = Vec::with_capacity(lattice_tet2vtx.len());
    for lt in lattice_tet2vtx {
        let f = lt.map(|ip| flag[ip]);
        let mut node = [usize::MAX; 10];
        for i in 0..4 {
            node[i] = lat2vtx[lt[i]];
        }
        for (i_edge, &[i0, i1]) in del_geo_core::tet::EDGE2NODE.iter().enumerate() {
            if is_cut(f[i0], f[i1]) {
                let (a, b) = (lt[i0].min(lt[i1]), lt[i0].max(lt[i1]));
                node[4 + i_edge] = edge2vtx[&(a, b)];
            }
        }
        let (tets, ntet) = del_geo_core::tet::isosurface_stuffing_clip(&f, &node);
        tet2vtx.extend_from_slice(&tets[..ntet]);
    }
    (tet2vtx, vtx2xyz, vtx2is_on_surface)
}

#[test]
fn test_sphere() {
    for (ndiv, center) in [
        (20, [0., 0., 0.]),
        (13, [0.031, -0.017, 0.007]),
        (31, [-0.011, 0.023, 0.041]),
    ] {
        sphere(ndiv, center, 0.33);
    }
}

#[cfg(test)]
fn sphere(ndiv: usize, center: [f64; 3], rad: f64) {
    let elen = 1.0 / ndiv as f64;
    let (lat_tet2vtx, lat_vtx2xyz) = bcc_lattice(ndiv, elen, &[-0.5, -0.5, -0.5]);
    assert_eq!(
        lat_tet2vtx.len(),
        ndiv * ndiv * (ndiv - 1) * 3 * 4 + ndiv * ndiv * 6 * 2
    );
    let lat_vtx2sdf: Vec<f64> = lat_vtx2xyz
        .iter()
        .map(|p| rad - del_geo_core::edge3::length(p, &center))
        .collect();
    let (tet2vtx, vtx2xyz, vtx2is_on_surface) =
        from_lattice(&lat_tet2vtx, &lat_vtx2xyz, &lat_vtx2sdf);
    // positive volume and the total volume
    let mut vol = 0.;
    for t in &tet2vtx {
        let v = del_geo_core::tet::volume(
            &vtx2xyz[t[0]],
            &vtx2xyz[t[1]],
            &vtx2xyz[t[2]],
            &vtx2xyz[t[3]],
        );
        assert!(v > 0., "{v}");
        vol += v;
    }
    let vol_exact = 4. / 3. * std::f64::consts::PI * rad * rad * rad;
    assert!(
        (vol - vol_exact).abs() < vol_exact * 0.02,
        "{vol} {vol_exact}"
    );
    // all the vertices are used
    let mut vtx2used = vec![false; vtx2xyz.len()];
    tet2vtx.iter().flatten().for_each(|&i| vtx2used[i] = true);
    assert!(vtx2used.iter().all(|&b| b));
    // conforming & consistently oriented: an interior face is shared by two tetrahedra
    // in the opposite orientations, and the boundary faces are on the surface
    let mut face2cnt = std::collections::HashMap::<[usize; 3], i32>::new();
    for t in &tet2vtx {
        for i_face in 0..4 {
            let f: [usize; 3] =
                std::array::from_fn(|k| t[del_geo_core::tet::IDX2NODE[i_face * 3 + k]]);
            let mut s = f;
            s.sort();
            // orientation: +1 if `f` is an even permutation of `s`
            let pos = f.map(|v| s.iter().position(|&w| w == v).unwrap());
            let even = (pos[0] + 1) % 3 == pos[1];
            *face2cnt.entry(s).or_insert(0) += if even { 1 } else { -1 };
        }
    }
    let mut num_boundary_face = 0;
    for (f, cnt) in &face2cnt {
        assert!(cnt.abs() <= 1);
        if *cnt == 0 {
            continue;
        }
        num_boundary_face += 1;
        for &iv in f {
            assert!(vtx2is_on_surface[iv]);
            let r = del_geo_core::edge3::length(&vtx2xyz[iv], &center);
            assert!((r - rad).abs() < elen * 0.1, "{r}");
        }
    }
    assert!(num_boundary_face > 0);
    println!(
        "ndiv:{ndiv} #tet:{} #vtx:{} vol_err:{:.2e}",
        tet2vtx.len(),
        vtx2xyz.len(),
        (vol - vol_exact) / vol_exact
    );
    // output for visual inspection
    {
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out).unwrap();
        let mut file = std::fs::File::create(
            path_dir_out.join(format!("isosurface_stuffing_sphere_{ndiv}.vtk")),
        )
        .unwrap();
        crate::io_vtk::write_vtk_points(&mut file, "isosurface_stuffing", &vtx2xyz).unwrap();
        crate::io_vtk::write_vtk_cells(
            &mut file,
            crate::io_vtk::VtkElementType::TETRA,
            tet2vtx.as_flattened(),
        )
        .unwrap();
    }
}
