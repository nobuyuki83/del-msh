//! Tetrahedral mesh generation from a signed distance field by isosurface stuffing
//! (Labelle & Shewchuk, "Isosurface Stuffing: Fast Tetrahedral Meshes with Good Dihedral Angles", 2007).
//!
//! The mesh is generated in three steps so that the signed distance can be evaluated in a batch
//! (e.g., [`crate::trimesh3_proximity::signed_distance_with_bvh`]):
//! 1. [`bcc_lattice`] (uniform) or [`adaptive_bcc_lattice`] (refined on an octree, e.g., with
//!    [`level_by_distance_to_surface`]): make a background lattice of tetrahedra,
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

/// corners of a face of a cube in a cyclic order: -x, +x, -y, +y, -z, +z
/// (corner `i` is at the bits (x,y,z) of `i`)
const FACE2CORNER: [[usize; 4]; 6] = [
    [0, 4, 6, 2],
    [1, 3, 7, 5],
    [0, 1, 5, 4],
    [2, 6, 7, 3],
    [0, 2, 3, 1],
    [4, 5, 7, 6],
];

/// cell of the octree for [`adaptive_bcc_lattice`]
struct Cell {
    level: usize,
    /// integer coordinates of the cell among the cells of the same level
    ipos: [i64; 3],
    /// index of the parent cell (`usize::MAX` for a root cell)
    parent: usize,
    /// index of the child cell at each corner (`usize::MAX` if there is none)
    children: [usize; 8],
}

/// octree whose cells are found by their level and integer coordinates
struct Octree {
    cells: Vec<Cell>,
    key2cell: std::collections::HashMap<(usize, [i64; 3]), usize>,
    ndiv: i64,
}

impl Octree {
    fn find(&self, level: usize, ipos: &[i64; 3]) -> Option<usize> {
        self.key2cell.get(&(level, *ipos)).copied()
    }

    fn is_in_domain(&self, level: usize, ipos: &[i64; 3]) -> bool {
        let n = self.ndiv << level;
        ipos.iter().all(|&i| 0 <= i && i < n)
    }

    /// Return the cell at `(level, ipos)`, making it and its missing ancestors if needed.
    /// The indices of the new cells are pushed to `new_cells`.
    fn make(&mut self, level: usize, ipos: &[i64; 3], new_cells: &mut Vec<usize>) -> usize {
        if let Some(ic) = self.find(level, ipos) {
            return ic;
        }
        assert!(level > 0 && self.is_in_domain(level, ipos));
        let ipos_parent = ipos.map(|i| i >> 1);
        let ic_parent = self.make(level - 1, &ipos_parent, new_cells);
        let ic = self.cells.len();
        self.cells.push(Cell {
            level,
            ipos: *ipos,
            parent: ic_parent,
            children: [usize::MAX; 8],
        });
        self.cells[ic_parent].children[child_index(ipos)] = ic;
        self.key2cell.insert((level, *ipos), ic);
        new_cells.push(ic);
        ic
    }
}

/// index of a cell among the children of its parent
fn child_index(ipos: &[i64; 3]) -> usize {
    (ipos[0] & 1) as usize | (((ipos[1] & 1) as usize) << 1) | (((ipos[2] & 1) as usize) << 2)
}

/// Body-centered cubic (BCC) lattice of tetrahedra adaptively refined on an octree.
///
/// The root cells are `ndiv^3` cubes of `elen` width whose minimum corner is `org`.
/// A cell is subdivided into its children one by one: `need_child(center, width, level)` is
/// called for each child with its center, its width and its level (the root cells are level 0).
/// Afterwards, more cells are made so that the levels of the cells sharing a face or an edge
/// differ at most by one.
///
/// The tetrahedra are made from the cell centers following the adaptive version of isosurface
/// stuffing: a pair of adjacent cells of the same level makes BCC tetrahedra, which are bisected
/// at the edge midpoints if the edge is shared with finer cells; a face with finer cells on it
/// is split at its center; a face toward a coarser cell is covered by two half pyramids.
///
/// Returns `(tet2vtx, vtx2xyz)`. All the tetrahedra have positive volume.
pub fn adaptive_bcc_lattice<Real, F>(
    ndiv: usize,
    elen: Real,
    org: &[Real; 3],
    mut need_child: F,
) -> (Vec<[usize; 4]>, Vec<[Real; 3]>)
where
    Real: num_traits::Float + 'static,
    F: FnMut(&[Real; 3], Real, usize) -> bool,
{
    let two = Real::one() + Real::one();
    let mut tree = Octree {
        cells: vec![],
        key2cell: std::collections::HashMap::new(),
        ndiv: ndiv as i64,
    };
    for iz in 0..ndiv as i64 {
        for iy in 0..ndiv as i64 {
            for ix in 0..ndiv as i64 {
                tree.key2cell.insert((0, [ix, iy, iz]), tree.cells.len());
                tree.cells.push(Cell {
                    level: 0,
                    ipos: [ix, iy, iz],
                    parent: usize::MAX,
                    children: [usize::MAX; 8],
                });
            }
        }
    }
    // refinement, coarse to fine
    let mut new_cells = vec![];
    let mut ic = 0;
    while ic < tree.cells.len() {
        let level = tree.cells[ic].level;
        let ipos = tree.cells[ic].ipos;
        let width_child = elen / two.powi(level as i32 + 1);
        for i_child in 0..8 {
            if tree.cells[ic].children[i_child] != usize::MAX {
                continue;
            }
            let ipos_child: [i64; 3] =
                std::array::from_fn(|k| ipos[k] * 2 + ((i_child >> k) & 1) as i64);
            let center: [Real; 3] = std::array::from_fn(|k| {
                org[k] + (Real::from(ipos_child[k]).unwrap() + two.recip()) * width_child
            });
            if need_child(&center, width_child, level + 1) {
                tree.make(level + 1, &ipos_child, &mut new_cells);
            }
        }
        ic += 1;
    }
    // 2:1 balance across the faces and the edges
    let mut stack: Vec<usize> = (0..tree.cells.len()).collect();
    while let Some(ic) = stack.pop() {
        let level = tree.cells[ic].level;
        if level == 0 {
            continue;
        }
        let ipos = tree.cells[ic].ipos;
        for d in 0..27 {
            let dir = [d % 3, (d / 3) % 3, d / 9].map(|i| i as i64 - 1);
            let num_nonzero = dir.iter().filter(|&&i| i != 0).count();
            if num_nonzero != 1 && num_nonzero != 2 {
                continue; // only face and edge neighbors
            }
            let ipos_nbr: [i64; 3] = std::array::from_fn(|k| ipos[k] + dir[k]);
            if !tree.is_in_domain(level, &ipos_nbr) {
                continue;
            }
            tree.make(level - 1, &ipos_nbr.map(|i| i >> 1), &mut stack);
        }
    }
    // the points are on the integer grid of half the width of the finest cells
    let max_level = tree.cells.iter().map(|c| c.level).max().unwrap_or(0);
    let unit = elen / two.powi(max_level as i32 + 1);
    // lattice coordinates (0..=2) of a cell to the integer grid
    let lat2grid = |c: &Cell, lat: [i64; 3]| -> [i64; 3] {
        let half = 1i64 << (max_level - c.level);
        std::array::from_fn(|k| c.ipos[k] * 2 * half + lat[k] * half)
    };
    let corner2lat = |i: usize| -> [i64; 3] { std::array::from_fn(|k| ((i >> k) & 1) as i64 * 2) };
    // all the points are either the corners or the centers of the cells
    let mut grid2vtx = std::collections::HashMap::<[i64; 3], usize>::new();
    let mut vtx2xyz = vec![];
    let mut is_corner = std::collections::HashSet::<[i64; 3]>::new();
    for c in &tree.cells {
        for lat in (0..8).map(corner2lat).chain(std::iter::once([1, 1, 1])) {
            let g = lat2grid(c, lat);
            if lat != [1, 1, 1] {
                is_corner.insert(g);
            }
            grid2vtx.entry(g).or_insert_with(|| {
                vtx2xyz.push(std::array::from_fn(|k| {
                    org[k] + Real::from(g[k]).unwrap() * unit
                }));
                vtx2xyz.len() - 1
            });
        }
    }
    let mid = |a: [i64; 3], b: [i64; 3]| -> [i64; 3] { std::array::from_fn(|k| (a[k] + b[k]) / 2) };
    // A face on the boundary of the domain may have a midpoint on its edges made by the finer
    // cells across the other face sharing the edge. Such a face is split at its center (a new
    // point) instead of the half pyramids, which would leave the midpoint hanging.
    // (The 2:1 balance prevents this for the faces inside the domain.)
    for c in &tree.cells {
        for (iface, face) in FACE2CORNER.iter().enumerate() {
            let (dim, sign) = (iface / 2, iface % 2);
            let mut ipos_nbr = c.ipos;
            ipos_nbr[dim] += sign as i64 * 2 - 1;
            if tree.is_in_domain(c.level, &ipos_nbr) {
                continue;
            }
            let mut lat_face = [1i64; 3];
            lat_face[dim] = sign as i64 * 2;
            let g = lat2grid(c, lat_face);
            if is_corner.contains(&g) {
                continue;
            }
            let has_midpoint = (0..4).any(|ie| {
                let lat_em = mid(corner2lat(face[ie]), corner2lat(face[(ie + 1) % 4]));
                is_corner.contains(&lat2grid(c, lat_em))
            });
            if !has_midpoint {
                continue;
            }
            is_corner.insert(g);
            grid2vtx.insert(g, vtx2xyz.len());
            vtx2xyz.push(std::array::from_fn(|k| {
                org[k] + Real::from(g[k]).unwrap() * unit
            }));
        }
    }
    // index of the point at the lattice coordinates of a cell, if it exists
    let lat2vtx = |c: &Cell, lat: [i64; 3]| -> Option<usize> {
        let g = lat2grid(c, lat);
        let is_center = lat == [1, 1, 1];
        if !is_center && !is_corner.contains(&g) {
            return None;
        }
        grid2vtx.get(&g).copied()
    };
    let mut tet2vtx = vec![];
    let mut push = |t: [usize; 4]| {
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
    for c in &tree.cells {
        let ip_c = lat2vtx(c, [1, 1, 1]).unwrap();
        for (iface, face) in FACE2CORNER.iter().enumerate() {
            let (dim, sign) = (iface / 2, iface % 2);
            let f = face.map(|i| lat2vtx(c, corner2lat(i)).unwrap());
            let lat_face = {
                let mut l = [1i64; 3];
                l[dim] = sign as i64 * 2;
                l
            };
            // the 4 edges of the face: (corner, midpoint, next corner)
            let edges: [(usize, Option<usize>, usize); 4] = std::array::from_fn(|ie| {
                let (i0, i1) = (face[ie], face[(ie + 1) % 4]);
                let em = lat2vtx(c, mid(corner2lat(i0), corner2lat(i1)));
                (i0, em, i1)
            });
            if let Some(ip_d) = lat2vtx(c, lat_face) {
                // the face is split at its center: cover the quarters without children
                for (ie, &(i0, em, i1)) in edges.iter().enumerate() {
                    let (ip_e0, ip_e1) = (f[ie], f[(ie + 1) % 4]);
                    match em {
                        None => push([ip_c, ip_d, ip_e0, ip_e1]),
                        Some(ip_em) => {
                            if c.children[i0] == usize::MAX {
                                push([ip_c, ip_d, ip_e0, ip_em]);
                            }
                            if c.children[i1] == usize::MAX {
                                push([ip_c, ip_d, ip_em, ip_e1]);
                            }
                        }
                    }
                }
                continue;
            }
            let ipos_nbr: [i64; 3] =
                std::array::from_fn(|k| c.ipos[k] + if k == dim { sign as i64 * 2 - 1 } else { 0 });
            match tree.find(c.level, &ipos_nbr) {
                Some(ic_nbr) => {
                    if sign == 0 {
                        continue; // made from the other cell
                    }
                    let ip_ca = lat2vtx(&tree.cells[ic_nbr], [1, 1, 1]).unwrap();
                    for (ie, &(_, em, _)) in edges.iter().enumerate() {
                        let (ip_e0, ip_e1) = (f[ie], f[(ie + 1) % 4]);
                        match em {
                            None => push([ip_c, ip_ca, ip_e0, ip_e1]),
                            Some(ip_em) => {
                                push([ip_c, ip_ca, ip_e0, ip_em]);
                                push([ip_c, ip_ca, ip_em, ip_e1]);
                            }
                        }
                    }
                }
                None => {
                    // half pyramids. The diagonal passes through the center of the parent cell
                    // (internal face) or the center of the face of the parent cell (external face)
                    let diag0 = if c.parent == usize::MAX {
                        true
                    } else {
                        let k = child_index(&c.ipos);
                        let is_external = (k >> dim) & 1 == sign;
                        let q = if is_external { k } else { 7 - k };
                        q == face[0] || q == face[2]
                    };
                    if diag0 {
                        push([ip_c, f[0], f[1], f[2]]);
                        push([ip_c, f[2], f[3], f[0]]);
                    } else {
                        push([ip_c, f[0], f[1], f[3]]);
                        push([ip_c, f[1], f[2], f[3]]);
                    }
                }
            }
        }
    }
    (tet2vtx, vtx2xyz)
}

/// Refinement level of the original implementation: the finest level `level_srf` within `nlayer`
/// layers (of the finest cells) from the surface, and one level coarser each time the distance
/// doubles inside.
///
/// * `sdf` - signed distance (positive inside)
/// * `elen` - width of the root cells
pub fn level_by_distance_to_surface<Real>(
    sdf: Real,
    elen: Real,
    level_srf: usize,
    nlayer: usize,
) -> usize
where
    Real: num_traits::Float,
{
    let elen_srf = elen / Real::from(1usize << level_srf).unwrap();
    let dist = sdf - elen_srf * Real::from(nlayer).unwrap();
    if dist < elen_srf {
        return level_srf;
    }
    // truncation toward zero as in the original implementation
    let level = Real::from(level_srf).unwrap() - (dist / elen_srf).log2();
    if level <= Real::zero() {
        0
    } else {
        level.to_usize().unwrap()
    }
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
/// Returns `(tet2vtx, vtx2xyz, vtx2is_on_surface)`. The vertices are the retained lattice points
/// (in the order of the lattice) followed by the new vertices on the edges.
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
    // Output the retained lattice points, then the points on the crossed edges.
    let mut lat2vtx = vec![usize::MAX; num_lat];
    let mut vtx2xyz = Vec::new();
    let mut vtx2is_on_surface = Vec::new();
    for ip in 0..num_lat {
        if flag[ip] == 1 {
            continue;
        }
        // Clipping discards every incident tetrahedron if a warped point has no inside neighbor.
        if flag[ip] == 0
            && !idx2vtx[vtx2idx[ip]..vtx2idx[ip + 1]]
                .iter()
                .any(|&jp| flag[jp] == 2)
        {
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

/// Check that the tetrahedra have positive volume, all the vertices are used, and the mesh is
/// conforming and consistently oriented (an interior face is shared by two tetrahedra in the
/// opposite orientations). Returns the total volume and the boundary faces.
#[cfg(test)]
fn check_tet_mesh(tet2vtx: &[[usize; 4]], vtx2xyz: &[[f64; 3]]) -> (f64, Vec<[usize; 3]>) {
    let mut vol = 0.;
    for t in tet2vtx {
        let v = del_geo_core::tet::volume(
            &vtx2xyz[t[0]],
            &vtx2xyz[t[1]],
            &vtx2xyz[t[2]],
            &vtx2xyz[t[3]],
        );
        assert!(v > 0., "{v}");
        vol += v;
    }
    let mut vtx2used = vec![false; vtx2xyz.len()];
    tet2vtx.iter().flatten().for_each(|&i| vtx2used[i] = true);
    assert!(vtx2used.iter().all(|&b| b));
    let mut face2cnt = std::collections::HashMap::<[usize; 3], i32>::new();
    for t in tet2vtx {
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
    let mut boundary = vec![];
    for (f, cnt) in face2cnt {
        assert!(cnt.abs() <= 1, "{f:?} {cnt}");
        if cnt != 0 {
            boundary.push(f);
        }
    }
    (vol, boundary)
}

#[cfg(test)]
fn write_vtk(name: &str, tet2vtx: &[[usize; 4]], vtx2xyz: &[[f64; 3]]) {
    let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir_out).unwrap();
    let mut file = std::fs::File::create(path_dir_out.join(format!("{name}.vtk"))).unwrap();
    crate::io::vtk::write_vtk_points(&mut file, name, vtx2xyz).unwrap();
    crate::io::vtk::write_vtk_cells(
        &mut file,
        crate::io::vtk::VtkElementType::TETRA,
        tet2vtx.as_flattened(),
    )
    .unwrap();
}

/// Check the clipped mesh of a sphere. Returns the relative error of the volume.
#[cfg(test)]
fn check_sphere(
    tet2vtx: &[[usize; 4]],
    vtx2xyz: &[[f64; 3]],
    vtx2is_on_surface: &[bool],
    center: &[f64; 3],
    rad: f64,
    tol_rad: f64,
) -> f64 {
    let (vol, boundary) = check_tet_mesh(tet2vtx, vtx2xyz);
    assert!(!boundary.is_empty());
    for f in &boundary {
        for &iv in f {
            assert!(vtx2is_on_surface[iv]);
            let r = del_geo_core::edge3::length(&vtx2xyz[iv], center);
            assert!((r - rad).abs() < tol_rad, "{r}");
        }
    }
    let vol_exact = 4. / 3. * std::f64::consts::PI * rad * rad * rad;
    (vol - vol_exact) / vol_exact
}

#[test]
fn test_sphere() {
    let rad = 0.33;
    for (ndiv, center) in [
        (20, [0., 0., 0.]),
        (13, [0.031, -0.017, 0.007]),
        (31, [-0.011, 0.023, 0.041]),
    ] {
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
        let err = check_sphere(
            &tet2vtx,
            &vtx2xyz,
            &vtx2is_on_surface,
            &center,
            rad,
            elen * 0.1,
        );
        assert!(err.abs() < 0.02, "{err}");
        println!(
            "ndiv:{ndiv} #tet:{} #vtx:{} vol_err:{err:.2e}",
            tet2vtx.len(),
            vtx2xyz.len()
        );
        write_vtk(
            &format!("isosurface_stuffing__sphere__{ndiv}"),
            &tet2vtx,
            &vtx2xyz,
        );
    }
}

#[test]
fn test_adaptive_bcc_lattice() {
    use rand::RngExt;
    use rand::SeedableRng;
    // without refinement, the same as the uniform lattice
    {
        let (tet2vtx0, vtx2xyz0) = bcc_lattice(4, 0.5, &[0., 0., 0.]);
        let (tet2vtx1, vtx2xyz1) = adaptive_bcc_lattice(4, 0.5, &[0., 0., 0.], |_, _, _| false);
        assert_eq!(tet2vtx0.len(), tet2vtx1.len());
        assert_eq!(vtx2xyz0.len(), vtx2xyz1.len());
    }
    // random refinement: the lattice fills the box conformingly
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    for i_itr in 0..30 {
        let ndiv = 1 + i_itr % 3;
        let max_level = 1 + i_itr % 4;
        let prob = rng.random_range(0.05..0.4);
        let elen = 0.7;
        let org = [0.1, -0.2, 0.3];
        let (tet2vtx, vtx2xyz) = adaptive_bcc_lattice(ndiv, elen, &org, |_, _, level| {
            level <= max_level && rng.random_bool(prob)
        });
        let (vol, boundary) = check_tet_mesh(&tet2vtx, &vtx2xyz);
        let width = elen * ndiv as f64;
        assert!(
            (vol - width * width * width).abs() < 1.0e-10,
            "{vol} {}",
            width * width * width
        );
        // the boundary faces are on the faces of the box
        for f in &boundary {
            let on_box = (0..3).any(|k| {
                [org[k], org[k] + width]
                    .iter()
                    .any(|&b| f.iter().all(|&iv| (vtx2xyz[iv][k] - b).abs() < 1.0e-10))
            });
            assert!(
                on_box,
                "itr:{i_itr} ndiv:{ndiv} max_level:{max_level} {:?}",
                f.map(|iv| vtx2xyz[iv].map(|x| (x - org[0].min(org[1]).min(org[2])) / elen))
            );
        }
        if i_itr == 29 {
            write_vtk(
                "isosurface_stuffing__adaptive_bcc_lattice",
                &tet2vtx,
                &vtx2xyz,
            );
        }
    }
}

#[test]
fn test_adaptive_sphere() {
    let rad = 0.33;
    let ndiv = 4;
    let elen = 1.0 / ndiv as f64;
    let org = [-0.5, -0.5, -0.5];
    for (level_srf, center) in [(2, [0., 0., 0.]), (3, [0.031, -0.017, 0.007])] {
        let sdf = |p: &[f64; 3]| rad - del_geo_core::edge3::length(p, &center);
        let (lat_tet2vtx, lat_vtx2xyz) =
            adaptive_bcc_lattice(ndiv, elen, &org, |p, width, level| {
                let s = sdf(p);
                -s < width * 3.0 && level <= level_by_distance_to_surface(s, elen, level_srf, 1)
            });
        let lat_vtx2sdf: Vec<f64> = lat_vtx2xyz.iter().map(sdf).collect();
        let (tet2vtx, vtx2xyz, vtx2is_on_surface) =
            from_lattice(&lat_tet2vtx, &lat_vtx2xyz, &lat_vtx2sdf);
        let elen_srf = elen / (1 << level_srf) as f64;
        let err = check_sphere(
            &tet2vtx,
            &vtx2xyz,
            &vtx2is_on_surface,
            &center,
            rad,
            elen_srf * 0.1,
        );
        println!(
            "level_srf:{level_srf} #tet:{} #vtx:{} vol_err:{err:.2e}",
            tet2vtx.len(),
            vtx2xyz.len()
        );
        assert!(err.abs() < 0.02, "{err}");
        write_vtk(
            &format!("isosurface_stuffing__adaptive_sphere__{level_srf}"),
            &tet2vtx,
            &vtx2xyz,
        );
    }
}

#[test]
fn test_adaptive_bunny_1k() {
    use crate::trimesh3_proximity::{signed_distance_with_bvh, PseudoNormals};
    // Leave a margin around the mesh in the unit cube.
    let (tri2vtx, xyz) = crate::io::wavefront_obj::load_tri_mesh::<_, usize, f64>(
        "../asset/bunny_1k.obj",
        Some(0.8),
    )
    .unwrap();
    let pseudo = PseudoNormals::new(&tri2vtx, &xyz);
    let node2tri_btree = crate::bvhnodes_topdown_trimesh3::from_triangle_mesh(&tri2vtx, &xyz);
    let node2aabb = crate::bvhnode2aabb3::from_uniform_mesh_with_bvh::<usize, f64, 3>(
        0,
        &node2tri_btree,
        &tri2vtx,
        &xyz,
        None,
    );
    let sdf = |points: &[[f64; 3]]| {
        signed_distance_with_bvh(&tri2vtx, &xyz, &pseudo, &node2tri_btree, &node2aabb, points)
    };

    let ndiv = 6;
    let elen = 1.0 / ndiv as f64;
    let level_srf = 3;
    let (lat_tet2vtx, lat_vtx2xyz) =
        adaptive_bcc_lattice(ndiv, elen, &[-0.5; 3], |p, width, level| {
            if level > level_srf {
                return false;
            }
            let s = sdf(std::slice::from_ref(p))[0];
            -s < width * 3.0 && level <= level_by_distance_to_surface(s, elen, level_srf, 1)
        });
    let (tet2vtx, vtx2xyz, vtx2is_on_surface) =
        from_lattice(&lat_tet2vtx, &lat_vtx2xyz, &sdf(&lat_vtx2xyz));

    let (vol, boundary) = check_tet_mesh(&tet2vtx, &vtx2xyz);
    assert!(!boundary.is_empty());
    assert!(boundary.iter().flatten().all(|&i| vtx2is_on_surface[i]));
    let surface: Vec<_> = vtx2xyz
        .iter()
        .zip(&vtx2is_on_surface)
        .filter_map(|(&p, &on_surface)| on_surface.then_some(p))
        .collect();
    let elen_srf = elen / (1 << level_srf) as f64;
    for d in sdf(&surface) {
        assert!(d.abs() < elen_srf, "surface distance: {d}");
    }
    // Sum signed volumes of the triangles coned to the origin.
    let vol_ref: f64 = tri2vtx
        .iter()
        .map(|&[a, b, c]| del_geo_core::tet::volume(&[0.; 3], &xyz[a], &xyz[b], &xyz[c]))
        .sum();
    let err = (vol - vol_ref) / vol_ref;
    println!(
        "bunny_1k #tet:{} #vtx:{} vol_err:{err:.2e}",
        tet2vtx.len(),
        vtx2xyz.len()
    );
    assert!(err.abs() < 0.02, "{err}");
    write_vtk("isosurface_stuffing__adaptive_bunny_1k", &tet2vtx, &vtx2xyz);
}
