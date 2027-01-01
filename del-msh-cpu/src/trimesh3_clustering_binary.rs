//! Hierarchy of clustered vertices of a 3D triangle mesh
//!
//! Each level is made by merging pairs of adjacent vertices in the one level finer,
//! hence the number of vertices is roughly halved.
//!
//! ported from
//! <https://github.com/nobuyuki83/delfem2/tree/master/examples_oldgl_glfw/142_BinaryClusteringPoints3D>

use del_geo_core::vec3::Vec3;

/// One level of the hierarchy of clustered vertices.
/// "vtx" is a mesh vertex in the finest level and a cluster in the other levels.
pub struct Level<Real> {
    /// center position
    pub vtx2xyz: Vec<[Real; 3]>,
    pub vtx2area: Vec<Real>,
    /// unit normal
    pub vtx2nrm: Vec<[Real; 3]>,
    /// offset of the adjacency (jagged array)
    pub vtx2idx: Vec<usize>,
    /// adjacent vertices, not including the vertex itself
    pub idx2vtx: Vec<usize>,
    /// index of this level's vertex for each vertex in the one level finer. Empty for the finest level.
    pub finer2vtx: Vec<usize>,
}

impl<Real> Level<Real>
where
    Real: num_traits::Float + std::ops::AddAssign + std::ops::MulAssign,
{
    /// The finest level, where the vertices are those of the mesh
    pub fn from_trimesh3(tri2vtx: &[[usize; 3]], vtx2xyz: &[[Real; 3]]) -> Self {
        let trimesh3 = || crate::trimesh3::TriMesh3Ref { tri2vtx, vtx2xyz };
        let (vtx2idx, idx2vtx) =
            crate::vtx2vtx::from_uniform_mesh::<usize, 3>(tri2vtx, vtx2xyz.len(), false);
        Self {
            vtx2xyz: vtx2xyz.to_vec(),
            vtx2area: crate::trimesh3::vtx2area(trimesh3()),
            vtx2nrm: crate::trimesh3::vtx2normal(trimesh3()),
            vtx2idx,
            idx2vtx,
            finer2vtx: vec![],
        }
    }

    /// Make one level coarser by merging pairs of adjacent vertices
    pub fn coarsen(&self) -> Self {
        let (num_cluster, vtx2cluster) =
            pairwise_clustering(&self.vtx2idx, &self.idx2vtx, &self.vtx2area);
        let (cluster2jdx, jdx2vtx) = inverse_map(&vtx2cluster, num_cluster);
        let mut cluster2xyz = Vec::with_capacity(num_cluster);
        let mut cluster2area = Vec::with_capacity(num_cluster);
        let mut cluster2nrm = Vec::with_capacity(num_cluster);
        for i_cluster in 0..num_cluster {
            match jdx2vtx[cluster2jdx[i_cluster]..cluster2jdx[i_cluster + 1]] {
                [i_vtx] => {
                    cluster2xyz.push(self.vtx2xyz[i_vtx]);
                    cluster2area.push(self.vtx2area[i_vtx]);
                    cluster2nrm.push(self.vtx2nrm[i_vtx]);
                }
                [i_vtx, j_vtx] => {
                    let (area_i, area_j) = (self.vtx2area[i_vtx], self.vtx2area[j_vtx]);
                    let area = area_i + area_j;
                    let ratio_i = if area > Real::zero() {
                        area_i / area
                    } else {
                        Real::one() / (Real::one() + Real::one())
                    };
                    let average = |a: &[Real; 3], b: &[Real; 3]| {
                        a.scale(ratio_i).add(&b.scale(Real::one() - ratio_i))
                    };
                    let nrm = average(&self.vtx2nrm[i_vtx], &self.vtx2nrm[j_vtx]);
                    let len = nrm.norm();
                    cluster2xyz.push(average(&self.vtx2xyz[i_vtx], &self.vtx2xyz[j_vtx]));
                    cluster2area.push(area);
                    cluster2nrm.push(if len > Real::epsilon() {
                        nrm.scale(Real::one() / len)
                    } else {
                        self.vtx2nrm[i_vtx] // the normals are opposite and cancel out
                    });
                }
                _ => unreachable!("a cluster has one or two vertices"),
            }
        }
        let (cluster2idx, idx2cluster) = cluster_adjacency(
            &self.vtx2idx,
            &self.idx2vtx,
            &vtx2cluster,
            &cluster2jdx,
            &jdx2vtx,
        );
        Self {
            vtx2xyz: cluster2xyz,
            vtx2area: cluster2area,
            vtx2nrm: cluster2nrm,
            vtx2idx: cluster2idx,
            idx2vtx: idx2cluster,
            finer2vtx: vtx2cluster,
        }
    }
}

/// Make the hierarchy from the finest level (i.e., the mesh vertices) to the coarsest level
///
/// * `num_coarsen` - the maximum number of coarsening. It stops earlier if there is nothing to merge.
pub fn levels_from_trimesh3<Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[Real; 3]],
    num_coarsen: usize,
) -> Vec<Level<Real>>
where
    Real: num_traits::Float + std::ops::AddAssign + std::ops::MulAssign,
{
    let mut levels = vec![Level::from_trimesh3(tri2vtx, vtx2xyz)];
    for _ in 0..num_coarsen {
        let finer = levels.last().unwrap();
        if finer.idx2vtx.is_empty() {
            break; // nothing to merge
        }
        let coarser = finer.coarsen();
        levels.push(coarser);
    }
    levels
}

/// Merge pairs of adjacent vertices. Pairs with a large difference in area are merged first.
/// A vertex whose neighbors are all merged with others makes a cluster by itself.
///
/// Returns the number of the clusters and the cluster index for each vertex
pub fn pairwise_clustering<Real>(
    vtx2idx: &[usize],
    idx2vtx: &[usize],
    vtx2area: &[Real],
) -> (usize, Vec<usize>)
where
    Real: num_traits::Float,
{
    let num_vtx = vtx2area.len();
    assert_eq!(vtx2idx.len(), num_vtx + 1);
    let mut edges = Vec::<(Real, usize, usize)>::with_capacity(idx2vtx.len() / 2);
    for i_vtx in 0..num_vtx {
        for &j_vtx in &idx2vtx[vtx2idx[i_vtx]..vtx2idx[i_vtx + 1]] {
            if j_vtx <= i_vtx {
                continue;
            }
            let area_min = vtx2area[i_vtx].min(vtx2area[j_vtx]);
            let area_max = vtx2area[i_vtx].max(vtx2area[j_vtx]);
            let score = if area_max > Real::zero() {
                area_min / area_max
            } else {
                Real::one()
            };
            edges.push((score, i_vtx, j_vtx));
        }
    }
    edges.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap()); // stable sort
    let mut vtx2cluster = vec![usize::MAX; num_vtx];
    let mut num_cluster = 0;
    for &(_, i_vtx, j_vtx) in &edges {
        if vtx2cluster[i_vtx] != usize::MAX || vtx2cluster[j_vtx] != usize::MAX {
            continue;
        }
        vtx2cluster[i_vtx] = num_cluster;
        vtx2cluster[j_vtx] = num_cluster;
        num_cluster += 1;
    }
    for i_cluster in vtx2cluster.iter_mut().filter(|c| **c == usize::MAX) {
        *i_cluster = num_cluster;
        num_cluster += 1;
    }
    (num_cluster, vtx2cluster)
}

/// List the vertices in each cluster as a jagged array
fn inverse_map(vtx2cluster: &[usize], num_cluster: usize) -> (Vec<usize>, Vec<usize>) {
    let mut cluster2jdx = vec![0; num_cluster + 1];
    for &i_cluster in vtx2cluster {
        cluster2jdx[i_cluster + 1] += 1;
    }
    for i_cluster in 0..num_cluster {
        cluster2jdx[i_cluster + 1] += cluster2jdx[i_cluster];
    }
    let mut cluster2end = cluster2jdx.clone();
    let mut jdx2vtx = vec![0; vtx2cluster.len()];
    for (i_vtx, &i_cluster) in vtx2cluster.iter().enumerate() {
        jdx2vtx[cluster2end[i_cluster]] = i_vtx;
        cluster2end[i_cluster] += 1;
    }
    (cluster2jdx, jdx2vtx)
}

/// Two clusters are adjacent if any of their vertices are adjacent
fn cluster_adjacency(
    vtx2idx: &[usize],
    idx2vtx: &[usize],
    vtx2cluster: &[usize],
    cluster2jdx: &[usize],
    jdx2vtx: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let num_cluster = cluster2jdx.len() - 1;
    let mut cluster2idx = Vec::with_capacity(num_cluster + 1);
    cluster2idx.push(0);
    let mut idx2cluster = vec![];
    let mut cluster2flag = vec![usize::MAX; num_cluster];
    for i_cluster in 0..num_cluster {
        cluster2flag[i_cluster] = i_cluster; // avoid self-connection
        for &i_vtx in &jdx2vtx[cluster2jdx[i_cluster]..cluster2jdx[i_cluster + 1]] {
            for &j_vtx in &idx2vtx[vtx2idx[i_vtx]..vtx2idx[i_vtx + 1]] {
                let j_cluster = vtx2cluster[j_vtx];
                if cluster2flag[j_cluster] != i_cluster {
                    cluster2flag[j_cluster] = i_cluster;
                    idx2cluster.push(j_cluster);
                }
            }
        }
        cluster2idx.push(idx2cluster.len());
    }
    (cluster2idx, idx2cluster)
}

#[test]
fn test_coarsen() {
    let trimesh3 = crate::trimesh3_primitive::sphere_yup::<usize, f64>(1.0, 32, 32);
    let mut level = Level::from_trimesh3(&trimesh3.tri2vtx, &trimesh3.vtx2xyz);
    let area: f64 = level.vtx2area.iter().sum();
    for _ in 0..8 {
        let coarser = level.coarsen();
        let num_vtx = coarser.vtx2xyz.len();
        assert_eq!(coarser.finer2vtx.len(), level.vtx2xyz.len());
        assert!(num_vtx < level.vtx2xyz.len() && num_vtx * 2 >= level.vtx2xyz.len());
        assert!((coarser.vtx2area.iter().sum::<f64>() - area).abs() < 1.0e-10);
        assert!(coarser
            .vtx2nrm
            .iter()
            .all(|n| (n.norm() - 1.).abs() < 1.0e-10));
        let adjacent = |i: usize| &coarser.idx2vtx[coarser.vtx2idx[i]..coarser.vtx2idx[i + 1]];
        for i_vtx in 0..num_vtx {
            for &j_vtx in adjacent(i_vtx) {
                assert_ne!(i_vtx, j_vtx);
                assert!(adjacent(j_vtx).contains(&i_vtx));
            }
        }
        level = coarser;
    }
}

/// Paint the mesh with a random color for each cluster
#[test]
fn test_vertex_color() -> anyhow::Result<()> {
    use rand::{RngExt, SeedableRng};
    let path_dir = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir)?;
    let (tri2vtx, vtx2xyz) = crate::io::wavefront_obj::load_tri_mesh::<_, usize, f64>(
        "../asset/bunny_1k.obj",
        Some(1.0),
    )?;
    let levels = levels_from_trimesh3(&tri2vtx, &vtx2xyz, 8);
    assert_eq!(levels.len(), 9);
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    // cluster index in the current level for each mesh vertex
    let mut vtx2cluster: Vec<usize> = (0..vtx2xyz.len()).collect();
    for (i_level, level) in levels.iter().enumerate() {
        if i_level > 0 {
            for i_cluster in vtx2cluster.iter_mut() {
                *i_cluster = level.finer2vtx[*i_cluster];
            }
        }
        let num_cluster = level.vtx2xyz.len();
        // The area of a cluster is the sum of the areas of the mesh vertices in it
        let mut cluster2area = vec![0f64; num_cluster];
        for (&i_cluster, area) in vtx2cluster.iter().zip(&levels[0].vtx2area) {
            cluster2area[i_cluster] += area;
        }
        for (area0, area1) in cluster2area.iter().zip(&level.vtx2area) {
            assert!(*area0 > 0. && (area0 - area1).abs() < 1.0e-10);
        }
        println!("level {i_level}: {num_cluster} clusters");
        let cluster2rgb: Vec<[f32; 3]> = (0..num_cluster)
            .map(|_| {
                let (r, g, b) = del_canvas::color::rgb_from_hsv(rng.random::<f32>(), 1., 1.);
                [r, g, b]
            })
            .collect();
        let vtx2rgb: Vec<_> = vtx2cluster.iter().map(|&i| cluster2rgb[i]).collect();
        crate::io::wavefront_obj::save_tri2vtx_vtx2xyz_vtx2rgb(
            path_dir.join(format!(
                "trimesh3_clustering_binary__vertex_color__{i_level}.obj"
            )),
            &tri2vtx,
            &vtx2xyz,
            &vtx2rgb,
        )?;
    }
    Ok(())
}
