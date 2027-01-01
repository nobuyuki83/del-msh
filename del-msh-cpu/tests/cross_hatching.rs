//! Cross-hatching of a 3D triangle mesh with evenly-spaced streamlines of a cross field.
//!
//! - The cross field is computed on the vertices by [`del_msh_cpu::trimesh3_4rotsym`]
//! - The candidates of the seeds are sampled uniformly on the surface.
//!   The two directions of the cross at each candidate give two possible strokes
//! - A stroke is traced on the surface from a seed in the both ways. It stops when it comes close to
//!   another stroke running in parallel, while it can cross the perpendicular ones
//! - The next seed is the candidate closest to the existing parallel strokes among those
//!   separated at least by the target spacing. Hence, the strokes are packed side by side
//!
//! The spacing is constant on the surface, i.e., independent of the view and the shading.
//!
//! Bruno Jobard and Wilfrid Lefer. "Creating Evenly-Spaced Streamlines of Arbitrary Density". 1997
//! Aaron Hertzmann and Denis Zorin. "Illustrating Smooth Surfaces". SIGGRAPH 2000

use del_geo_core::vec3::Vec3;
use del_msh_cpu::trimesh::PointOnTriMesh;
use del_msh_cpu::trimesh3_4rotsym;
use rand::{RngExt, SeedableRng};
use std::collections::HashMap;

/// strokes are parallel if the angle between them is less than 45 degrees
const COS_PARALLEL: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// triangle mesh with a cross field
struct Surface {
    tri2vtx: Vec<[usize; 3]>,
    vtx2xyz: Vec<[f64; 3]>,
    /// the `i`-th edge is opposite to the `i`-th node
    tri2tri: Vec<[usize; 3]>,
    /// unit normal
    tri2nrm: Vec<[f64; 3]>,
    vtx2nrm: Vec<[f64; 3]>,
    /// one of the four directions of the cross
    vtx2dir: Vec<[f64; 3]>,
}

impl Surface {
    fn new<RNG: rand::Rng>(
        tri2vtx: Vec<[usize; 3]>,
        vtx2xyz: Vec<[f64; 3]>,
        rng: &mut RNG,
    ) -> Self {
        let trimesh3 = || del_msh_cpu::trimesh3::TriMesh3Ref {
            tri2vtx: &tri2vtx,
            vtx2xyz: &vtx2xyz,
        };
        let tri2tri = del_msh_cpu::elem2elem::from_uniform_mesh::<_, 3, 3>(
            &tri2vtx,
            &del_geo_core::tri::FACE2IDX,
            &del_geo_core::tri::IDX2NODE,
            vtx2xyz.len(),
        );
        let tri2nrm = tri2vtx
            .iter()
            .map(|t| {
                let [p0, p1, p2] = t.map(|i_vtx| vtx2xyz[i_vtx]);
                del_geo_core::tri3::unit_normal_area(&p0, &p1, &p2).0
            })
            .collect();
        let vtx2nrm = del_msh_cpu::trimesh3::vtx2normal(trimesh3());
        let vtx2dir = trimesh3_4rotsym::vtx2dir_multilevel(&tri2vtx, &vtx2xyz, 8, rng);
        Self {
            tri2tri,
            tri2nrm,
            vtx2nrm,
            vtx2dir,
            tri2vtx,
            vtx2xyz,
        }
    }

    fn position(&self, loc: &PointOnTriMesh<f64>) -> [f64; 3] {
        loc.position(&self.tri2vtx, &self.vtx2xyz)
    }

    /// Unit direction of the cross field on the triangle. The closest to `dir_ref` among the four
    fn direction(&self, loc: &PointOnTriMesh<f64>, dir_ref: &[f64; 3]) -> [f64; 3] {
        let mut dir = [0.; 3];
        for (&i_vtx, &weight) in self.tri2vtx[loc.i_tri].iter().zip(&loc.bc) {
            let u = self.vtx2dir[i_vtx];
            let v = self.vtx2nrm[i_vtx].cross(&u);
            let (du, dv) = (u.dot(dir_ref), v.dot(dir_ref));
            let (d, dot) = if du.abs() > dv.abs() {
                (u, du)
            } else {
                (v, dv)
            };
            dir.add_in_place(&d.scale(weight * dot.signum()));
        }
        let nrm = &self.tri2nrm[loc.i_tri];
        let dir = dir.sub(&nrm.scale(dir.dot(nrm)));
        let len = dir.norm();
        if len > 1.0e-10 {
            dir.scale(1. / len)
        } else {
            *dir_ref // the field is singular
        }
    }

    /// change of the barycentric coordinates when a point moves in the direction `dir`
    fn dbc(&self, i_tri: usize, dir: &[f64; 3]) -> [f64; 3] {
        let p = self.tri2vtx[i_tri].map(|i_vtx| self.vtx2xyz[i_vtx]);
        let area2 = 2. * del_geo_core::tri3::area(&p[0], &p[1], &p[2]);
        std::array::from_fn(|i| {
            let edge = p[(i + 2) % 3].sub(&p[(i + 1) % 3]);
            self.tri2nrm[i_tri].cross(&edge).dot(dir) / area2
        })
    }

    /// Move to the adjacent triangle over the edge `i_edge`, and unfold the direction.
    /// `None` if the edge is on the boundary
    fn cross_edge(
        &self,
        loc: &PointOnTriMesh<f64>,
        i_edge: usize,
        dir: &[f64; 3],
    ) -> Option<(PointOnTriMesh<f64>, usize, [f64; 3])> {
        let j_tri = self.tri2tri[loc.i_tri][i_edge];
        if j_tri == usize::MAX {
            return None;
        }
        let node2vtx = &self.tri2vtx[loc.i_tri];
        let (i0, i1) = ((i_edge + 1) % 3, (i_edge + 2) % 3);
        let mut bc = [0.; 3];
        let mut j_edge = 0;
        for (j_node, &j_vtx) in self.tri2vtx[j_tri].iter().enumerate() {
            if j_vtx == node2vtx[i0] {
                bc[j_node] = loc.bc[i0];
            } else if j_vtx == node2vtx[i1] {
                bc[j_node] = loc.bc[i1];
            } else {
                j_edge = j_node;
            }
        }
        let e = self.vtx2xyz[node2vtx[i1]]
            .sub(&self.vtx2xyz[node2vtx[i0]])
            .normalize();
        let (ni, nj) = (&self.tri2nrm[loc.i_tri], &self.tri2nrm[j_tri]);
        let dir = e
            .scale(dir.dot(&e))
            .add(&nj.cross(&e).scale(dir.dot(&ni.cross(&e))));
        Some((PointOnTriMesh { i_tri: j_tri, bc }, j_edge, dir))
    }
}

/// point on a stroke
#[derive(Clone, Copy)]
struct Sample {
    pos: [f64; 3],
    /// unit tangent of the stroke
    dir: [f64; 3],
    /// unit normal of the surface
    nrm: [f64; 3],
    /// signed arc length from the seed
    arclen: f64,
}

impl Sample {
    /// `false` for strokes crossing each other and those on the opposite sides of a thin part
    fn is_parallel(&self, dir: &[f64; 3], nrm: &[f64; 3]) -> bool {
        self.dir.dot(dir).abs() > COS_PARALLEL && self.nrm.dot(nrm) > 0.
    }
}

/// uniform grid to find points in a sphere
struct HashGrid {
    cell_width: f64,
    cell2idx: HashMap<[i64; 3], Vec<usize>>,
}

impl HashGrid {
    fn new(cell_width: f64) -> Self {
        Self {
            cell_width,
            cell2idx: HashMap::new(),
        }
    }

    fn cell(&self, p: &[f64; 3]) -> [i64; 3] {
        p.map(|x| (x / self.cell_width).floor() as i64)
    }

    fn insert(&mut self, p: &[f64; 3], idx: usize) {
        self.cell2idx.entry(self.cell(p)).or_default().push(idx);
    }

    /// superset of the points closer than the cell width
    fn neighbors(&self, p: &[f64; 3]) -> impl Iterator<Item = usize> + '_ {
        let c = self.cell(p);
        itertools::iproduct!(-1..=1, -1..=1, -1..=1)
            .filter_map(move |(i, j, k)| self.cell2idx.get(&[c[0] + i, c[1] + j, c[2] + k]))
            .flatten()
            .copied()
    }
}

struct Params {
    /// target distance between the parallel strokes
    spacing: f64,
    /// a stroke stops if the distance to a parallel stroke is smaller than this
    spacing_stop: f64,
    /// maximum distance between the points in a stroke
    step: f64,
    /// shorter strokes are discarded
    min_length: f64,
    num_candidate: usize,
}

/// strokes and the grid of their points
struct Strokes {
    samples: Vec<Sample>,
    /// jagged array
    stroke2idx: Vec<usize>,
    grid: HashGrid,
}

impl Strokes {
    fn is_close_to_parallel(&self, s: &Sample, dist: f64) -> bool {
        self.grid.neighbors(&s.pos).any(|i| {
            let t = &self.samples[i];
            t.pos.sub(&s.pos).squared_norm() < dist * dist && t.is_parallel(&s.dir, &s.nrm)
        })
    }
}

/// Trace the cross field from the end of `line`, and append the points to it
/// * `sign` - sign of the arc length
fn trace_one_way(
    surf: &Surface,
    strokes: &Strokes,
    prm: &Params,
    mut loc: PointOnTriMesh<f64>,
    dir_ini: &[f64; 3],
    sign: f64,
    line: &mut Vec<Sample>,
) {
    const TOL: f64 = 1.0e-9; // for barycentric coordinates
    let mut dir_ref = *dir_ini;
    let mut arclen = 0f64;
    let mut edge_in = usize::MAX; // the edge where the stroke came in
    let mut num_stuck = 0;
    while num_stuck < 10 {
        let mut dir = surf.direction(&loc, &dir_ref);
        let mut dbc = surf.dbc(loc.i_tri, &dir);
        if edge_in != usize::MAX && loc.bc[edge_in] < TOL && dbc[edge_in] < 0. {
            // The directions in the two triangles push the stroke to each other. Slide on the edge
            let [p0, p1] = [1, 2].map(|i| surf.vtx2xyz[surf.tri2vtx[loc.i_tri][(edge_in + i) % 3]]);
            let e = p1.sub(&p0).normalize();
            dir = e.scale(e.dot(&dir).signum());
            dbc = surf.dbc(loc.i_tri, &dir);
            dbc[edge_in] = 0.;
        }
        let mut len = prm.step;
        let mut edge_out = usize::MAX;
        for (i_edge, (&b, &db)) in loc.bc.iter().zip(&dbc).enumerate() {
            if db < 0. && b < -db * len {
                len = b / -db;
                edge_out = i_edge;
            }
        }
        for (b, db) in loc.bc.iter_mut().zip(&dbc) {
            *b = (*b + len * db).max(0.);
        }
        if edge_out != usize::MAX {
            loc.bc[edge_out] = 0.;
        }
        let sum: f64 = loc.bc.iter().sum();
        loc.bc = loc.bc.map(|b| b / sum);
        if len > prm.step * 1.0e-6 {
            num_stuck = 0;
            arclen += len;
            let sample = Sample {
                pos: surf.position(&loc),
                dir,
                nrm: surf.tri2nrm[loc.i_tri],
                arclen: arclen * sign,
            };
            // the stroke itself may come back
            let is_close_to_itself = line.iter().any(|t| {
                (t.arclen - sample.arclen).abs() > 3. * prm.spacing_stop
                    && t.pos.sub(&sample.pos).norm() < prm.spacing_stop
                    && t.is_parallel(&sample.dir, &sample.nrm)
            });
            if is_close_to_itself || strokes.is_close_to_parallel(&sample, prm.spacing_stop) {
                return;
            }
            line.push(sample);
        } else {
            num_stuck += 1;
        }
        dir_ref = dir;
        if edge_out != usize::MAX {
            let Some(next) = surf.cross_edge(&loc, edge_out, &dir) else {
                return;
            };
            (loc, edge_in, dir_ref) = next;
        }
    }
}

/// possible seed of the two strokes perpendicular to each other
struct Candidate {
    loc: PointOnTriMesh<f64>,
    pos: [f64; 3],
    nrm: [f64; 3],
    dirs: [[f64; 3]; 2],
    /// distance to the parallel strokes. Infinity if it is far, and NaN if the seed is used
    dists: [f64; 2],
}

fn sample_candidates<RNG: rand::Rng>(
    surf: &Surface,
    num_candidate: usize,
    rng: &mut RNG,
) -> Vec<Candidate> {
    let tri2cumsumarea =
        del_msh_cpu::trimesh::tri2cumsumarea(&surf.tri2vtx, surf.vtx2xyz.as_flattened(), 3);
    (0..num_candidate)
        .map(|_| {
            let loc = del_msh_cpu::trimesh::sample_uniformly(
                &tri2cumsumarea,
                rng.random::<f64>(),
                rng.random::<f64>(),
            );
            let i_tri = loc.i_tri;
            let nrm = surf.tri2nrm[i_tri];
            let dir = surf.direction(&loc, &surf.vtx2dir[surf.tri2vtx[i_tri][0]]);
            Candidate {
                loc,
                pos: surf.position(&loc),
                nrm,
                dirs: [dir, nrm.cross(&dir)],
                dists: [f64::INFINITY; 2],
            }
        })
        .collect()
}

fn hatch<RNG: rand::Rng>(surf: &Surface, prm: &Params, rng: &mut RNG) -> (Strokes, Vec<Candidate>) {
    let mut candidates = sample_candidates(surf, prm.num_candidate, rng);
    // the distances are computed only for the candidates close to the strokes
    let mut candidate_grid = HashGrid::new(2. * prm.spacing);
    for (i, c) in candidates.iter().enumerate() {
        candidate_grid.insert(&c.pos, i);
    }
    let mut strokes = Strokes {
        samples: vec![],
        stroke2idx: vec![0],
        grid: HashGrid::new(prm.spacing),
    };
    loop {
        let seed = itertools::iproduct!(0..candidates.len(), 0..2)
            .filter(|&(i, k)| candidates[i].dists[k] >= prm.spacing) // false for NaN
            .min_by(|&(i, k), &(j, l)| candidates[i].dists[k].total_cmp(&candidates[j].dists[l]));
        let Some((i_candidate, i_dir)) = seed else {
            break;
        };
        let candidate = &mut candidates[i_candidate];
        candidate.dists[i_dir] = f64::NAN;
        let dir = candidate.dirs[i_dir];
        let mut line = vec![Sample {
            pos: candidate.pos,
            dir,
            nrm: candidate.nrm,
            arclen: 0.,
        }];
        let loc = candidate.loc;
        trace_one_way(surf, &strokes, prm, loc, &dir.scale(-1.), -1., &mut line);
        line.reverse();
        trace_one_way(surf, &strokes, prm, loc, &dir, 1., &mut line);
        if line[line.len() - 1].arclen - line[0].arclen < prm.min_length {
            continue;
        }
        for s in line {
            for i in candidate_grid.neighbors(&s.pos) {
                let c = &mut candidates[i];
                let dist = c.pos.sub(&s.pos).norm();
                for k in 0..2 {
                    if dist < c.dists[k].min(2. * prm.spacing) && s.is_parallel(&c.dirs[k], &c.nrm)
                    {
                        c.dists[k] = dist;
                    }
                }
            }
            strokes.grid.insert(&s.pos, strokes.samples.len());
            strokes.samples.push(s);
        }
        strokes.stroke2idx.push(strokes.samples.len());
    }
    (strokes, candidates)
}

/// Put spheres on the singular triangles. Red for the positive index and blue for the negative
fn save_singularity_as_spheres(
    path: impl AsRef<std::path::Path>,
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f64; 3]],
    singular: &[(usize, i32)],
    radius: f64,
) -> anyhow::Result<()> {
    let sphere = del_msh_cpu::trimesh3_primitive::sphere_yup::<usize, f64>(radius, 8, 16);
    let (mut out_tri2vtx, mut out_vtx2xyz, mut out_vtx2rgb) = (vec![], vec![], vec![]);
    for &(i_tri, index4) in singular {
        let center = del_msh_cpu::trimesh3::to_tri3(tri2vtx, vtx2xyz, i_tri).cog();
        let xyz: Vec<_> = sphere.vtx2xyz.iter().map(|p| p.add(&center)).collect();
        del_msh_cpu::uniform_mesh::merge(&mut out_tri2vtx, &mut out_vtx2xyz, &sphere.tri2vtx, &xyz);
        let rgb = if index4 > 0 {
            [1., 0., 0.]
        } else {
            [0., 0., 1.]
        };
        out_vtx2rgb.resize(out_vtx2xyz.len(), rgb);
    }
    del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz_vtx2rgb(
        path,
        &out_tri2vtx,
        &out_vtx2xyz,
        &out_vtx2rgb,
    )
}

#[test]
fn test_bunny() -> anyhow::Result<()> {
    const SPACING: f64 = 0.02; // the size of the bunny is one
    let prm = Params {
        spacing: SPACING,
        spacing_stop: 0.7 * SPACING,
        step: 0.2 * SPACING,
        min_length: 2. * SPACING,
        num_candidate: 30000,
    };
    let (tri2vtx, vtx2xyz) = del_msh_cpu::io::wavefront_obj::load_tri_mesh::<_, usize, f64>(
        "../asset/bunny_1k.obj",
        Some(1.0),
    )?;
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let surf = Surface::new(tri2vtx, vtx2xyz, &mut rng);
    let (strokes, candidates) = hatch(&surf, &prm, &mut rng);
    let lines: Vec<&[Sample]> = strokes
        .stroke2idx
        .windows(2)
        .map(|w| &strokes.samples[w[0]..w[1]])
        .collect();
    // output
    let path_dir = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir)?;
    del_msh_cpu::io::wavefront_obj::save_tri2vtx_vtx2xyz(
        path_dir.join("cross_hatching__bunny__trimesh.obj"),
        &surf.tri2vtx,
        &surf.vtx2xyz,
    )?;
    let edge2vtx: Vec<[usize; 2]> = strokes
        .stroke2idx
        .windows(2)
        .flat_map(|w| (w[0] + 1..w[1]).map(|i| [i - 1, i]))
        .collect();
    let vtx2xyz: Vec<[f64; 3]> = strokes.samples.iter().map(|s| s.pos).collect();
    del_msh_cpu::io::wavefront_obj::save_edge2vtx_vtx2xyz(
        path_dir.join("cross_hatching__bunny__stroke.obj"),
        &edge2vtx,
        &vtx2xyz,
    )?;
    let singular =
        trimesh3_4rotsym::singular_triangles(&surf.tri2vtx, &surf.vtx2nrm, &surf.vtx2dir);
    save_singularity_as_spheres(
        path_dir.join("cross_hatching__bunny__singularity.obj"),
        &surf.tri2vtx,
        &surf.vtx2xyz,
        &singular,
        0.5 * SPACING,
    )?;

    // the strokes are on the surface
    for s in strokes.samples.iter().step_by(50) {
        let dist = surf
            .tri2vtx
            .iter()
            .map(|t| {
                let [p0, p1, p2] = t.map(|i_vtx| surf.vtx2xyz[i_vtx]);
                let (q, _, _) = del_geo_core::tri3::nearest_to_point3(&p0, &p1, &p2, &s.pos);
                q.sub(&s.pos).norm()
            })
            .fold(f64::INFINITY, f64::min);
        assert!(dist < 1.0e-6, "{dist}");
    }
    // the strokes are continuous
    for line in &lines {
        for s in line.windows(2) {
            assert!(s[0].pos.sub(&s[1].pos).norm() < prm.step * (1. + 1.0e-6));
        }
    }
    // parallel strokes are not too close
    for (i_line, line) in lines.iter().enumerate() {
        for s in line.iter().step_by(50) {
            for t in lines[..i_line].iter().copied().flatten() {
                assert!(
                    s.pos.sub(&t.pos).norm() >= prm.spacing_stop || !t.is_parallel(&s.dir, &s.nrm)
                );
            }
        }
    }
    // the surface is covered by the strokes in the two directions
    let num_covered = candidates
        .iter()
        .flat_map(|c| c.dists)
        .filter(|&d| d < prm.spacing)
        .count();
    let ratio_covered = num_covered as f64 / (2 * candidates.len()) as f64;
    // average distance between the parallel strokes
    let length: f64 = lines
        .iter()
        .map(|l| l[l.len() - 1].arclen - l[0].arclen)
        .sum();
    let area = del_msh_cpu::trimesh3::area(&surf.tri2vtx, &surf.vtx2xyz);
    let spacing = 2. * area / length;
    println!(
        "{} strokes, {} points, covered {ratio_covered:.4}, average spacing {:.3} of the target",
        lines.len(),
        strokes.samples.len(),
        spacing / prm.spacing
    );
    assert!(ratio_covered > 0.95);
    assert!((0.8..1.3).contains(&(spacing / prm.spacing)));
    Ok(())
}
