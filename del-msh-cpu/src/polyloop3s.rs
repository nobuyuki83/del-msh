//! methods for multiple 3D poly loops
//!
//! The loops are stored in `(polyloop2vtx, vtx2xyz)`, where the vertices of the `i`-th loop are
//! `polyloop2vtx[i]..polyloop2vtx[i + 1]`. The last vertex of each loop is connected to its first
//! vertex, hence the first vertex is not duplicated at the end.

use num_traits::{AsPrimitive, FloatConst};

/// edges of all the loops, including the ones closing each loop
pub fn edge2vtx(polyloop2vtx: &[usize]) -> Vec<[usize; 2]> {
    polyloop2vtx
        .windows(2)
        .flat_map(|w| {
            let (i0, i1) = (w[0], w[1]);
            (i0..i1).map(move |i| [i, if i + 1 == i1 { i0 } else { i + 1 }])
        })
        .collect()
}

/// Yarn center lines of a cylindrical plain-knit (stockinette) fabric.
///
/// Each row is a closed loop around the y-axis. The flat fabric made by
/// [`crate::polyline3s::plain_knit`] is wrapped around the cylinder of the radius `num_loop`,
/// whose circumference `2 * PI * num_loop` is the width of the flat fabric. The front side (+z)
/// of the flat fabric faces the outside of the cylinder.
///
/// Reference: Keenan Crane, "A Simple Parametric Model of Plain-Knit Yarns", 2023
/// <https://github.com/keenancrane/plain-knit-yarn>
///
/// * `num_row` - number of rows in the wale direction (y-axis)
/// * `num_loop` - number of loops in each row, which is also the radius of the cylinder.
///   The yarn is compressed at the inside of the cylinder if this is small.
/// * `num_seg_per_loop` - number of line segments in each loop
/// * `row_offset` - spacing of the rows (`h + 0.5` in the reference)
/// * `roundness` - loop roundness `a` (`1.5` in the reference)
/// * `height` - loop height `h`, the amplitude in the y-direction (`4` in the reference)
/// * `depth` - loop depth `d`, the amplitude in the radial direction (`1` in the reference)
///
/// Returns `(polyloop2vtx, vtx2xyz)`. Each row has `num_loop * num_seg_per_loop` vertices.
pub fn plain_knit_cylinder<T>(
    num_row: usize,
    num_loop: usize,
    num_seg_per_loop: usize,
    row_offset: T,
    roundness: T,
    height: T,
    depth: T,
) -> (Vec<usize>, Vec<[T; 3]>)
where
    T: num_traits::Float + FloatConst + 'static,
    usize: AsPrimitive<T>,
{
    let radius: T = num_loop.as_();
    assert!(
        radius > depth.abs(),
        "`num_loop` must be larger than `depth`"
    );
    let (polyline2vtx, vtx2xyz_flat) = crate::polyline3s::plain_knit(
        num_row,
        num_loop,
        num_seg_per_loop,
        row_offset,
        roundness,
        height,
        depth,
    );
    let num_vtx_per_row = num_loop * num_seg_per_loop;
    let polyloop2vtx = (0..=num_row).map(|i_row| i_row * num_vtx_per_row).collect();
    let vtx2xyz = polyline2vtx
        .windows(2)
        // the last vertex of the flat row coincides with the first one on the cylinder
        .flat_map(|w| &vtx2xyz_flat[w[0]..w[1] - 1])
        .map(|&[x, y, z]| {
            let (s, c) = (x / radius).sin_cos();
            [(radius + z) * s, y, (radius + z) * c]
        })
        .collect();
    (polyloop2vtx, vtx2xyz)
}

/// Builds a closed tube with 12 vertices per cross-section around each loop.
/// Returns `(tri2node, node2xyz)`. The topology depends only on `polyloop2vtx`.
pub fn tube_mesh(
    polyloop2vtx: &[usize],
    vtx2xyz: &[[f64; 3]],
    radius: f64,
) -> (Vec<[usize; 3]>, Vec<[f64; 3]>) {
    use del_geo_core::vec3::Vec3;
    const NUM_CIRCUM: usize = 12;
    let mut tri2node = vec![];
    let mut node2xyz = vec![];
    for w in polyloop2vtx.windows(2) {
        let vtx2xyz = &vtx2xyz[w[0]..w[1]];
        let num_vtx = vtx2xyz.len();
        let vtx2framex = crate::polyloop3::smooth_frame(vtx2xyz);
        for (i_vtx, framex) in vtx2framex.iter().enumerate() {
            let framez = crate::polyloop3::framez(vtx2xyz, i_vtx);
            let framey = framez.cross(framex).normalize();
            let framex = framey.cross(&framez);
            for i in 0..NUM_CIRCUM {
                let theta = std::f64::consts::TAU * i as f64 / NUM_CIRCUM as f64;
                let d = framex.scale(theta.cos()).add(&framey.scale(theta.sin()));
                node2xyz.push(vtx2xyz[i_vtx].add(&d.scale(radius)));
                let node =
                    |i_vtx: usize, i: usize| (w[0] + i_vtx % num_vtx) * NUM_CIRCUM + i % NUM_CIRCUM;
                let (n0, n1) = (node(i_vtx, i), node(i_vtx, i + 1));
                let (n2, n3) = (node(i_vtx + 1, i + 1), node(i_vtx + 1, i));
                tri2node.extend([[n0, n1, n2], [n0, n2, n3]]);
            }
        }
    }
    (tri2node, node2xyz)
}

#[test]
fn test_edge2vtx() {
    assert_eq!(
        edge2vtx(&[0, 3, 7]),
        [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 6], [6, 3]]
    );
}

#[test]
fn test_plain_knit_cylinder() -> anyhow::Result<()> {
    use del_geo_core::vec3::Vec3;
    let path_dir = std::path::Path::new("../target/out_del_msh_cpu");
    std::fs::create_dir_all(path_dir)?;
    //
    let (num_row, num_loop, num_seg) = (6, 16, 32);
    let (row_offset, a, h, d) = (4.5f64, 1.5, 4.0, 1.0);
    let (polyloop2vtx, vtx2xyz) =
        plain_knit_cylinder(num_row, num_loop, num_seg, row_offset, a, h, d);
    let edge2vtx = edge2vtx(&polyloop2vtx);
    crate::io::wavefront_obj::save_edge2vtx_vtx2xyz(
        path_dir.join("polyloop3s__plain_knit_cylinder.obj"),
        &edge2vtx,
        &vtx2xyz,
    )?;
    let num_vtx_per_row = num_loop * num_seg;
    assert_eq!(polyloop2vtx.len(), num_row + 1);
    assert_eq!(polyloop2vtx[num_row], vtx2xyz.len());
    assert_eq!(vtx2xyz.len(), num_row * num_vtx_per_row);
    assert_eq!(edge2vtx.len(), vtx2xyz.len());
    //
    let edge2length: Vec<f64> = edge2vtx
        .iter()
        .map(|&[i0, i1]| vtx2xyz[i1].sub(&vtx2xyz[i0]).norm())
        .collect();
    let (s, c) = (2.0 * std::f64::consts::PI / num_loop as f64).sin_cos();
    for &i_vtx0 in &polyloop2vtx[..num_row] {
        for i in 0..num_vtx_per_row {
            // symmetric under the rotation by one loop, including across the seam
            let i0 = i_vtx0 + i;
            let i1 = i_vtx0 + (i + num_seg) % num_vtx_per_row;
            let [x, y, z] = vtx2xyz[i0];
            let p = [c * x + s * z, y, c * z - s * x];
            assert!(p.sub(&vtx2xyz[i1]).norm() < 1.0e-10);
            assert!((edge2length[i0] - edge2length[i1]).abs() < 1.0e-10);
        }
    }
    // clearance of the yarn, whose radius is 0.5 in the reference
    let min_dist = |is_target: &dyn Fn(usize, usize) -> bool| {
        let mut min_dist = f64::MAX;
        // one loop is enough for the first row because of the symmetry
        for i in 0..num_seg {
            for j in 0..2 * num_vtx_per_row {
                if !is_target(i, j) {
                    continue;
                }
                let ([i0, i1], [j0, j1]) = (edge2vtx[i], edge2vtx[j]);
                let [sqdist, _, _] = del_geo_core::edge3::nearest_to_edge3_accurate(
                    &vtx2xyz[i0],
                    &vtx2xyz[i1],
                    &vtx2xyz[j0],
                    &vtx2xyz[j1],
                );
                min_dist = min_dist.min(sqdist.sqrt());
            }
        }
        min_dist
    };
    let dist_adjacent_row = min_dist(&|_, j| j >= num_vtx_per_row);
    // exclude the segments close to each other along the yarn
    let dist_same_row = min_dist(&|i, j| {
        let k = i.abs_diff(j);
        j < num_vtx_per_row && k.min(num_vtx_per_row - k) >= num_seg / 4
    });
    println!("minimum distance: {dist_adjacent_row} (adjacent row), {dist_same_row} (same row)");
    assert!(dist_adjacent_row > 1.0);
    assert!(dist_same_row > 1.0);
    Ok(())
}
