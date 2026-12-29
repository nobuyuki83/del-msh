//! Setting and checks of `bunnystack3_pbd.rs` specific to Position Based Dynamics.
//! This is a separate file because it is shared by the CPU version and the CUDA version.

use crate::bunnystack3_scene::{self as scene, CONTAINER, DENSITY, FRICTION, GRAVITY};
use del_geo_core::mat3_col_major::Mat3ColMajor;
use del_geo_core::vec3::Vec3;
use del_msh_cpu::tetmesh_pbd::{Mesh, Params};

/// * `ndiv` - resolution of the lattice to make the tetrahedral mesh of a bunny
///
/// # Return
/// bunnies, parameters, and the initial positions
pub fn problem(ndiv: usize) -> anyhow::Result<(Mesh, Params, Vec<[f64; 3]>)> {
    let (tet2vtx, vtx2xyz) = scene::bunny_tet_mesh(ndiv)?;
    let transforms = scene::transforms();
    let mut bunnies2tet2vtx = vec![];
    let mut bunnies2vtx2xyz = vec![];
    for (i_bunny, (rot, trans)) in transforms.iter().enumerate() {
        let offset = i_bunny * vtx2xyz.len();
        bunnies2tet2vtx.extend(tet2vtx.iter().map(|t| t.map(|i_vtx| i_vtx + offset)));
        bunnies2vtx2xyz.extend(vtx2xyz.iter().map(|p| rot.mult_vec(p).add(trans)));
    }
    let mesh = Mesh::new(bunnies2tet2vtx, &bunnies2vtx2xyz, DENSITY)?;
    // a bunny is a single connected mesh
    assert_eq!(*mesh.vtx2body.iter().max().unwrap(), transforms.len() - 1);
    let (young, poisson) = (1.0e5, 0.3);
    let params = Params {
        // This time step is small because the normal of the contact is fixed in a time step.
        // The bunnies intersect if this is 0.005
        dt: 0.002,
        gravity: [0., 0., -GRAVITY],
        lambda: young * poisson / ((1. + poisson) * (1. - 2. * poisson)),
        myu: young / (2. * (1. + poisson)),
        thickness: 0.01,
        stiff_contact: 2.0e5,
        friction: FRICTION,
        eps_velocity: 1.0e-2,
        container_center: CONTAINER.center,
        container_rad: CONTAINER.rad,
        num_iter: 10,
        omega: 1.5,
    };
    Ok((mesh, params, bunnies2vtx2xyz))
}

/// smallest ratio of the volume of a tetrahedron to the undeformed one
pub fn min_volume_ratio(mesh: &Mesh, vtx2xyz: &[[f64; 3]]) -> f64 {
    (0..mesh.tet2vtx.len())
        .map(|i_tet| mesh.deformation_gradient(i_tet, vtx2xyz).determinant())
        .fold(f64::MAX, f64::min)
}

/// Simulate until the bunnies almost come to rest, and check the result.
/// The bunnies must not intersect with each other during the motion.
///
/// * `path_stem` - path of the output files without the extension
/// * `advance` - function to compute the positions and the velocities after the number of time steps
pub fn simulate(
    mesh: &Mesh,
    params: &Params,
    vtx2xyz_ini: &[[f64; 3]],
    path_stem: &str,
    mut advance: impl FnMut(usize) -> anyhow::Result<(Vec<[f64; 3]>, Vec<[f64; 3]>)>,
) -> anyhow::Result<()> {
    let (num_frame, num_step_per_frame) = (300, 5);
    let mut recorder = scene::Recorder::new(
        path_stem,
        &CONTAINER,
        mesh.tri2vtx.clone(),
        mesh.vtx2body.clone(),
        vtx2xyz_ini,
    )?;
    let num_bunny = mesh.vtx2body.iter().max().unwrap() + 1;
    let mass = mesh.vtx2mass.iter().sum::<f64>();
    let weight = mass * GRAVITY;
    // force from the container to each bunny averaged over the last steps
    let num_average = 50;
    let mut bunny2support = vec![[0.; 3]; num_bunny];
    let mut volume_ratio = 1.;
    let mut min_ratio = f64::MAX;
    let mut speed_rms = 0.;
    let mut time_solve = std::time::Duration::ZERO;
    for i_frame in 0..num_frame {
        let time_start = std::time::Instant::now();
        let (vtx2xyz, vtx2velo) = advance(num_step_per_frame)?;
        time_solve += time_start.elapsed();
        recorder.write_frame(&vtx2xyz)?;
        volume_ratio = min_volume_ratio(mesh, &vtx2xyz);
        min_ratio = min_ratio.min(volume_ratio);
        speed_rms = std::iter::zip(&vtx2velo, &mesh.vtx2mass)
            .map(|(v, m)| m * v.squared_norm() / mass)
            .sum::<f64>()
            .sqrt();
        if i_frame + num_average >= num_frame {
            for &[i_vtx] in &mesh.vtxsurf2vtx {
                let (depth, normal) = params.container_depth(&vtx2xyz[i_vtx]);
                let force = -params.stiff_contact * depth.max(0.) / num_average as f64;
                bunny2support[mesh.vtx2body[i_vtx]].add_in_place(&normal.scale(force));
            }
        }
    }
    recorder.finish()?;
    println!("time for a frame: {:.1?}", time_solve / num_frame as u32);

    // The elastic energy is finite for inverted tetrahedra. A few of them can be inverted at the
    // collision, but they recover
    println!("minimum volume ratio of a tetrahedron: {min_ratio}, at the end: {volume_ratio}");
    assert!(volume_ratio > 0.1);
    scene::assert_at_rest(speed_rms);
    // The container supports the weight. A part of the weight is supported by the friction
    let force = bunny2support.iter().fold([0.; 3], |sum, f| sum.add(f));
    println!("weight: {weight}, normal force from the container: {force:?}");
    assert!((force[2] / weight - 1.).abs() < 0.1);
    let body2support: Vec<_> = bunny2support
        .iter()
        .map(|f| f[2] * num_bunny as f64 / weight)
        .collect();
    scene::assert_stacked(&body2support);
    Ok(())
}
