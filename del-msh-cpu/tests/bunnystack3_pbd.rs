//! Elastic Stanford bunnies (tetrahedral meshes) are dropped in a spherical container and stack
//! with friction. This is the version of `bunnystack3_fem.rs` solved by Position Based Dynamics
//! ([`del_msh_cpu::tetmesh_pbd`]). The CUDA version is `del-msh-cuda/tests/bunnystack3_pbd.rs`.

mod bunnystack3_scene;
#[path = "bunnystack3_pbd/problem.rs"]
mod problem;

use del_msh_cpu::tetmesh_pbd::{Pairs, Step};

/// The energy decreases in every iteration even for large deformation, and the iteration converges to
/// the solution of the backward Euler method
#[test]
fn test_convergence() -> anyhow::Result<()> {
    use rand::{RngExt, SeedableRng};
    let (mesh, mut params, vtx2trg) = problem::problem(6)?;
    params.dt = 0.005;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
    // large enough to invert tetrahedra
    let vtx2xyz_ini: Vec<_> = vtx2trg
        .iter()
        .map(|p| p.map(|v| v + rng.random_range(-0.03..0.03)))
        .collect();
    assert!(problem::min_volume_ratio(&mesh, &vtx2xyz_ini) < 0.);
    let pairs = Pairs::default();
    for omega in [1.0, 1.5, 1.9] {
        params.omega = omega;
        let step = Step::new(&mesh, &params, &vtx2xyz_ini, &vtx2trg, &pairs)?;
        let mut vtx2xyz = vtx2xyz_ini.clone();
        let mut energy = step.energy_without_contact(&vtx2xyz);
        let residual_ini = step.residual(&vtx2xyz);
        for _iter in 0..200 {
            step.iterate(&mut vtx2xyz);
            let energy_new = step.energy_without_contact(&vtx2xyz);
            assert!(energy_new <= energy * (1. + 1.0e-10) + 1.0e-12);
            energy = energy_new;
        }
        let ratio = step.residual(&vtx2xyz) / residual_ini;
        println!("omega: {omega}, residual ratio: {ratio}");
        assert!(ratio < 1.0e-6);
    }
    Ok(())
}

/// Drop bunnies with various orientations in a spherical container until they almost come to rest.
///
/// Run with `cargo test --release -p del-msh-cpu --test bunnystack3_pbd`
#[test]
#[cfg_attr(debug_assertions, ignore = "it is slow without optimization")]
fn test_stack() -> anyhow::Result<()> {
    let (mesh, params, vtx2xyz_ini) = problem::problem(6)?;
    let mut vtx2xyz = vtx2xyz_ini.clone();
    let mut vtx2velo = vec![[0.; 3]; vtx2xyz.len()];
    let (mut max_pair, mut max_color) = (0, 0);
    problem::simulate(
        &mesh,
        &params,
        &vtx2xyz_ini,
        "../target/out_del_msh_cpu/bunnystack3_pbd__stack",
        |num_step| {
            for _i_step in 0..num_step {
                let (num_pair, num_color) = mesh.step(&params, &mut vtx2xyz, &mut vtx2velo)?;
                max_pair = max_pair.max(num_pair);
                max_color = max_color.max(num_color);
            }
            Ok((vtx2xyz.clone(), vtx2velo.clone()))
        },
    )?;
    println!("maximum number of contact pairs: {max_pair}, colors: {max_color}");
    Ok(())
}
