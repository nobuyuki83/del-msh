//! CUDA version of `del-msh-cpu/tests/bunnystack3_pbd.rs`

#[path = "../../del-msh-cpu/tests/bunnystack3_scene/mod.rs"]
mod bunnystack3_scene;
#[path = "../../del-msh-cpu/tests/bunnystack3_pbd/problem.rs"]
mod problem;

use del_msh_cpu::tetmesh_pbd as pbd_cpu;
use del_msh_cuda::del_cudarc::{self, cu, cuda_check, CuVec, CuVecMut};
use del_msh_cuda::tetmesh_pbd as pbd_cuda;
use std::collections::BTreeMap;

fn with_stream(f: impl FnOnce(cu::CUstream) -> anyhow::Result<()>) -> anyhow::Result<()> {
    del_cudarc::init_cuda_and_make_context(0).map_err(anyhow::Error::msg)?;
    let stream = del_cudarc::create_stream_in_current_context().map_err(anyhow::Error::msg)?;
    let result = f(stream);
    cuda_check!(cu::cuStreamDestroy_v2(stream)).map_err(anyhow::Error::msg)?;
    result
}

fn gpu(vtx2xyz: &[[f64; 3]]) -> CuVecMut<[f32; 3]> {
    let vtx2xyz: Vec<_> = vtx2xyz.iter().map(|p| p.map(|v| v as f32)).collect();
    CuVecMut::from_slice(&vtx2xyz).unwrap()
}

fn cpu(vtx2xyz: &CuVec<[f32; 3]>) -> Vec<[f64; 3]> {
    let vtx2xyz = vtx2xyz.copy_to_host().unwrap();
    vtx2xyz.iter().map(|p| p.map(|v| v as f64)).collect()
}

fn max_diff<const N: usize>(a: &[[f64; N]], b: &[[f64; N]]) -> f64 {
    assert_eq!(a.len(), b.len());
    std::iter::zip(a.as_flattened(), b.as_flattened())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max)
}

/// Compare the contact detection, the coloring and the iterations with the CPU version for the
/// states in the middle of the simulation
#[test]
fn test_compare_with_cpu() -> anyhow::Result<()> {
    let (mesh, params, mut vtx2xyz) = problem::problem(6)?;
    let mut vtx2velo = vec![[0.; 3]; vtx2xyz.len()];
    with_stream(|stream| {
        let d_mesh = pbd_cuda::Mesh::new(&mesh).unwrap();
        let d_params = pbd_cuda::Params::new(&params).unwrap();
        let mut num_pair_max = 0;
        // the bunnies fall on the container around 0.3 seconds
        for i_step in 0..250 {
            mesh.step(&params, &mut vtx2xyz, &mut vtx2velo)?;
            if i_step % 50 != 49 {
                continue;
            }
            let vtx2trg: Vec<[f64; 3]> = std::iter::zip(&vtx2xyz, &vtx2velo)
                .map(|(p, v)| {
                    std::array::from_fn(|i| {
                        p[i] + (v[i] + params.gravity[i] * params.dt) * params.dt
                    })
                })
                .collect();
            let pairs = mesh.find_pairs(&vtx2xyz, &vtx2trg, 2. * params.thickness);
            let (d_start, d_trg) = (gpu(&vtx2xyz), gpu(&vtx2trg));
            // the bounding box does not change the pairs
            let aabb = [-1., -1., -1., 1., 1., 1.];
            let transform = del_geo_core::mat4_col_major::from_aabb3_fit_into_unit(&aabb);
            let d_pairs = d_mesh
                .find_pairs(
                    stream,
                    &d_start,
                    &d_trg,
                    2. * params.thickness as f32,
                    &CuVec::from_slice(&transform).unwrap(),
                )
                .unwrap();
            // the order of the pairs is different
            let pair2vtx = d_pairs.pair2vtx.copy_to_host().unwrap();
            let pair2coeff = d_pairs.pair2coeff.copy_to_host().unwrap();
            let pair2normal = d_pairs.pair2normal.copy_to_host().unwrap();
            let map: BTreeMap<[usize; 4], usize> = pair2vtx
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .map(|(i_pair, node2vtx)| (node2vtx.map(|i| i as usize), i_pair))
                .collect();
            assert_eq!(map.len(), pair2coeff.len());
            assert_eq!(map.len(), pairs.pair2vtx.len());
            for (i_pair, node2vtx) in pairs.pair2vtx.iter().enumerate() {
                let j_pair = map[node2vtx];
                let coeff = pair2coeff[j_pair].map(|v| v as f64);
                let normal = pair2normal[j_pair].map(|v| v as f64);
                assert!(max_diff(&[coeff], &[pairs.pair2coeff[i_pair]]) < 1.0e-2);
                assert!(max_diff(&[normal], &[pairs.pair2normal[i_pair]]) < 1.0e-3);
            }
            num_pair_max = num_pair_max.max(map.len());
            // iterations with the pairs of the CPU version
            let step = pbd_cpu::Step::new(&mesh, &params, &vtx2xyz, &vtx2trg, &pairs)?;
            let d_step =
                pbd_cuda::Step::new(stream, &d_mesh, &d_params, &d_start, &d_trg, &d_pairs)
                    .unwrap();
            assert_eq!(d_step.color2jdx, step.color2jdx);
            assert_eq!(d_step.jdx2vtx.copy_to_host().unwrap(), step.jdx2vtx);
            let mut vtx2xyz1 = vtx2trg.clone();
            let d_vtx2xyz1 = gpu(&vtx2trg);
            for num_iter in [1, 9] {
                (0..num_iter).for_each(|_| step.iterate(&mut vtx2xyz1));
                d_step.iterate(stream, &d_vtx2xyz1, num_iter).unwrap();
                let diff = max_diff(&cpu(&d_vtx2xyz1), &vtx2xyz1);
                let change = max_diff(&vtx2xyz1, &vtx2trg);
                println!(
                    "step {i_step}: {} pairs, {num_iter} iterations, change {change:.1e}, difference {diff:.1e}",
                    map.len()
                );
                assert!(diff < 1.0e-5);
            }
        }
        assert!(num_pair_max > 1000);
        Ok(())
    })
}

/// Drop bunnies with various orientations in a spherical container until they almost come to rest.
///
/// Run with `cargo test --release --features cuda --test bunnystack3_pbd` in the directory `del-msh-cuda`
#[test]
fn test_stack() -> anyhow::Result<()> {
    let ndiv = std::env::var("NDIV").map_or(6, |v| v.parse().unwrap());
    let (mesh, params, vtx2xyz_ini) = problem::problem(ndiv)?;
    with_stream(|stream| {
        let d_mesh = pbd_cuda::Mesh::new(&mesh).unwrap();
        let d_params = pbd_cuda::Params::new(&params).unwrap();
        let vtx2xyz = gpu(&vtx2xyz_ini);
        let vtx2velo = gpu(&vec![[0.; 3]; vtx2xyz_ini.len()]);
        let (mut max_pair, mut max_color) = (0, 0);
        problem::simulate(
            &mesh,
            &params,
            &vtx2xyz_ini,
            "../target/out_del_msh_cuda/bunnystack3_pbd__stack",
            |num_step| {
                for _i_step in 0..num_step {
                    let (num_pair, num_color) = d_mesh
                        .step(stream, &d_params, &vtx2xyz, &vtx2velo)
                        .map_err(anyhow::Error::msg)?;
                    max_pair = max_pair.max(num_pair);
                    max_color = max_color.max(num_color);
                }
                Ok((cpu(&vtx2xyz), cpu(&vtx2velo)))
            },
        )?;
        println!("maximum number of contact pairs: {max_pair}, colors: {max_color}");
        Ok(())
    })
}
