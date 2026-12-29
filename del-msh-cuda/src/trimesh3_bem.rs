use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

const MODULE: &str = "del_msh::trimesh3_bem";

/// floats per BVH node (see `NUM_MOMENT` in trimesh3_bem.cu)
const NUM_MOMENT: usize = 17;

/// CUDA version of `del_msh_cpu::trimesh3_bem::eval_kelvinlet_bruteforce`
#[allow(clippy::too_many_arguments)]
pub fn eval_kelvinlet_bruteforce(
    stream: cu::CUstream,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    vtx2rhs: &CuVec<[f32; 3]>,
    wtx2xyz: &CuVec<[f32; 3]>,
    wtx2lhs: &CuVecMut<[f32; 3]>,
    mu: f32,
    nu: f32,
) -> Result<(), String> {
    assert_eq!(vtx2xyz.n, vtx2rhs.n);
    assert_eq!(wtx2xyz.n, wtx2lhs.n);
    launch(
        stream,
        MODULE,
        "eval_kelvinlet_bruteforce",
        wtx2xyz.n,
        |b| {
            b.arg_u32(tri2vtx.n as u32);
            b.arg_dptr(tri2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(vtx2rhs.dptr);
            b.arg_u32(wtx2xyz.n as u32);
            b.arg_dptr(wtx2xyz.dptr);
            b.arg_dptr(wtx2lhs.dptr);
            b.arg_f32(mu);
            b.arg_f32(nu);
        },
    )
}

/// CUDA version of `del_msh_cpu::trimesh3_bem::eval_kelvinlet_barnes_hut`
#[allow(clippy::too_many_arguments)]
pub fn eval_kelvinlet_barnes_hut(
    stream: cu::CUstream,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    vtx2rhs: &CuVec<[f32; 3]>,
    wtx2xyz: &CuVec<[f32; 3]>,
    wtx2lhs: &CuVecMut<[f32; 3]>,
    mu: f32,
    nu: f32,
    node2tri_btree: &CuVec<[u32; 3]>,
    theta: f32,
) -> Result<(), String> {
    let num_node = node2tri_btree.n;
    assert_eq!(vtx2xyz.n, vtx2rhs.n);
    assert_eq!(wtx2xyz.n, wtx2lhs.n);
    assert_eq!(num_node + 1, tri2vtx.n * 2);
    let node2moment = CuVecMut::<f32>::alloc_zeros(num_node * NUM_MOMENT, stream)?;
    let node2flag = CuVecMut::<u32>::alloc_zeros(num_node, stream)?;
    launch(stream, MODULE, "kelvinlet_moments", num_node, |b| {
        b.arg_u32(num_node as u32);
        b.arg_dptr(node2tri_btree.dptr);
        b.arg_dptr(tri2vtx.dptr);
        b.arg_dptr(vtx2xyz.dptr);
        b.arg_dptr(vtx2rhs.dptr);
        b.arg_dptr(node2moment.dptr);
        b.arg_dptr(node2flag.dptr);
    })?;
    launch(
        stream,
        MODULE,
        "eval_kelvinlet_barnes_hut",
        wtx2xyz.n,
        |b| {
            b.arg_dptr(tri2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(vtx2rhs.dptr);
            b.arg_u32(wtx2xyz.n as u32);
            b.arg_dptr(wtx2xyz.dptr);
            b.arg_dptr(wtx2lhs.dptr);
            b.arg_f32(mu);
            b.arg_f32(nu);
            b.arg_dptr(node2tri_btree.dptr);
            b.arg_dptr(node2moment.dptr);
            b.arg_f32(theta);
        },
    )
}

#[test]
fn test_eval_kelvinlet() {
    use crate::test_util::*;
    let s = Scene::new();
    let vtx2rhs = random3(s.vtx2xyz.len(), 0);
    let wtx2xyz = random3(100, 1);
    let (mu, nu, theta) = (1.3, 0.3, 0.5);
    let tri2vtx: Vec<[usize; 3]> = s.tri2vtx.iter().map(|t| t.map(|i| i as usize)).collect();
    let mut bruteforce = vec![[0f32; 3]; wtx2xyz.len()];
    del_msh_cpu::trimesh3_bem::eval_kelvinlet_bruteforce(
        &tri2vtx,
        &s.vtx2xyz,
        &vtx2rhs,
        &wtx2xyz,
        &mut bruteforce,
        mu,
        nu,
    );
    let mut barnes_hut = vec![[0f32; 3]; wtx2xyz.len()];
    del_msh_cpu::trimesh3_bem::eval_kelvinlet_barnes_hut(
        &tri2vtx,
        &s.vtx2xyz,
        &vtx2rhs,
        &wtx2xyz,
        &mut barnes_hut,
        mu,
        nu,
        &s.node2tri_btree,
        theta,
    );
    with_stream(|stream| {
        let (tri2vtx, vtx2xyz) = (gpu(&s.tri2vtx), gpu(&s.vtx2xyz));
        let (vtx2rhs, wtx2xyz) = (gpu(&vtx2rhs), gpu(&wtx2xyz));
        let wtx2lhs = CuVecMut::alloc_zeros(wtx2xyz.n, stream).unwrap();
        eval_kelvinlet_bruteforce(
            stream, &tri2vtx, &vtx2xyz, &vtx2rhs, &wtx2xyz, &wtx2lhs, mu, nu,
        )
        .unwrap();
        assert_close(
            cpu(&wtx2lhs).as_flattened(),
            bruteforce.as_flattened(),
            1.0e-3,
        );
        let wtx2lhs = CuVecMut::alloc_zeros(wtx2xyz.n, stream).unwrap();
        eval_kelvinlet_barnes_hut(
            stream,
            &tri2vtx,
            &vtx2xyz,
            &vtx2rhs,
            &wtx2xyz,
            &wtx2lhs,
            mu,
            nu,
            &gpu(&s.node2tri_btree),
            theta,
        )
        .unwrap();
        assert_close(
            cpu(&wtx2lhs).as_flattened(),
            barnes_hut.as_flattened(),
            1.0e-3,
        );
    });
}
