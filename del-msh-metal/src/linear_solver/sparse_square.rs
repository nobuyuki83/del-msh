//! Block sparse matrix. This is the counterpart of `del_msh_cpu::linear_solver::sparse_square`
//!
//! * `NDIMVAL` - number of the degrees of freedom of a vertex. This should be 2 or 3
//! * `BLKSIZE` - `NDIMVAL * NDIMVAL`
//! * `row2idx_offset`, `idx2col`, `idx2val` - off-diagonal blocks (column-major)
//! * `row2val` - diagonal blocks (column-major)

use crate::{kernels::LINEAR_SOLVER_SPARSE_SQUARE as MODULE, MtlVec, MtlVecMut, Queue};
use del_objc2_metal::{run, to_u32, Stream};

/// Blocks of the element matrices that are added to each block of a sparse matrix.
/// See `del_msh_cpu::linear_solver::sparse_square::MergeMap`, which makes the values
pub struct MergeMap {
    pub idx2jdx_offset: MtlVec<u32>,
    pub jdx2eblk: MtlVec<u32>,
    pub row2kdx_offset: MtlVec<u32>,
    pub kdx2eblk: MtlVec<u32>,
}

/// names of the kernels that depend on the size of the blocks
struct Kernels {
    merge: &'static str,
    add_diagonal: &'static str,
    set_fixed: &'static str,
}

const KERNELS_2: Kernels = Kernels {
    merge: "merge_2",
    add_diagonal: "add_diagonal_2",
    set_fixed: "set_fixed_2",
};

const KERNELS_3: Kernels = Kernels {
    merge: "merge_3",
    add_diagonal: "add_diagonal_3",
    set_fixed: "set_fixed_3",
};

fn kernels(blksize: usize) -> Result<&'static Kernels, String> {
    match blksize {
        4 => Ok(&KERNELS_2),
        9 => Ok(&KERNELS_3),
        _ => Err(format!("the block size {blksize} is not supported")),
    }
}

pub(crate) fn check_size(arrays: &[(&str, usize, usize)]) -> Result<(), String> {
    for (name, n, expected) in arrays {
        if n != expected {
            return Err(format!("the size of `{name}` is {n}, not {expected}"));
        }
    }
    Ok(())
}

/// set zero to all the values
pub fn set_zero<const BLKSIZE: usize>(
    queue: &Queue,
    idx2val: &MtlVecMut<[f32; BLKSIZE]>,
    row2val: &MtlVecMut<[f32; BLKSIZE]>,
) -> Result<(), String> {
    to_u32(idx2val.n * BLKSIZE)?;
    to_u32(row2val.n * BLKSIZE)?;
    run(queue, |l| {
        for blk2val in [idx2val, row2val] {
            l.launch(&MODULE, "set_zero", blk2val.n * BLKSIZE, |b| {
                b.arg_vec(blk2val)
            })?;
        }
        Ok(())
    })
}

/// Add the element matrices to the sparse matrix
///
/// * `eblk2val` - blocks of the element matrices `elem2emat[i_elem][i_node][j_node]` (column-major)
pub fn merge<const BLKSIZE: usize>(
    queue: &Queue,
    map: &MergeMap,
    eblk2val: &MtlVec<[f32; BLKSIZE]>,
    idx2val: &MtlVecMut<[f32; BLKSIZE]>,
    row2val: &MtlVecMut<[f32; BLKSIZE]>,
) -> Result<(), String> {
    run(queue, |l| launch_merge(l, map, eblk2val, idx2val, row2val))
}

/// Same as [`merge`] without waiting for the GPU
pub(crate) fn launch_merge<const BLKSIZE: usize>(
    l: &mut Stream,
    map: &MergeMap,
    eblk2val: &MtlVec<[f32; BLKSIZE]>,
    idx2val: &MtlVecMut<[f32; BLKSIZE]>,
    row2val: &MtlVecMut<[f32; BLKSIZE]>,
) -> Result<(), String> {
    let kernel = kernels(BLKSIZE)?.merge;
    // all the blocks of the element matrices are merged
    check_size(&[
        ("idx2jdx_offset", map.idx2jdx_offset.n, idx2val.n + 1),
        ("row2kdx_offset", map.row2kdx_offset.n, row2val.n + 1),
        ("eblk2val", eblk2val.n, map.jdx2eblk.n + map.kdx2eblk.n),
    ])?;
    // the kernel computes the index of the columns of the blocks in uint32
    for n in [eblk2val.n, idx2val.n, row2val.n] {
        to_u32(n * BLKSIZE)?;
    }
    for (blk2jdx_offset, jdx2eblk, blk2val) in [
        (&map.idx2jdx_offset, &map.jdx2eblk, idx2val),
        (&map.row2kdx_offset, &map.kdx2eblk, row2val),
    ] {
        l.launch(&MODULE, kernel, blk2val.n, |b| {
            b.arg_vec(blk2jdx_offset);
            b.arg_vec(jdx2eblk);
            b.arg_vec(eblk2val);
            b.arg_vec(blk2val);
        })?;
    }
    Ok(())
}

/// Add `scale * row2coeff[i_row]` to the diagonal components (e.g., the lumped mass for the inertia)
pub fn add_diagonal<const BLKSIZE: usize>(
    queue: &Queue,
    scale: f32,
    row2coeff: &MtlVec<f32>,
    row2val: &MtlVecMut<[f32; BLKSIZE]>,
) -> Result<(), String> {
    let kernel = kernels(BLKSIZE)?.add_diagonal;
    check_size(&[("row2coeff", row2coeff.n, row2val.n)])?;
    to_u32(row2val.n * BLKSIZE)?;
    run(queue, |l| {
        l.launch(&MODULE, kernel, row2val.n, |b| {
            b.arg_f32(scale);
            b.arg_vec(row2coeff);
            b.arg_vec(row2val);
        })
    })?;
    Ok(())
}

/// Remove the rows and the columns of the fixed degrees of freedom, and set `val_dia` to their diagonal components
///
/// * `blk2isfix` - the degrees of freedom are fixed if this is not zero
#[allow(clippy::too_many_arguments)]
pub fn set_fixed<const NDIMVAL: usize, const BLKSIZE: usize>(
    queue: &Queue,
    val_dia: f32,
    blk2isfix: &MtlVec<[i32; NDIMVAL]>,
    row2idx_offset: &MtlVec<u32>,
    idx2col: &MtlVec<u32>,
    idx2val: &MtlVecMut<[f32; BLKSIZE]>,
    row2val: &MtlVecMut<[f32; BLKSIZE]>,
) -> Result<(), String> {
    let kernel = kernels(BLKSIZE)?.set_fixed;
    check_size(&[
        ("a block", BLKSIZE, NDIMVAL * NDIMVAL),
        ("blk2isfix", blk2isfix.n, row2val.n),
        ("row2idx_offset", row2idx_offset.n, row2val.n + 1),
        ("idx2val", idx2val.n, idx2col.n),
    ])?;
    to_u32(idx2val.n * BLKSIZE)?;
    to_u32(row2val.n * BLKSIZE)?;
    run(queue, |l| {
        l.launch(&MODULE, kernel, row2val.n, |b| {
            b.arg_f32(val_dia);
            b.arg_vec(blk2isfix);
            b.arg_vec(row2idx_offset);
            b.arg_vec(idx2col);
            b.arg_vec(idx2val);
            b.arg_vec(row2val);
        })
    })?;
    Ok(())
}

#[test]
fn test_compare_with_cpu() {
    compare_with_cpu::<2, 4>();
    compare_with_cpu::<3, 9>();
}

#[cfg(test)]
fn compare_with_cpu<const NDIM: usize, const BLKSIZE: usize>() {
    use crate::test_util::*;
    use del_msh_cpu::linear_solver::sparse_square::MatrixOwned;
    let queue = crate::create_command_queue().unwrap();
    let mesh = del_msh_cpu::trimesh3_primitive::sphere_yup::<usize, f32>(0.8, 20, 30);
    let num_vtx = mesh.vtx2xyz.len();
    let (vtx2idx_offset, idx2vtx) =
        del_msh_cpu::vtx2vtx::from_uniform_mesh::<usize, 3>(&mesh.tri2vtx, num_vtx, false);
    let mut mat = MatrixOwned::<[f64; BLKSIZE], usize>::from_vtx2vtx(&vtx2idx_offset, &idx2vtx);
    let d_mat = Mat::<NDIM, BLKSIZE>::from_cpu(&queue, &mat);
    let assert_same = |mat: &MatrixOwned<[f64; BLKSIZE], usize>| {
        for (actual, expected) in [
            (&d_mat.idx2val, &mat.idx2val),
            (&d_mat.row2val, &mat.row2val),
        ] {
            let expected: Vec<_> = expected.iter().flatten().map(|&v| v as f32).collect();
            assert_close(cpu(actual).as_flattened(), &expected, 1.0e-6);
        }
    };
    // the element matrices are not symmetric
    let eblk2val = random(mesh.tri2vtx.len() * 9 * BLKSIZE, 0);
    let (eblk2val, _) = eblk2val.as_chunks::<BLKSIZE>();
    let mut col2idx = vec![];
    for (node2vtx, emat) in mesh.tri2vtx.iter().zip(eblk2val.chunks(9)) {
        let emat = std::array::from_fn(|i| std::array::from_fn(|j| emat[i * 3 + j].map(f64::from)));
        mat.merge::<3>(&emat, node2vtx, &mut col2idx);
    }
    let map = merge_map_from_cpu(&queue, &mesh.tri2vtx, &mat);
    let d_eblk2val = gpu(&queue, eblk2val);
    merge(&queue, &map, &d_eblk2val, &d_mat.idx2val, &d_mat.row2val).unwrap();
    assert_same(&mat);
    // the values are added to the current ones
    merge(&queue, &map, &d_eblk2val, &d_mat.idx2val, &d_mat.row2val).unwrap();
    for val in mat.idx2val.iter_mut().chain(&mut mat.row2val) {
        *val = val.map(|v| v * 2.);
    }
    assert_same(&mat);
    //
    let row2coeff = random(num_vtx, 1);
    add_diagonal(&queue, 0.3, &gpu(&queue, &row2coeff), &d_mat.row2val).unwrap();
    for (val, &coeff) in mat.row2val.iter_mut().zip(&row2coeff) {
        for k in 0..NDIM {
            val[k * (NDIM + 1)] += 0.3 * coeff as f64;
        }
    }
    assert_same(&mat);
    // some vertices are fixed only in some directions
    let isfix: Vec<_> = random(num_vtx * NDIM, 2)
        .iter()
        .map(|&v| (v > 0.5) as i32)
        .collect();
    let (blk2isfix, _) = isfix.as_chunks::<NDIM>();
    mat.set_fixed(1.5, blk2isfix);
    set_fixed(
        &queue,
        1.5,
        &gpu(&queue, blk2isfix),
        &d_mat.row2idx_offset,
        &d_mat.idx2col,
        &d_mat.idx2val,
        &d_mat.row2val,
    )
    .unwrap();
    assert_same(&mat);
    //
    set_zero(&queue, &d_mat.idx2val, &d_mat.row2val).unwrap();
    assert!(cpu(&d_mat.idx2val).as_flattened().iter().all(|&v| v == 0.));
    assert!(cpu(&d_mat.row2val).as_flattened().iter().all(|&v| v == 0.));
    // the sizes are different
    let short = gpu(&queue, &eblk2val[1..]);
    assert!(merge(&queue, &map, &short, &d_mat.idx2val, &d_mat.row2val).is_err());
}
