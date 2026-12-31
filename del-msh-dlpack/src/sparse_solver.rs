use crate::error::{value_err, OrPyErr};
use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(sparse_square_mult_vec, m)?)?;
    Ok(())
}

/// `{y_vec} <- alpha * [A] * {x_vec} + beta * {y_vec}` for a CRS matrix `A`.
/// The diagonal blocks are in `row2val` and the off-diagonal blocks in `idx2val`.
/// The vectors have shape `(num_blk,)` or `(num_blk, d)` with `d` in 1..=3, and the blocks are
/// either scalars (shape `(n,)`, applied to each of the `d` components independently)
/// or `d*d` column-major matrices (shape `(n, d*d)`).
#[pyo3::pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn sparse_square_mult_vec(
    _py: Python<'_>,
    row2idx: &Bound<'_, PyAny>,
    idx2col: &Bound<'_, PyAny>,
    idx2val: &Bound<'_, PyAny>,
    row2val: &Bound<'_, PyAny>,
    x_vec: &Bound<'_, PyAny>,
    y_vec: &Bound<'_, PyAny>,
    alpha: f32,
    beta: f32,
) -> PyResult<()> {
    let row2idx = get_tensor(row2idx)?;
    let idx2col = get_tensor(idx2col)?;
    let idx2val = get_tensor(idx2val)?;
    let row2val = get_tensor(row2val)?;
    let x_vec = get_tensor(x_vec)?;
    let y_vec = get_tensor(y_vec)?;
    //
    let device = dlpack::device_type_codes::CPU;
    let num_blk = shape(row2idx, 0).or_value_err("row2idx")? - 1;
    let num_idx = shape(idx2col, 0).or_value_err("idx2col")?;
    let num_dim = if x_vec.ndim == 1 {
        1
    } else {
        shape(x_vec, 1).or_value_err("x_vec")?
    };
    let blk_size = if idx2val.ndim == 1 {
        1
    } else {
        shape(idx2val, 1).or_value_err("idx2val")?
    };
    if !(1..=3).contains(&num_dim) {
        return Err(value_err(format!(
            "vector dimension must be 1, 2 or 3, got {num_dim}"
        )));
    }
    if blk_size != 1 && blk_size != num_dim * num_dim {
        return Err(value_err(format!(
            "block size {blk_size} does not match vector dimension {num_dim} (expected 1 or {})",
            num_dim * num_dim
        )));
    }
    let chk_f32 = |t: &dlpack::Tensor, d0: i64, d1: i64, name: &str| -> PyResult<()> {
        let res = if t.ndim == 1 && d1 == 1 {
            chk1::<f32>(t, d0, device)
        } else {
            chk2::<f32>(t, d0, d1, device)
        };
        res.or_value_err(name)
    };
    chk1::<u32>(row2idx, num_blk + 1, device).or_value_err("row2idx")?;
    chk1::<u32>(idx2col, num_idx, device).or_value_err("idx2col")?;
    chk_f32(idx2val, num_idx, blk_size, "idx2val")?;
    chk_f32(row2val, num_blk, blk_size, "row2val")?;
    chk_f32(x_vec, num_blk, num_dim, "x_vec")?;
    chk_f32(y_vec, num_blk, num_dim, "y_vec")?;
    //
    use del_msh_cpu::linear_solver::sparse_square::MatrixRef;
    let num_blk = num_blk as usize;
    let row2idx = slice!(row2idx, u32).or_value_err("row2idx")?;
    let idx2col = slice!(idx2col, u32).or_value_err("idx2col")?;
    let idx2val = slice!(idx2val, f32).or_value_err("idx2val")?;
    let row2val = slice!(row2val, f32).or_value_err("row2val")?;
    let x = slice!(x_vec, f32).or_value_err("x_vec")?;
    let y = slice_mut!(y_vec, f32).or_value_err("y_vec")?;
    if blk_size == 1 {
        let mat = MatrixRef::<f32, 1, u32> {
            num_blk,
            row2idx,
            idx2col,
            idx2val: idx2val.as_chunks().0,
            row2val: row2val.as_chunks().0,
        };
        match num_dim {
            1 => mat.mult_multidimvec_for_scalar_sparse::<1>(
                y.as_chunks_mut().0,
                beta,
                alpha,
                x.as_chunks().0,
            ),
            2 => mat.mult_multidimvec_for_scalar_sparse::<2>(
                y.as_chunks_mut().0,
                beta,
                alpha,
                x.as_chunks().0,
            ),
            _ => mat.mult_multidimvec_for_scalar_sparse::<3>(
                y.as_chunks_mut().0,
                beta,
                alpha,
                x.as_chunks().0,
            ),
        }
        return Ok(());
    }
    match num_dim {
        2 => MatrixRef::<f32, 4, u32> {
            num_blk,
            row2idx,
            idx2col,
            idx2val: idx2val.as_chunks().0,
            row2val: row2val.as_chunks().0,
        }
        .mult_vec::<2>(y.as_chunks_mut().0, beta, alpha, x.as_chunks().0),
        3 => MatrixRef::<f32, 9, u32> {
            num_blk,
            row2idx,
            idx2col,
            idx2val: idx2val.as_chunks().0,
            row2val: row2val.as_chunks().0,
        }
        .mult_vec::<3>(y.as_chunks_mut().0, beta, alpha, x.as_chunks().0),
        _ => unreachable!(),
    }
    Ok(())
}
