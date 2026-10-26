import numpy as np


def mult_vec(
    row2idx: np.ndarray,
    idx2col: np.ndarray,
    idx2val: np.ndarray,
    row2val: np.ndarray,
    x_vec: np.ndarray,
    alpha: float = 1.0,
    beta: float = 0.0,
    y_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Compute `alpha * A @ x_vec + beta * y_vec` for a sparse matrix A in CRS form.

    The diagonal of A is stored separately in `row2val`, as returned by
    `TriMesh3.numpy.cotangent_laplacian`.

    Args:
        row2idx: (num_row + 1,) uint32 - offsets into idx2col / idx2val for each row
        idx2col: (num_idx,) uint32 - column of each off-diagonal entry
        idx2val: (num_idx,) or (num_idx, d*d) float32 - off-diagonal values or d x d blocks
        row2val: (num_row,) or (num_row, d*d) float32 - diagonal values or d x d blocks
        x_vec: (num_row,) or (num_row, d) float32
        alpha, beta: scaling factors
        y_vec: same shape as x_vec; treated as zero when None (only used if beta != 0)
    Returns:
        y_vec: same shape as x_vec
    """
    num_row = row2idx.shape[0] - 1
    assert row2idx.dtype == np.uint32 and idx2col.dtype == np.uint32
    assert idx2val.dtype == np.float32 and row2val.dtype == np.float32
    assert x_vec.dtype == np.float32 and x_vec.shape[0] == num_row
    if y_vec is None:
        y_vec = np.zeros_like(x_vec)
    else:
        assert y_vec.shape == x_vec.shape and y_vec.dtype == np.float32
        y_vec = np.array(y_vec, order="C", copy=True)

    from .. import SparseSquare

    SparseSquare.mult_vec(
        np.ascontiguousarray(row2idx).__dlpack__(),
        np.ascontiguousarray(idx2col).__dlpack__(),
        np.ascontiguousarray(idx2val).__dlpack__(),
        np.ascontiguousarray(row2val).__dlpack__(),
        np.ascontiguousarray(x_vec).__dlpack__(),
        y_vec.__dlpack__(),
        float(alpha),
        float(beta),
    )
    return y_vec
