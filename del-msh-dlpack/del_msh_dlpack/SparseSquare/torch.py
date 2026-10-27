import torch


class Matrix:
    """Square sparse matrix in CRS form with the diagonal stored separately.

    Attributes:
        row2idx: (num_row + 1,) uint32 - offsets into idx2col / idx2val for each row
        idx2col: (num_idx,) uint32 - column of each off-diagonal entry
        idx2val: (num_idx,) or (num_idx, d*d) float32 - off-diagonal values or d x d blocks
        row2val: (num_row,) or (num_row, d*d) float32 - diagonal values or d x d blocks
    All tensors are on the CPU.
    """

    def __init__(
        self,
        row2idx: torch.Tensor,
        idx2col: torch.Tensor,
        idx2val: torch.Tensor,
        row2val: torch.Tensor,
    ):
        num_row = row2idx.shape[0] - 1
        num_idx = idx2col.shape[0]
        for t in (row2idx, idx2col, idx2val, row2val):
            assert t.device.type == "cpu"
        assert row2idx.dtype == torch.uint32 and row2idx.ndim == 1
        assert idx2col.dtype == torch.uint32 and idx2col.ndim == 1
        assert idx2val.dtype == torch.float32 and idx2val.shape[0] == num_idx
        assert row2val.dtype == torch.float32 and row2val.shape[0] == num_row
        assert idx2val.shape[1:] == row2val.shape[1:]
        self.row2idx = row2idx.contiguous()
        self.idx2col = idx2col.contiguous()
        self.idx2val = idx2val.detach().contiguous()
        self.row2val = row2val.detach().contiguous()
        self._idx2row = None

    @property
    def num_row(self) -> int:
        return self.row2val.shape[0]

    def idx2row(self) -> torch.Tensor:
        """(num_idx,) int64 - row of each off-diagonal entry (computed once and cached)"""
        if self._idx2row is None:
            row2nnz = torch.diff(self.row2idx.to(torch.int64))
            self._idx2row = torch.repeat_interleave(torch.arange(self.num_row), row2nnz)
        return self._idx2row

    def mult_vec_transposed(
        self, x_vec: torch.Tensor, alpha: float = 1.0
    ) -> torch.Tensor:
        """Compute `alpha * A^T @ x_vec` (in torch; used for the backward pass).

        Args:
            x_vec: (num_row,) or (num_row, d) float32
        Returns:
            same shape as x_vec
        """
        assert x_vec.shape[0] == self.num_row
        idx2row = self.idx2row()
        idx2col = self.idx2col.to(torch.int64)
        if self.idx2val.ndim == 1:
            # scalar entries, applied to each component of x_vec independently
            shape = (-1,) + (1,) * (x_vec.ndim - 1)
            idx2y = self.idx2val.view(shape) * x_vec[idx2row]
            y_vec = self.row2val.view(shape) * x_vec
        else:
            # d x d column-major blocks: view(n, d, d)[k, c, r] is the entry at (row r, col c)
            d = x_vec.shape[1]
            assert self.idx2val.shape[1] == d * d
            idx2blk = self.idx2val.view(-1, d, d)
            row2blk = self.row2val.view(-1, d, d)
            idx2y = torch.einsum("kcr,kr->kc", idx2blk, x_vec[idx2row])
            y_vec = torch.einsum("kcr,kr->kc", row2blk, x_vec)
        y_vec = y_vec.index_add(0, idx2col, idx2y)
        return y_vec * alpha

    def mult_vec(
        self,
        x_vec: torch.Tensor,
        alpha: float = 1.0,
        beta: float = 0.0,
        y_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute `alpha * A @ x_vec + beta * y_vec`; see the module-level `mult_vec`."""
        return mult_vec(
            self.row2idx,
            self.idx2col,
            self.idx2val,
            self.row2val,
            x_vec,
            alpha=alpha,
            beta=beta,
            y_vec=y_vec,
        )


def mult_vec(
    row2idx: torch.Tensor,
    idx2col: torch.Tensor,
    idx2val: torch.Tensor,
    row2val: torch.Tensor,
    x_vec: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.0,
    y_vec: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute `alpha * A @ x_vec + beta * y_vec` for a sparse matrix A in CRS form.

    The diagonal of A is stored separately in `row2val`, as returned by
    `TriMesh3.torch.cotangent_laplacian`.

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
    All tensors must be on the CPU.
    """
    num_row = row2idx.shape[0] - 1
    for t in (row2idx, idx2col, idx2val, row2val, x_vec):
        assert t.device.type == "cpu"
    assert row2idx.dtype == torch.uint32 and idx2col.dtype == torch.uint32
    assert idx2val.dtype == torch.float32 and row2val.dtype == torch.float32
    assert x_vec.dtype == torch.float32 and x_vec.shape[0] == num_row
    if y_vec is None:
        y_vec = torch.zeros_like(x_vec)
    else:
        assert y_vec.shape == x_vec.shape and y_vec.dtype == torch.float32
        y_vec = y_vec.detach().clone().contiguous()
    x_vec = x_vec.detach().contiguous()

    from .. import SparseSquare

    SparseSquare.mult_vec(
        row2idx.contiguous().__dlpack__(),
        idx2col.contiguous().__dlpack__(),
        idx2val.detach().contiguous().__dlpack__(),
        row2val.detach().contiguous().__dlpack__(),
        x_vec.__dlpack__(),
        y_vec.__dlpack__(),
        float(alpha),
        float(beta),
    )
    return y_vec


class MultVec(torch.autograd.Function):
    """Differentiable `alpha * A @ x_vec + beta * y_vec`.

    Gradients flow to `x_vec` and `y_vec`; the matrix values are treated as constants.

    Usage:
        y = MultVec.apply(sparse, x_vec)                    # A @ x_vec
        y = MultVec.apply(sparse, x_vec, alpha, beta, y_vec)
    """

    @staticmethod
    def forward(
        ctx,
        sparse: Matrix,
        x_vec: torch.Tensor,
        alpha: float = 1.0,
        beta: float = 0.0,
        y_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ctx.sparse = sparse
        ctx.alpha = alpha
        ctx.beta = beta
        ctx.has_y_vec = y_vec is not None
        return sparse.mult_vec(x_vec, alpha=alpha, beta=beta, y_vec=y_vec)

    @staticmethod
    def backward(ctx, dldy: torch.Tensor):
        dldx = None
        if ctx.needs_input_grad[1]:
            dldx = ctx.sparse.mult_vec_transposed(dldy, alpha=ctx.alpha)
        dldy0 = None
        if ctx.has_y_vec and ctx.needs_input_grad[4]:
            dldy0 = dldy * ctx.beta
        return None, dldx, None, None, dldy0
