def mult_vec(row2idx, idx2col, idx2val, row2val, x_vec, y_vec, alpha, beta):
    from ..del_msh_dlpack import sparse_square_mult_vec

    sparse_square_mult_vec(
        row2idx, idx2col, idx2val, row2val, x_vec, y_vec, alpha, beta
    )
