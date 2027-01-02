use crate::linear_solver::sparse_square::{MatrixOwned, MatrixRef};

/// solve linear system using the Conjugate Gradient (CG) method
pub fn conjugate_gradient<T, const NDIMVAL: usize, const BLKSIZE: usize, Index>(
    r_vec: &mut [[T; NDIMVAL]],
    u_vec: &mut [[T; NDIMVAL]],
    ap_vec: &mut [[T; NDIMVAL]],
    p_vec: &mut [[T; NDIMVAL]],
    conv_ratio_tol: T,
    max_iteration: usize,
    mat: MatrixRef<T, BLKSIZE, Index>,
) -> Vec<T>
where
    T: num_traits::Float + std::fmt::Display + std::fmt::Debug,
    Index: num_traits::PrimInt + num_traits::AsPrimitive<usize>,
    usize: num_traits::AsPrimitive<Index>,
{
    use crate::vtx2xn;
    let _num_dim = r_vec.len() / mat.row2val.len();
    //
    let mut conv_hist = Vec::<T>::new();
    vtx2xn::set_zero(u_vec);
    let mut sqnorm_res = vtx2xn::dot(r_vec, r_vec);
    // Compare with the smallest normal number, not with the epsilon, because the scale of `r_vec` is arbitrary
    if sqnorm_res < T::min_positive_value() {
        return conv_hist;
    }
    let inv_sqnorm_res_ini = T::one() / sqnorm_res;
    vtx2xn::copy(p_vec, r_vec); // {p} = {r}  (set initial serch direction, copy value not reference)
    for _iitr in 0..max_iteration {
        // alpha = (r,r) / (p,Ap)
        mat.mult_vec::<NDIMVAL>(ap_vec, T::zero(), T::one(), p_vec); // {Ap_vec} = [mat]*{p_vec}
        let pap = vtx2xn::dot(p_vec, ap_vec);
        // assert!(pap >= T::zero(), "{pap}");
        let alpha = sqnorm_res / pap;
        vtx2xn::add_scaled_vector(u_vec, alpha, p_vec); // {u} = +alpha*{p} + {u} (update x)
        vtx2xn::add_scaled_vector(r_vec, -alpha, ap_vec); // {r} = -alpha*{Ap} + {r}
        let sqnorm_res_new = vtx2xn::dot(r_vec, r_vec);
        let conv_ratio = (sqnorm_res_new * inv_sqnorm_res_ini).sqrt();
        conv_hist.push(conv_ratio);
        if conv_ratio < conv_ratio_tol {
            return conv_hist;
        }
        {
            let beta = sqnorm_res_new / sqnorm_res; // beta = (r1,r1) / (r0,r0)
            sqnorm_res = sqnorm_res_new;
            vtx2xn::scale_and_add_vec(p_vec, beta, r_vec); // {p} = {r} + beta*{p}
        }
    }
    conv_hist
}

/// solve a real-valued linear system using the conjugate gradient method with preconditioner
#[allow(clippy::too_many_arguments)]
pub fn preconditioned_conjugate_gradient<T, const NDIMVAL: usize, const BLKSIZE: usize>(
    r_vec: &mut [[T; NDIMVAL]],
    x_vec: &mut Vec<[T; NDIMVAL]>,
    pr_vec: &mut Vec<[T; NDIMVAL]>,
    p_vec: &mut Vec<[T; NDIMVAL]>,
    conv_ratio_tol: T,
    max_nitr: usize,
    mat: &MatrixOwned<[T; BLKSIZE], usize>,
    ilu: &crate::linear_solver::sparse_ilu::Preconditioner<[T; BLKSIZE]>,
) -> Vec<T>
where
    T: num_traits::Float + std::fmt::Debug,
{
    use crate::vtx2xn::{add_scaled_vector, copy, dot, scale_and_add_vec, set_zero};
    {
        let n = r_vec.len();
        x_vec.resize(n, [T::zero(); NDIMVAL]);
        pr_vec.resize(n, [T::zero(); NDIMVAL]);
        p_vec.resize(n, [T::zero(); NDIMVAL]);
    }
    assert_eq!(r_vec.len(), mat.num_blk);
    let mut conv_hist = Vec::<T>::new();

    set_zero(x_vec);

    let inv_sqnorm_res0 = {
        let sqnorm_res0 = dot(r_vec, r_vec); // DotX(r_vec, r_vec, N);
        conv_hist.push(sqnorm_res0.sqrt());
        // Compare with the smallest normal number, not with the epsilon, because the scale of `r_vec` is arbitrary
        if sqnorm_res0 < T::min_positive_value() {
            return conv_hist;
        }
        T::one() / sqnorm_res0
    };

    // {Pr} = [P]{r}
    copy(pr_vec, r_vec); // std::vector<double> Pr_vec(r_vec, r_vec + N);

    crate::linear_solver::sparse_ilu::solve_preconditioning_vec(pr_vec, ilu); // ilu.SolvePrecond(Pr_vec.data());

    // {p} = {Pr}
    copy(p_vec, pr_vec);

    // rPr = ({r},{Pr})
    let mut rpr = dot(r_vec, pr_vec); // DotX(r_vec, Pr_vec.data(), N);
    for _iitr in 0..max_nitr {
        // {Ap} = [A]{p}
        mat.mult_vec(pr_vec, T::zero(), T::one(), p_vec);
        {
            // alpha = ({r},{Pr})/({p},{Ap})
            let pap = dot(p_vec, pr_vec);
            let alpha = rpr / pap;
            add_scaled_vector(r_vec, -alpha, pr_vec); // {r} = -alpha*{Ap} + {r}
            add_scaled_vector(x_vec, alpha, p_vec); // {x} = +alpha*{p} + {x}
        }
        {
            // Converge Judgement
            let sqnorm_res = dot(r_vec, r_vec); // DotX(r_vec, r_vec, N);
            conv_hist.push(sqnorm_res.sqrt());
            let conv_ratio = (sqnorm_res * inv_sqnorm_res0).sqrt();
            if conv_ratio < conv_ratio_tol {
                return conv_hist;
            }
        }
        {
            // calc beta
            copy(pr_vec, r_vec);
            // {Pr} = [P]{r}
            crate::linear_solver::sparse_ilu::solve_preconditioning_vec(pr_vec, ilu);
            // rPr1 = ({r},{Pr})
            let rpr1 = dot(r_vec, pr_vec);
            // beta = rPr1/rPr
            let beta = rpr1 / rpr;
            rpr = rpr1;
            // {p} = {Pr} + beta*{p}
            scale_and_add_vec(p_vec, beta, pr_vec);
        }
    }
    {
        // Converge Judgement
        let sq_norm_res = dot(r_vec, r_vec); // DotX(r_vec, r_vec, N);
        conv_hist.push(sq_norm_res.sqrt());
    }
    conv_hist
}

/// preconditioned conjugate gradient method for a matrix-free operator, starting from zero
///
/// # Return
/// solution and the history of the residual norm relative to the initial one
pub fn conjugate_gradient_matrix_free<const NDIMVAL: usize>(
    mut r: Vec<[f64; NDIMVAL]>,
    mult_vec: impl Fn(&[[f64; NDIMVAL]]) -> Vec<[f64; NDIMVAL]>,
    precond: impl Fn(&[[f64; NDIMVAL]]) -> Vec<[f64; NDIMVAL]>,
    tol: f64,
    max_iter: usize,
) -> (Vec<[f64; NDIMVAL]>, Vec<f64>) {
    use crate::vtx2xn;
    let mut x = vec![[0.; NDIMVAL]; r.len()];
    let mut hist = vec![];
    let sqnorm_ini = vtx2xn::dot(&r, &r);
    if sqnorm_ini < 1.0e-30 {
        return (x, hist);
    }
    let mut p = precond(&r);
    let mut rz = vtx2xn::dot(&r, &p);
    for _ in 0..max_iter {
        let ap = mult_vec(&p);
        let alpha = rz / vtx2xn::dot(&p, &ap);
        vtx2xn::add_scaled_vector(&mut x, alpha, &p);
        vtx2xn::add_scaled_vector(&mut r, -alpha, &ap);
        hist.push((vtx2xn::dot(&r, &r) / sqnorm_ini).sqrt());
        if *hist.last().unwrap() < tol {
            break;
        }
        let z = precond(&r);
        let rz_new = vtx2xn::dot(&r, &z);
        vtx2xn::scale_and_add_vec(&mut p, rz_new / rz, &z);
        rz = rz_new;
    }
    (x, hist)
}

/// A right-hand side whose squared norm is below the machine epsilon must not be treated as zero
#[test]
fn test_small_rhs() {
    use crate::linear_solver::sparse_ilu::factorize_ilu0;
    // [[2, 1], [1, 3]] * [1, 2] = [4, 7]
    let mat = MatrixOwned {
        num_blk: 2,
        row2idx: vec![0, 1, 2],
        idx2col: vec![1, 0],
        idx2val: vec![[1.0], [1.0]],
        row2val: vec![[2.0_f32], [3.0]],
    };
    let ilu = factorize_ilu0::<_, 1, 1>(&mat);
    let check = |x: &[[f32; 1]], scale: f32| {
        assert!((x[0][0] / scale - 1.).abs() < 1.0e-4, "{scale} {x:?}");
        assert!((x[1][0] / scale - 2.).abs() < 1.0e-4, "{scale} {x:?}");
    };
    for scale in [1.0_f32, 1.0e-5, 1.0e-10] {
        let rhs = [[4. * scale], [7. * scale]];
        {
            let (mut r, mut x) = (rhs, [[0.]; 2]);
            let (mut ap, mut p) = ([[0.]; 2], [[0.]; 2]);
            let mat = MatrixRef {
                num_blk: mat.num_blk,
                row2idx: &mat.row2idx,
                idx2col: &mat.idx2col,
                idx2val: &mat.idx2val,
                row2val: &mat.row2val,
            };
            conjugate_gradient(&mut r, &mut x, &mut ap, &mut p, 1.0e-5, 10, mat);
            check(&x, scale);
        }
        {
            let mut r = rhs;
            let (mut x, mut pr, mut p) = (vec![], vec![], vec![]);
            preconditioned_conjugate_gradient(
                &mut r, &mut x, &mut pr, &mut p, 1.0e-5, 10, &mat, &ilu,
            );
            check(&x, scale);
        }
    }
    // the solution is zero without NaN if the right-hand side is exactly zero
    let (mut x, mut pr, mut p) = (vec![], vec![], vec![]);
    preconditioned_conjugate_gradient(
        &mut [[0.]; 2],
        &mut x,
        &mut pr,
        &mut p,
        1.0e-5,
        10,
        &mat,
        &ilu,
    );
    assert_eq!(x, [[0.]; 2]);
}
