use crate::vtx2xn;

/// BiCGSTAB method for an asymmetric matrix-free operator, starting from zero
///
/// # Return
/// solution and the history of the residual norm relative to the initial one
pub fn bicgstab(
    mut r: Vec<[f64; 3]>,
    mult_vec: impl Fn(&[[f64; 3]]) -> Vec<[f64; 3]>,
    tol: f64,
    max_iter: usize,
) -> (Vec<[f64; 3]>, Vec<f64>) {
    let mut x = vec![[0.; 3]; r.len()];
    let mut hist = vec![];
    let sqnorm_ini = vtx2xn::dot(&r, &r);
    if sqnorm_ini < 1.0e-30 {
        return (x, hist);
    }
    let r_shadow = r.clone();
    let mut p = r.clone();
    let mut rho = sqnorm_ini;
    for _ in 0..max_iter {
        let ap = mult_vec(&p);
        let alpha = rho / vtx2xn::dot(&ap, &r_shadow);
        // `r` is the intermediate residual `s` until it is updated with `omega`
        vtx2xn::add_scaled_vector(&mut r, -alpha, &ap);
        let a_s = mult_vec(&r);
        let omega = vtx2xn::dot(&a_s, &r) / vtx2xn::dot(&a_s, &a_s);
        vtx2xn::add_scaled_vector(&mut x, alpha, &p);
        vtx2xn::add_scaled_vector(&mut x, omega, &r);
        vtx2xn::add_scaled_vector(&mut r, -omega, &a_s);
        hist.push((vtx2xn::dot(&r, &r) / sqnorm_ini).sqrt());
        if *hist.last().unwrap() < tol {
            break;
        }
        let rho_new = vtx2xn::dot(&r, &r_shadow);
        let beta = (rho_new * alpha) / (rho * omega);
        rho = rho_new;
        // p <- r + beta * (p - omega * Ap)
        vtx2xn::add_scaled_vector(&mut p, -omega, &ap);
        vtx2xn::scale_and_add_vec(&mut p, beta, &r);
    }
    (x, hist)
}
