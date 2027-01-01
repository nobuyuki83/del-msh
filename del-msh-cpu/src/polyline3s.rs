//! Methods for multiple 3D polylines, including plain-knit yarns and elastic rods.
//!
//! The hair simulation models stretching, bending and twisting of a bundle of elastic rods.
//!
//! The vertices of all the hairs are concatenated. The vertices of the `i_hair`-th hair are
//! `hair2rootvtx[i_hair]..hair2rootvtx[i_hair + 1]`.
//!
//! `vtx2framex[i_vtx]` is the x-axis of the frame on the edge `(i_vtx, i_vtx + 1)`, which is a unit
//! vector orthogonal to the edge. The one at the last vertex of a hair is not used.
//!
//! A vertex has four degrees of freedom: `[x, y, z, theta]`, where `theta` is the rotation
//! of the frame around the edge `(i_vtx, i_vtx + 1)`.
//! See [`del_geo_core::framehinge3`] for how a frame follows the movement of its edge.

use num_traits::{AsPrimitive, FloatConst};

/// block penta-diagonal linear system for the four DoFs on the vertices.
/// The blocks between different hairs are zero.
pub type LinearSystem<T> = crate::linear_solver::band5::LinearSystem<T, 4, 16>;

/// make the x-axes of the frames unit vectors orthogonal to the edges
pub fn orthonormalize_framex<T>(
    hair2rootvtx: &[usize],
    vtx2framex: &mut [[T; 3]],
    vtx2xyz: &[[T; 3]],
) where
    T: num_traits::Float,
{
    use del_geo_core::vec3::Vec3;
    for hair in hair2rootvtx.windows(2) {
        for i0_vtx in hair[0]..hair[1].saturating_sub(1) {
            let v01 = vtx2xyz[i0_vtx + 1].sub(&vtx2xyz[i0_vtx]);
            vtx2framex[i0_vtx] =
                del_geo_core::vec3::orthogonalize(&v01, &vtx2framex[i0_vtx]).normalize();
        }
    }
}

/// elastic energy of the hairs, its gradient and approximated hessian
///
/// * `ls` - the gradient is set to `ls.r_vec` and the hessian is set to `ls.mat`
/// * `stiff_length` - stiffness of the stretching
/// * `stiff_bendtwist` - stiffness of the bending (the first two) and the twisting (the last)
/// * `diagonal_damp` - values added to the diagonal of the hessian for each DoF.
///   This needs to be positive if the hairs are not sufficiently constrained.
///
/// # return
/// elastic energy
#[allow(clippy::too_many_arguments)]
pub fn wdwddw_hair_system<T>(
    ls: &mut LinearSystem<T>,
    hair2rootvtx: &[usize],
    vtx2xyz_ini: &[[T; 3]],
    vtx2framex_ini: &[[T; 3]],
    vtx2xyz_def: &[[T; 3]],
    vtx2framex_def: &[[T; 3]],
    stiff_length: T,
    stiff_bendtwist: &[T; 3],
    diagonal_damp: &[T; 4],
) -> T
where
    T: num_traits::Float,
{
    use del_geo_core::mat3_col_major::Mat3ColMajor;
    let num_vtx = vtx2xyz_ini.len();
    assert_eq!(hair2rootvtx.last(), Some(&num_vtx));
    assert_eq!(vtx2framex_ini.len(), num_vtx);
    assert_eq!(vtx2xyz_def.len(), num_vtx);
    assert_eq!(vtx2framex_def.len(), num_vtx);
    assert_eq!(ls.r_vec.len(), num_vtx);
    let mut w = T::zero();
    ls.begin_merge();
    for hair in hair2rootvtx.windows(2) {
        let (vtx_begin, vtx_end) = (hair[0], hair[1]);
        // stretching
        for i0_vtx in vtx_begin..vtx_end.saturating_sub(1) {
            let node2vtx = [i0_vtx, i0_vtx + 1];
            let length_ini =
                del_geo_core::edge3::length(&vtx2xyz_ini[i0_vtx], &vtx2xyz_ini[i0_vtx + 1]);
            let (w_e, dw_e, ddw_e) = del_geo_core::edge3::wdwddw_squared_length_difference(
                &node2vtx.map(|i_vtx| vtx2xyz_def[i_vtx]),
                stiff_length,
                length_ini,
                true,
            );
            w = w + w_e;
            for (&i_vtx, dw_n) in node2vtx.iter().zip(&dw_e) {
                del_geo_core::vecn::add_in_place(
                    &mut ls.r_vec[i_vtx],
                    &[dw_n[0], dw_n[1], dw_n[2], T::zero()],
                );
            }
            let ddw_e = ddw_e.map(|row| row.map(|m| m.to_mat3_array_of_array()));
            ls.mat.merge_top_left(&ddw_e, &node2vtx, &node2vtx);
        }
        // bending and twisting
        for i0_vtx in vtx_begin..vtx_end.saturating_sub(2) {
            let node2vtx = [i0_vtx, i0_vtx + 1, i0_vtx + 2];
            let edge2vtx = [i0_vtx, i0_vtx + 1];
            let darboux_ini = del_geo_core::framehinge3::local_darboux_vector_from_positions(
                &node2vtx.map(|i_vtx| vtx2xyz_ini[i_vtx]),
                &edge2vtx.map(|i_vtx| vtx2framex_ini[i_vtx]),
            );
            let (w_e, dw_e, ddw_e) = del_geo_core::framehinge3::wdwddw_bendtwist(
                &node2vtx.map(|i_vtx| vtx2xyz_def[i_vtx]),
                &edge2vtx.map(|i_vtx| vtx2framex_def[i_vtx]),
                stiff_bendtwist,
                &darboux_ini,
            );
            w = w + w_e;
            for (&i_vtx, dw_n) in node2vtx.iter().zip(&dw_e) {
                del_geo_core::vecn::add_in_place(&mut ls.r_vec[i_vtx], dw_n);
            }
            ls.mat.merge(&ddw_e, &node2vtx);
        }
        // there is no frame on the last vertex. Avoid making the matrix singular
        if vtx_begin < vtx_end {
            ls.mat.add_value_to_diagonal(vtx_end - 1, 3, T::one());
        }
    }
    for i_vtx in 0..num_vtx {
        for (i_dof, &damp) in diagonal_damp.iter().enumerate() {
            ls.mat.add_value_to_diagonal(i_vtx, i_dof, damp);
        }
    }
    w
}

/// move the vertices by `scale * vtx2dof` and let the frames follow the edges
/// * `vtx2dof` - displacement and rotation. These should be zero for the fixed DoFs
pub fn update_solution<T>(
    hair2rootvtx: &[usize],
    vtx2xyz: &mut [[T; 3]],
    vtx2framex: &mut [[T; 3]],
    vtx2dof: &[[T; 4]],
    scale: T,
) where
    T: num_traits::Float,
{
    use del_geo_core::vec3::Vec3;
    let disp = |i_vtx: usize| {
        let d: &[T; 4] = &vtx2dof[i_vtx];
        [d[0], d[1], d[2]].scale(scale)
    };
    // the frames need to be updated before the positions
    for hair in hair2rootvtx.windows(2) {
        for i0_vtx in hair[0]..hair[1].saturating_sub(1) {
            let i1_vtx = i0_vtx + 1;
            let z = vtx2xyz[i1_vtx].sub(&vtx2xyz[i0_vtx]);
            let dz = disp(i1_vtx).sub(&disp(i0_vtx));
            let dtheta = vtx2dof[i0_vtx][3] * scale;
            [vtx2framex[i0_vtx], _, _] =
                del_geo_core::framehinge3::updated_rod_frame(&vtx2framex[i0_vtx], &z, &dz, dtheta);
        }
    }
    for (i_vtx, xyz) in vtx2xyz.iter_mut().enumerate() {
        xyz.add_in_place(&disp(i_vtx));
    }
}

/// maximum number of halving the step size in [`energy_minimization`]
const MAX_BACKTRACK: usize = 30;

/// find the static equilibrium of the hairs by the Gauss-Newton method
///
/// The step size is halved until the energy decreases, so the energy never increases.
/// This stops before `num_iter` iterations if the energy cannot be reduced any more.
///
/// * `vtx2xyz_def`, `vtx2framex_def` - input: initial guess, output: solution
/// * `vtx2isfix` - the DoF `[x, y, z, theta]` is fixed if the flag is not zero
/// * `diagonal_damp` - see [`wdwddw_hair_system`]
///
/// # return
/// history of the elastic energy. The first one is the energy of the initial guess.
/// `Err` if the linear system is singular.
#[allow(clippy::too_many_arguments)]
pub fn energy_minimization<T>(
    hair2rootvtx: &[usize],
    vtx2xyz_def: &mut [[T; 3]],
    vtx2framex_def: &mut [[T; 3]],
    vtx2xyz_ini: &[[T; 3]],
    vtx2framex_ini: &[[T; 3]],
    stiff_length: T,
    stiff_bendtwist: &[T; 3],
    vtx2isfix: &[[i32; 4]],
    diagonal_damp: &[T; 4],
    num_iter: usize,
) -> Result<Vec<T>, String>
where
    T: num_traits::Float,
{
    let half = T::one() / (T::one() + T::one());
    let mut ls = LinearSystem::<T>::new(vtx2xyz_ini.len());
    ls.blk2isfix.copy_from_slice(vtx2isfix);
    let eval = |ls: &mut LinearSystem<T>, vtx2xyz: &[[T; 3]], vtx2framex: &[[T; 3]]| {
        wdwddw_hair_system(
            ls,
            hair2rootvtx,
            vtx2xyz_ini,
            vtx2framex_ini,
            vtx2xyz,
            vtx2framex,
            stiff_length,
            stiff_bendtwist,
            diagonal_damp,
        )
    };
    let mut w = eval(&mut ls, vtx2xyz_def, vtx2framex_def);
    let mut conv_history = vec![w];
    for _iter in 0..num_iter {
        ls.solve()?;
        let mut step = T::one();
        let mut is_accepted = false;
        for _ in 0..MAX_BACKTRACK {
            let mut vtx2xyz = vtx2xyz_def.to_vec();
            let mut vtx2framex = vtx2framex_def.to_vec();
            update_solution(
                hair2rootvtx,
                &mut vtx2xyz,
                &mut vtx2framex,
                &ls.x_vec,
                -step,
            );
            // remove the round-off error, which accumulates when an edge becomes very short
            orthonormalize_framex(hair2rootvtx, &mut vtx2framex, &vtx2xyz);
            // the linear system for the next iteration is also computed here
            let w_new = eval(&mut ls, &vtx2xyz, &vtx2framex);
            if w_new < w {
                vtx2xyz_def.copy_from_slice(&vtx2xyz);
                vtx2framex_def.copy_from_slice(&vtx2framex);
                w = w_new;
                is_accepted = true;
                break;
            }
            step = step * half;
        }
        if !is_accepted {
            break; // the energy cannot be reduced any more
        }
        conv_history.push(w);
    }
    Ok(conv_history)
}

/// Yarn center lines of a rectangular plain-knit (stockinette) fabric.
///
/// Each row is an independent open polyline sampled uniformly in the parameter `t` from
/// `(t + a * sin(2t), h * cos(t), d * cos(2t))` for `t` in `[0, 2 * PI * num_loop]`,
/// and is shifted by `row_offset` in the y-direction from the previous row.
/// The period of the loops in the x-direction is `2 * PI`.
///
/// Reference: Keenan Crane, "A Simple Parametric Model of Plain-Knit Yarns", 2023
/// <https://github.com/keenancrane/plain-knit-yarn>
///
/// * `num_row` - number of rows in the wale direction (y-axis)
/// * `num_loop` - number of loops in each row in the course direction (x-axis)
/// * `num_seg_per_loop` - number of line segments in each loop
/// * `row_offset` - spacing of the rows (`h + 0.5` in the reference)
/// * `roundness` - loop roundness `a` (`1.5` in the reference)
/// * `height` - loop height `h`, the amplitude in the y-direction (`4` in the reference)
/// * `depth` - loop depth `d`, the amplitude in the z-direction (`1` in the reference)
///
/// Returns `(polyline2vtx, vtx2xyz)`, where the vertices of the `i`-th row are
/// `polyline2vtx[i]..polyline2vtx[i + 1]`. Each row has `num_loop * num_seg_per_loop + 1` vertices.
pub fn plain_knit<T>(
    num_row: usize,
    num_loop: usize,
    num_seg_per_loop: usize,
    row_offset: T,
    roundness: T,
    height: T,
    depth: T,
) -> (Vec<usize>, Vec<[T; 3]>)
where
    T: num_traits::Float + FloatConst + 'static,
    usize: AsPrimitive<T>,
{
    assert!(num_loop > 0 && num_seg_per_loop > 0);
    let two = T::one() + T::one();
    let num_vtx_per_row = num_loop * num_seg_per_loop + 1;
    let dt = two * T::PI() / num_seg_per_loop.as_();
    let polyline2vtx = (0..=num_row).map(|i_row| i_row * num_vtx_per_row).collect();
    let mut vtx2xyz = Vec::with_capacity(num_row * num_vtx_per_row);
    for i_row in 0..num_row {
        let y0 = row_offset * i_row.as_();
        for i_vtx in 0..num_vtx_per_row {
            let t = dt * i_vtx.as_();
            vtx2xyz.push([
                t + roundness * (two * t).sin(),
                y0 + height * t.cos(),
                depth * (two * t).cos(),
            ]);
        }
    }
    (polyline2vtx, vtx2xyz)
}

#[cfg(test)]
mod tests {
    use super::*;
    use del_geo_core::vec3::Vec3;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaChaRng;

    #[test]
    fn test_plain_knit() -> anyhow::Result<()> {
        let path_dir = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir)?;
        //
        let (num_row, num_loop, num_seg) = (4, 5, 64);
        let (row_offset, a, h, d) = (4.5f64, 1.5, 4.0, 1.0);
        let (polyline2vtx, vtx2xyz) = plain_knit(num_row, num_loop, num_seg, row_offset, a, h, d);
        crate::io::wavefront_obj::save_polyline2vtx_vtx2xyz(
            path_dir.join("polyline3s__plain_knit.obj"),
            &polyline2vtx,
            &vtx2xyz,
        )?;
        let num_vtx_per_row = num_loop * num_seg + 1;
        assert_eq!(polyline2vtx.len(), num_row + 1);
        assert_eq!(polyline2vtx[num_row], vtx2xyz.len());
        assert_eq!(vtx2xyz.len(), num_row * num_vtx_per_row);
        for i_row in 0..num_row {
            let row = &vtx2xyz[polyline2vtx[i_row]..polyline2vtx[i_row + 1]];
            let y0 = row_offset * i_row as f64;
            // both ends of the row are at the top of the loop
            let x1 = 2.0 * std::f64::consts::PI * num_loop as f64;
            assert!(row[0].sub(&[0.0, y0 + h, d]).norm() < 1.0e-10);
            assert!(row[num_vtx_per_row - 1].sub(&[x1, y0 + h, d]).norm() < 1.0e-10);
            // quarter of the loop: the side of the loop is on the back
            let p = [std::f64::consts::FRAC_PI_2, y0, -d];
            assert!(row[num_seg / 4].sub(&p).norm() < 1.0e-10);
        }
        // the reference uses the yarn radius 0.5, so the rows should be separated by its diameter
        let row0 = &vtx2xyz[polyline2vtx[0]..polyline2vtx[1]];
        let row1 = &vtx2xyz[polyline2vtx[1]..polyline2vtx[2]];
        let mut min_dist = f64::MAX;
        for s0 in row0.windows(2) {
            for s1 in row1.windows(2) {
                let [sqdist, _, _] =
                    del_geo_core::edge3::nearest_to_edge3_accurate(&s0[0], &s0[1], &s1[0], &s1[1]);
                min_dist = min_dist.min(sqdist.sqrt());
            }
        }
        println!("minimum distance between adjacent rows: {min_dist}");
        assert!(min_dist > 1.0);
        Ok(())
    }

    fn save_ribbon(file_name: &str, vtx2xyz: &[[f64; 3]], vtx2framex: &[[f64; 3]]) {
        let path_dir = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir).unwrap();
        let (tri2vtx, vtx2xyz) = crate::polyline3::to_trimesh3_ribbon(vtx2xyz, vtx2framex, 0.1);
        crate::io::wavefront_obj::save_tri2vtx_vtx2xyz(
            path_dir.join(file_name),
            &tri2vtx,
            &vtx2xyz,
        )
        .unwrap();
    }

    /// randomly move the DoFs that are not fixed
    fn perturb(
        rng: &mut ChaChaRng,
        hair2rootvtx: &[usize],
        vtx2xyz: &mut [[f64; 3]],
        vtx2framex: &mut [[f64; 3]],
        vtx2isfix: &[[i32; 4]],
        mag_xyz: f64,
        mag_framex: f64,
    ) {
        for (i_vtx, isfix) in vtx2isfix.iter().enumerate() {
            for i_dim in 0..3 {
                if isfix[i_dim] == 0 {
                    vtx2xyz[i_vtx][i_dim] += rng.random_range(-mag_xyz..mag_xyz);
                }
            }
            if isfix[3] == 0 {
                for v in vtx2framex[i_vtx].iter_mut() {
                    *v += rng.random_range(-mag_framex..mag_framex);
                }
            }
        }
        orthonormalize_framex(hair2rootvtx, vtx2framex, vtx2xyz);
    }

    fn assert_orthonormal(
        hair2rootvtx: &[usize],
        vtx2xyz: &[[f64; 3]],
        vtx2framex: &[[f64; 3]],
        tol: f64,
    ) {
        for hair in hair2rootvtx.windows(2) {
            for i_vtx in hair[0]..hair[1] - 1 {
                let z = vtx2xyz[i_vtx + 1].sub(&vtx2xyz[i_vtx]).normalize();
                assert!(z.dot(&vtx2framex[i_vtx]).abs() < tol);
                assert!((vtx2framex[i_vtx].norm() - 1.).abs() < tol);
            }
        }
    }

    /// two hairs with different numbers of vertices
    fn two_hairs() -> (Vec<usize>, Vec<[f64; 3]>, Vec<[f64; 3]>) {
        let hair0 = crate::polyline3::helix(7, 0.2, 0.2, 0.5);
        let hair1 = crate::polyline3::helix(10, 0.3, 0.3, 0.2);
        let vtx2framex = [
            crate::polyline3::vtx2framex(&hair0),
            crate::polyline3::vtx2framex(&hair1),
        ]
        .concat();
        (vec![0, 7, 17], [hair0, hair1].concat(), vtx2framex)
    }

    /// compare the gradient with the finite difference of the energy,
    /// and the hessian with the finite difference of the gradient at the rest shape,
    /// where the Gauss-Newton approximation is exact
    #[test]
    fn test_derivatives() {
        let (hair2rootvtx, vtx2xyz_ini, vtx2framex_ini) = two_hairs();
        let num_vtx = vtx2xyz_ini.len();
        let mut rng = ChaChaRng::seed_from_u64(0);
        let eval = |vtx2xyz: &[[f64; 3]], vtx2framex: &[[f64; 3]]| {
            let mut ls = LinearSystem::<f64>::new(num_vtx);
            let w = wdwddw_hair_system(
                &mut ls,
                &hair2rootvtx,
                &vtx2xyz_ini,
                &vtx2framex_ini,
                vtx2xyz,
                vtx2framex,
                1.3,
                &[0.7, 1.1, 1.9],
                &[0.; 4],
            );
            (w, ls)
        };
        let eps = 1.0e-5;
        for i_itr in 0..20 {
            let is_rest = i_itr % 2 == 0;
            let mut vtx2xyz = vtx2xyz_ini.clone();
            let mut vtx2framex = vtx2framex_ini.clone();
            if !is_rest {
                let vtx2isfix = vec![[0; 4]; num_vtx];
                perturb(
                    &mut rng,
                    &hair2rootvtx,
                    &mut vtx2xyz,
                    &mut vtx2framex,
                    &vtx2isfix,
                    0.05,
                    0.1,
                );
            }
            let dir: Vec<[f64; 4]> = (0..num_vtx)
                .map(|_| std::array::from_fn(|_| rng.random_range(-1.0..1.0)))
                .collect();
            let eval_moved = |scale: f64| {
                let (mut xyz, mut framex) = (vtx2xyz.clone(), vtx2framex.clone());
                update_solution(&hair2rootvtx, &mut xyz, &mut framex, &dir, scale);
                eval(&xyz, &framex)
            };
            let (_, ls) = eval(&vtx2xyz, &vtx2framex);
            let (wp, lsp) = eval_moved(eps);
            let (wm, lsm) = eval_moved(-eps);
            let num = (wp - wm) / (2. * eps);
            let ana = crate::vtx2xn::dot(&ls.r_vec, &dir);
            assert!((num - ana).abs() < 1.0e-6 * (1. + ana.abs()), "{num} {ana}");
            if !is_rest {
                continue;
            }
            for i_vtx in 0..num_vtx {
                let mut ana = [0.; 4];
                for (j_vtx, d) in dir.iter().enumerate() {
                    if let Some(blk) = ls.mat.block(i_vtx, j_vtx) {
                        let t = del_geo_core::matn_col_major::mult_vec(blk, d);
                        del_geo_core::vecn::add_in_place(&mut ana, &t);
                    }
                }
                if hair2rootvtx.contains(&(i_vtx + 1)) {
                    ana[3] = 0.; // dummy DoF
                }
                for i_dof in 0..4 {
                    let num = (lsp.r_vec[i_vtx][i_dof] - lsm.r_vec[i_vtx][i_dof]) / (2. * eps);
                    let ana = ana[i_dof];
                    assert!((num - ana).abs() < 1.0e-5 * (1. + ana.abs()), "{num} {ana}");
                }
            }
        }
    }

    /// solving hairs together should be the same as solving them one by one
    #[test]
    fn test_multiple_hairs() {
        let (hair2rootvtx, vtx2xyz_ini, vtx2framex_ini) = two_hairs();
        let mut vtx2isfix = vec![[0; 4]; vtx2xyz_ini.len()];
        for hair in hair2rootvtx.windows(2) {
            vtx2isfix[hair[0]] = [1; 4];
            vtx2isfix[hair[0] + 1] = [1, 1, 1, 0];
        }
        let mut vtx2xyz0 = vtx2xyz_ini.clone();
        let mut vtx2framex0 = vtx2framex_ini.clone();
        perturb(
            &mut ChaChaRng::seed_from_u64(0),
            &hair2rootvtx,
            &mut vtx2xyz0,
            &mut vtx2framex0,
            &vtx2isfix,
            0.05,
            0.1,
        );
        let solve = |hair2rootvtx: &[usize], range: std::ops::Range<usize>| {
            let mut vtx2xyz = vtx2xyz0[range.clone()].to_vec();
            let mut vtx2framex = vtx2framex0[range.clone()].to_vec();
            let hist = energy_minimization(
                hair2rootvtx,
                &mut vtx2xyz,
                &mut vtx2framex,
                &vtx2xyz_ini[range.clone()],
                &vtx2framex_ini[range.clone()],
                1.0,
                &[1.0; 3],
                &vtx2isfix[range],
                &[0.01; 4],
                5,
            )
            .unwrap();
            (vtx2xyz, hist)
        };
        let (xyz, hist) = solve(&hair2rootvtx, 0..17);
        let (xyz0, hist0) = solve(&[0, 7], 0..7);
        let (xyz1, hist1) = solve(&[0, 10], 7..17);
        for (a, b) in xyz.iter().zip(xyz0.iter().chain(&xyz1)) {
            assert!(a.sub(b).norm() < 1.0e-10);
        }
        for i in 0..hist.len() {
            assert!((hist[i] - hist0[i] - hist1[i]).abs() < 1.0e-10 * (1. + hist[i]));
        }
    }

    /// a hair goes back to the rest shape from a random configuration
    #[test]
    fn static_random_initialization() {
        let vtx2xyz_ini = crate::polyline3::helix(30, 0.2, 0.2, 0.5);
        let vtx2framex_ini = crate::polyline3::vtx2framex(&vtx2xyz_ini);
        let num_vtx = vtx2xyz_ini.len();
        let hair2rootvtx = [0, num_vtx];
        save_ribbon(
            "polyline3s__static_random_initialization__rest.obj",
            &vtx2xyz_ini,
            &vtx2framex_ini,
        );
        let mut vtx2isfix = vec![[0; 4]; num_vtx];
        vtx2isfix[0] = [1, 1, 1, 0];
        let mut vtx2xyz_def = vtx2xyz_ini.clone();
        let mut vtx2framex_def = vtx2framex_ini.clone();
        perturb(
            &mut ChaChaRng::seed_from_u64(0),
            &hair2rootvtx,
            &mut vtx2xyz_def,
            &mut vtx2framex_def,
            &vtx2isfix,
            0.5,
            0.1,
        );
        save_ribbon(
            "polyline3s__static_random_initialization__ini.obj",
            &vtx2xyz_def,
            &vtx2framex_def,
        );
        let conv_hist = energy_minimization(
            &hair2rootvtx,
            &mut vtx2xyz_def,
            &mut vtx2framex_def,
            &vtx2xyz_ini,
            &vtx2framex_ini,
            1.0,
            &[1.0; 3],
            &vtx2isfix,
            &[0.01; 4],
            20,
        )
        .unwrap();
        println!("{conv_hist:?}");
        save_ribbon(
            "polyline3s__static_random_initialization__end.obj",
            &vtx2xyz_def,
            &vtx2framex_def,
        );
        assert_eq!(vtx2xyz_def[0], vtx2xyz_ini[0]);
        assert_orthonormal(&hair2rootvtx, &vtx2xyz_def, &vtx2framex_def, 1.0e-10);
        assert!(conv_hist.windows(2).all(|w| w[1] < w[0]));
        assert!(conv_hist.last().unwrap() < &1.0e-4);
    }
}
