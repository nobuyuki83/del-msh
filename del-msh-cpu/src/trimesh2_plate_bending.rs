//! linear static bending of thick (Reissner-Mindlin theory) and thin (Kirchhoff theory) plates
//! on a 2D triangle mesh
//!
//! See [`crate::trimesh3_shell`] for the shells under large deformation.

use crate::sparse_solver::sparse_square::MatrixOwned;

/// assemble the global stiffness matrix from the element stiffness matrices
///
/// * `tri2vtx` - vertex indices of each triangle
/// * `vtx2xy` - undeformed vertex positions
/// * `node2xy_to_emat` - element stiffness matrix for the undeformed node positions
fn assemble_stiffness_matrix<Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xy: &[[Real; 2]],
    node2xy_to_emat: impl Fn(&[[Real; 2]; 3]) -> [[[Real; 9]; 3]; 3],
) -> MatrixOwned<[Real; 9], usize>
where
    Real: num_traits::Float,
{
    let (vtx2idx, idx2vtx) = crate::vtx2vtx::from_uniform_mesh(tri2vtx, vtx2xy.len(), false);
    let mut mat = MatrixOwned::<[Real; 9], usize>::from_vtx2vtx(&vtx2idx, &idx2vtx);
    let mut col2idx = Vec::<usize>::new();
    for node2vtx in tri2vtx {
        let emat = node2xy_to_emat(&node2vtx.map(|i_vtx| vtx2xy[i_vtx]));
        mat.merge(&emat, node2vtx, &mut col2idx);
    }
    mat
}

/// global stiffness matrix of the plate bending using the MITC3 element
///
/// Each vertex has three degrees of freedom `[w, rx, ry]`: the displacement in the z-direction and
/// the rotations around the x- and y-axes (see [`del_geo_core::tri2_mitc`]).
/// No boundary condition is applied.
///
/// * `tri2vtx` - vertex indices of each triangle (counter-clockwise)
/// * `vtx2xy` - undeformed vertex positions
/// * `thick` - thickness of the plate
/// * `lambda`, `myu` - Lamé parameters. The stress in the thickness direction is not condensed,
///   and the shear correction factor is not applied
pub fn stiffness_matrix_mitc3_plate_bending<Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xy: &[[Real; 2]],
    thick: Real,
    lambda: Real,
    myu: Real,
) -> MatrixOwned<[Real; 9], usize>
where
    Real: num_traits::Float,
{
    // the hessian is constant because the energy is quadratic
    let node2disp = [[Real::zero(); 3]; 3];
    assemble_stiffness_matrix(tri2vtx, vtx2xy, |node2xy| {
        del_geo_core::tri2_mitc::wdwddw_plate_bending(node2xy, &node2disp, thick, lambda, myu).2
    })
}

/// global stiffness matrix of the plate bending using the DKT (Discrete Kirchhoff Triangle) element
///
/// The degrees of freedom are the same as [`stiffness_matrix_mitc3_plate_bending`].
/// The transverse shear deformation is ignored, so this is for a thin plate
/// (see [`del_geo_core::tri2_dkt`]).
/// No boundary condition is applied.
///
/// * `tri2vtx` - vertex indices of each triangle (counter-clockwise)
/// * `vtx2xy` - undeformed vertex positions
/// * `thick` - thickness of the plate
/// * `young` - Young's modulus
/// * `poisson` - Poisson's ratio (plane stress is assumed)
pub fn stiffness_matrix_dkt_plate_bending<Real>(
    tri2vtx: &[[usize; 3]],
    vtx2xy: &[[Real; 2]],
    thick: Real,
    young: Real,
    poisson: Real,
) -> MatrixOwned<[Real; 9], usize>
where
    Real: num_traits::Float,
{
    // the hessian is constant because the energy is quadratic
    let node2disp = [[Real::zero(); 3]; 3];
    assemble_stiffness_matrix(tri2vtx, vtx2xy, |node2xy| {
        del_geo_core::tri2_dkt::wdwddw_plate_bending(node2xy, &node2disp, thick, young, poisson).2
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tip deflection of the cantilever computed by the FEM.
    /// The edge at `x = 0` is clamped and the downward force is distributed on the edge at `x = len`.
    ///
    /// * `stiffness_matrix` - function to compute the stiffness matrix from `tri2vtx` and `vtx2xy`
    /// * `name` - name of the output file
    fn cantilever_tip_deflection(
        [len, width]: [f64; 2],
        [nx, ny]: [usize; 2],
        force: f64,
        stiffness_matrix: impl Fn(&[[usize; 3]], &[[f64; 2]]) -> MatrixOwned<[f64; 9], usize>,
        name: &str,
    ) -> f64 {
        use crate::sparse_solver::sparse_ilu;
        let (quad2vtx, mut vtx2xy) = crate::quadmesh::from_grid::<f64>(nx, ny);
        let tri2vtx = crate::tri2vtx::from_quad_mesh(&quad2vtx);
        for xy in vtx2xy.iter_mut() {
            *xy = [xy[0] * len / nx as f64, xy[1] * width / ny as f64];
        }
        let num_vtx = vtx2xy.len();
        let mut mat = stiffness_matrix(&tri2vtx, &vtx2xy);
        // boundary conditions
        let mut vtx2isfix = vec![[0; 3]; num_vtx];
        let mut vtx2force = vec![[0f64; 3]; num_vtx];
        for iy in 0..ny + 1 {
            vtx2isfix[iy * (nx + 1)] = [1; 3];
        }
        for iy in 0..ny {
            for i_vtx in [iy * (nx + 1) + nx, (iy + 1) * (nx + 1) + nx] {
                vtx2force[i_vtx][0] -= 0.5 * force / ny as f64;
            }
        }
        mat.set_fixed(1.0, &vtx2isfix);
        crate::vtx2xn::set_fixed(&mut vtx2force, &vtx2isfix);
        // solve the linear system
        let mut ilu = sparse_ilu::Preconditioner::<[f64; 9]>::new();
        ilu.initialize_ilu0(&mat);
        sparse_ilu::copy_value(&mut ilu, &mat);
        sparse_ilu::decompose::<f64, 3, 9>(&mut ilu).unwrap();
        let mut vtx2disp = vec![];
        let conv_ratio_tol = 1.0e-8;
        let hist = crate::sparse_solver::cg::preconditioned_conjugate_gradient(
            &mut vtx2force,
            &mut vtx2disp,
            &mut vec![],
            &mut vec![],
            conv_ratio_tol,
            10000,
            &mat,
            &ilu,
        );
        assert!(hist.last().unwrap() / hist[0] < conv_ratio_tol);
        // output the deformed mid-surface (the displacement is not exaggerated)
        let vtx2xyz_def: Vec<[f64; 3]> = vtx2xy
            .iter()
            .zip(&vtx2disp)
            .map(|(p, u)| [p[0], p[1], u[0]])
            .collect();
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out).unwrap();
        crate::io_wavefront_obj::save_tri2vtx_vtx2xyz(
            path_dir_out.join(format!(
                "trimesh2_plate_bending_cantilever_{name}_{nx}x{ny}_def.obj"
            )),
            &tri2vtx,
            &vtx2xyz_def,
        )
        .unwrap();
        -vtx2disp[(ny / 2) * (nx + 1) + nx][0]
    }

    /// compare the bending of a cantilever with the Timoshenko beam theory from thin to thick shells
    #[test]
    fn test_cantilever_bending_mitc3() {
        let (len, width) = (10.0, 2.0);
        // The Poisson's ratio is zero such that the beam theory is the exact solution of the plate
        let (lambda, myu) = (0.0, 500.0);
        let young = 2.0 * myu;
        for thick in [0.1, 1.0, 5.0] {
            // deflections by the bending and by the transverse shear for the unit force
            let inertia = width * thick * thick * thick / 12.0;
            let bending = len * len * len / (3.0 * young * inertia);
            // the shear correction factor is one, which is the same as the element
            let shear = len / (myu * width * thick);
            // the deflection in the beam theory is one for this force
            let force = 1.0 / (bending + shear);
            // relative errors of the deflection for the refined meshes
            let errs = [2, 4, 8].map(|ny| {
                let deflection = cantilever_tip_deflection(
                    [len, width],
                    [5 * ny, ny],
                    force,
                    |tri2vtx, vtx2xy| {
                        stiffness_matrix_mitc3_plate_bending(tri2vtx, vtx2xy, thick, lambda, myu)
                    },
                    &format!("mitc3_thick{thick}"),
                );
                (deflection - 1.0).abs()
            });
            let shear_ratio = shear * force;
            println!("thickness: {thick}, shear ratio: {shear_ratio}, relative errors: {errs:?}");
            assert!(errs[0] > 2.5 * errs[1] && errs[1] > 2.5 * errs[2]);
            assert!(errs[2] < 0.01);
            if thick == 5.0 {
                // the deflection by the transverse shear is captured for the thick shell
                assert!(errs[2] < 0.1 * shear_ratio);
            }
        }
    }

    /// Solve the same problem as [`test_cantilever_bending_mitc3`] by the DKT element.
    /// The result is compared with the Euler-Bernoulli beam theory, i.e., without the shear
    #[test]
    fn test_cantilever_bending_dkt() {
        let (len, width) = (10.0, 2.0);
        let (young, poisson) = (1000.0, 0.0);
        let myu = 0.5 * young;
        for thick in [0.1, 1.0, 5.0] {
            // deflections by the bending and by the transverse shear for the unit force
            let inertia = width * thick * thick * thick / 12.0;
            let bending = len * len * len / (3.0 * young * inertia);
            let shear = len / (myu * width * thick);
            // the deflection in the Timoshenko beam theory is one for this force
            let force = 1.0 / (bending + shear);
            let deflections = [2, 4, 8].map(|ny| {
                cantilever_tip_deflection(
                    [len, width],
                    [5 * ny, ny],
                    force,
                    |tri2vtx, vtx2xy| {
                        stiffness_matrix_dkt_plate_bending(tri2vtx, vtx2xy, thick, young, poisson)
                    },
                    &format!("dkt_thick{thick}"),
                )
            });
            let errs_bernoulli = deflections.map(|d| (d / (bending * force) - 1.0).abs());
            let errs_timoshenko = deflections.map(|d| (d - 1.0).abs());
            println!(
                "thickness: {thick}, shear ratio: {}, relative errors: \
                 {errs_bernoulli:?} (Euler-Bernoulli), {errs_timoshenko:?} (Timoshenko)",
                shear * force
            );
            assert!(errs_bernoulli[0] > 2.5 * errs_bernoulli[1]);
            assert!(errs_bernoulli[1] > 2.5 * errs_bernoulli[2]);
            assert!(errs_bernoulli[2] < 1.0e-4);
            // the deflection by the transverse shear is missing, which matters for the thick shell
            assert!((errs_timoshenko[2] - shear * force).abs() < 1.0e-4);
        }
    }
}
