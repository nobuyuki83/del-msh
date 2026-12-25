//! methods for 2D quad mesh

use crate::sparse_solver::sparse_square::MatrixOwned;

/// global stiffness matrix of the static linear elastic solid in the plane strain condition
///
/// No boundary condition is applied. The stiffness is per unit thickness.
///
/// * `quad2vtx` - vertex indices of each quad (counter-clockwise)
/// * `vtx2xy` - undeformed vertex positions
/// * `lambda`, `myu` - Lamé parameters
/// * `i_gauss_degree` - index of the Gaussian quadrature (`i_gauss_degree + 1` points in each axis).
///   Use 1 or larger because the 1-point quadrature has hourglass modes
pub fn stiffness_matrix_solidlinear<Real>(
    quad2vtx: &[[usize; 4]],
    vtx2xy: &[[Real; 2]],
    lambda: Real,
    myu: Real,
    i_gauss_degree: usize,
) -> MatrixOwned<[Real; 4], usize>
where
    Real: num_traits::Float + 'static,
    del_geo_core::quadrature_line::Quad<Real>: del_geo_core::quadrature_line::QuadratureLine<Real>,
{
    let (vtx2idx, idx2vtx) = crate::vtx2vtx::from_uniform_mesh(quad2vtx, vtx2xy.len(), false);
    let mut mat = MatrixOwned::<[Real; 4], usize>::from_vtx2vtx(&vtx2idx, &idx2vtx);
    let mut col2idx = Vec::<usize>::new();
    for node2vtx in quad2vtx {
        let node2xy = node2vtx.map(|i_vtx| vtx2xy[i_vtx]);
        let emat = del_geo_core::quad2::ddw_solidlinear(&node2xy, lambda, myu, i_gauss_degree);
        mat.merge(&emat, node2vtx, &mut col2idx);
    }
    mat
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tip deflection of the cantilever beam computed by the FEM.
    /// The left end is clamped and the downward shear force is distributed on the right end.
    fn cantilever_tip_deflection(
        [len, height]: [f64; 2],
        [nx, ny]: [usize; 2],
        [lambda, myu]: [f64; 2],
        force: f64,
    ) -> f64 {
        use crate::sparse_solver::sparse_ilu;
        let (quad2vtx, mut vtx2xy) = crate::quadmesh::from_grid::<f64>(nx, ny);
        for xy in vtx2xy.iter_mut() {
            *xy = [xy[0] * len / nx as f64, xy[1] * height / ny as f64];
        }
        let num_vtx = vtx2xy.len();
        let mut mat = stiffness_matrix_solidlinear(&quad2vtx, &vtx2xy, lambda, myu, 1);
        // boundary conditions
        let mut vtx2isfix = vec![[0; 2]; num_vtx];
        let mut vtx2force = vec![[0f64; 2]; num_vtx];
        for iy in 0..ny + 1 {
            vtx2isfix[iy * (nx + 1)] = [1; 2];
        }
        for iy in 0..ny {
            for i_vtx in [iy * (nx + 1) + nx, (iy + 1) * (nx + 1) + nx] {
                vtx2force[i_vtx][1] -= 0.5 * force / ny as f64;
            }
        }
        mat.set_fixed(1.0, &vtx2isfix);
        crate::vtx2xn::set_fixed(&mut vtx2force, &vtx2isfix);
        // solve the linear system
        let mut ilu = sparse_ilu::Preconditioner::<[f64; 4]>::new();
        ilu.initialize_ilu0(&mat);
        sparse_ilu::copy_value(&mut ilu, &mat);
        sparse_ilu::decompose::<f64, 2, 4>(&mut ilu).unwrap();
        let mut vtx2disp = vec![];
        let conv_ratio_tol = 1.0e-8;
        let hist = crate::sparse_solver::cg::preconditioned_conjugate_gradient(
            &mut vtx2force,
            &mut vtx2disp,
            &mut vec![],
            &mut vec![],
            conv_ratio_tol,
            1000,
            &mat,
            &ilu,
        );
        assert!(hist.last().unwrap() / hist[0] < conv_ratio_tol);
        // output the deformed mesh (the displacement is not exaggerated)
        let vtx2xyz_def: Vec<[f64; 3]> = vtx2xy
            .iter()
            .zip(&vtx2disp)
            .map(|(p, u)| [p[0] + u[0], p[1] + u[1], 0.0])
            .collect();
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out).unwrap();
        crate::io_wavefront_obj::save_quad2vtx_vtx2xyz(
            path_dir_out.join(format!("quadmesh2_cantilever_{nx}x{ny}_def.obj")),
            &quad2vtx,
            &vtx2xyz_def,
        )
        .unwrap();
        -vtx2disp[(ny / 2) * (nx + 1) + nx][1]
    }

    /// compare the bending of a cantilever with the Timoshenko beam theory
    #[test]
    fn test_cantilever_bending() {
        let (len, height) = (10.0, 1.0);
        let (young, poisson) = (1000.0, 0.3);
        let force = 0.1;
        let myu = young / (2.0 * (1.0 + poisson));
        let lambda = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
        let deflection_beam = {
            let young_plane_strain = young / (1.0 - poisson * poisson);
            let inertia = height * height * height / 12.0;
            let bending = force * len * len * len / (3.0 * young_plane_strain * inertia);
            let shear = force * len / (5.0 / 6.0 * myu * height);
            bending + shear
        };
        // relative errors of the deflection for the refined meshes
        let errs = [2, 4, 8].map(|ny| {
            let deflection =
                cantilever_tip_deflection([len, height], [10 * ny, ny], [lambda, myu], force);
            (deflection - deflection_beam).abs() / deflection_beam
        });
        println!("deflection of beam theory: {deflection_beam}, relative errors: {errs:?}");
        assert!(errs[0] > 2.5 * errs[1] && errs[1] > 2.5 * errs[2]);
        assert!(errs[2] < 0.02);
    }
}
