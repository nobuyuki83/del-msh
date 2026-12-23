//! methods related to 2D polyline

/// length of each edge
pub fn edge2length<T>(vtx2xy: &[[T; 2]]) -> Vec<T>
where
    T: num_traits::Float,
{
    vtx2xy
        .windows(2)
        .map(|p| del_geo_core::edge2::length(&p[0], &p[1]))
        .collect()
}

/// 2D elastic rod whose rest shape is straight
///
/// The total energy is the sum of
/// - `0.5 * stiff_stretch * (l - l0)^2` for each edge
/// - `0.5 * stiff_bend * tan(theta/2)^2` for each interior vertex (`theta` is the turning angle)
/// - `-f * x` for each vertex (dead load)
///
/// To approximate a continuous rod with the axial rigidity `EA` and the flexural rigidity `EI`
/// using the edges of the length `l`, set `stiff_stretch = EA / l` and `stiff_bend = 4 * EI / l`.
#[derive(Clone, Debug)]
pub struct ElasticRod<T> {
    /// rest length of the edges
    pub edge2len: Vec<T>,
    pub stiff_stretch: T,
    pub stiff_bend: T,
    /// external force on the vertices
    pub vtx2force: Vec<[T; 2]>,
}

/// linear system for the 2D rod
pub type LinearSystem<T> = crate::sparse_solver::pentadiagonal::LinearSystem<T, 2, 4>;

impl<T> ElasticRod<T>
where
    T: num_traits::Float,
{
    /// add the hessian and the negative gradient of the energy to the linear system
    /// # return
    /// `(elastic energy, potential energy of the external force)`
    pub fn merge(&self, ls: &mut LinearSystem<T>, vtx2xy: &[[T; 2]]) -> (T, T) {
        use del_geo_core::vec2::Vec2;
        let num_vtx = vtx2xy.len();
        assert!(num_vtx >= 3);
        assert_eq!(self.edge2len.len(), num_vtx - 1);
        assert_eq!(self.vtx2force.len(), num_vtx);
        assert_eq!(ls.mat.num_blk(), num_vtx);
        let half = T::one() / (T::one() + T::one());
        let num_elem = num_vtx - 2;
        let mut w_elastic = T::zero();
        for i in 0..num_elem {
            // an interior edge is shared by two elements, so its stiffness is split into halves
            let is_end = [i == 0, i + 1 == num_elem];
            let edge2stiff = is_end.map(|b| self.stiff_stretch * if b { T::one() } else { half });
            let (w, dw, ddw) = del_geo_core::edge2::wdwddw_elastic_rod(
                &[vtx2xy[i], vtx2xy[i + 1], vtx2xy[i + 2]],
                &[self.edge2len[i], self.edge2len[i + 1]],
                &edge2stiff,
                self.stiff_bend,
            );
            w_elastic = w_elastic + w;
            ls.mat.merge(&ddw, &[i, i + 1, i + 2]);
            for (r, dw) in ls.r_vec[i..i + 3].iter_mut().zip(&dw) {
                r.sub_in_place(dw);
            }
        }
        let mut w_external = T::zero();
        for ((xy, f), r) in vtx2xy.iter().zip(&self.vtx2force).zip(&mut ls.r_vec) {
            w_external = w_external - f.dot(xy);
            r.add_in_place(f);
        }
        (w_elastic, w_external)
    }

    /// find the static equilibrium by minimizing the energy
    /// with the damped Gauss-Newton (Levenberg-Marquardt) method
    /// * `vtx2xy` - input: initial guess, output: deformed shape.
    ///   The fixed DoFs stay at their input positions
    /// * `vtx2isfix` - the DoF is fixed if the flag is not zero
    /// * `tol_force` - converged if the norm of the unbalanced force on the free DoFs is below this
    ///
    /// # return
    /// history of the norm of the unbalanced force (initial value and the value after each iteration).
    /// It has converged if the last value is not larger than `tol_force`
    pub fn minimize_energy(
        &self,
        vtx2xy: &mut [[T; 2]],
        vtx2isfix: &[[i32; 2]],
        tol_force: T,
        max_iter: usize,
    ) -> Vec<T> {
        assert_eq!(vtx2isfix.len(), vtx2xy.len());
        let ten = T::from(10).unwrap();
        let damp_min = T::epsilon();
        let damp_max = T::one() / T::epsilon();
        let mut ls = LinearSystem::<T>::new(vtx2xy.len());
        ls.blk2isfix.copy_from_slice(vtx2isfix);
        let mut cur = self.evaluate(&mut ls, vtx2xy);
        let mut hist = vec![cur.force];
        let mut damp = T::from(1.0e-3).unwrap(); // relative to the largest diagonal component
        let mut vtx2xy_new = vtx2xy.to_vec();
        for _iter in 0..max_iter {
            if cur.force <= tol_force || damp > damp_max {
                break;
            }
            let dia_max = (0..vtx2xy.len())
                .filter_map(|i| ls.mat.block(i, i))
                .fold(T::zero(), |a, m| a.max(m[0]).max(m[3]));
            for i_vtx in 0..vtx2xy.len() {
                for i_dim in 0..2 {
                    ls.mat.add_value_to_diagonal(i_vtx, i_dim, damp * dia_max);
                }
            }
            let is_solved = ls.solve().is_ok();
            if is_solved {
                vtx2xy_new.copy_from_slice(vtx2xy);
                crate::vtx2xn::add_scaled_vector(&mut vtx2xy_new, T::one(), &ls.x_vec);
                let new = self.evaluate(&mut ls, &vtx2xy_new);
                if new.is_better_than(&cur) {
                    vtx2xy.copy_from_slice(&vtx2xy_new);
                    cur = new;
                    hist.push(cur.force);
                    damp = (damp / ten).max(damp_min);
                    continue;
                }
            }
            // reject the step
            damp = damp * ten;
            hist.push(cur.force);
            self.evaluate(&mut ls, vtx2xy);
        }
        hist
    }

    /// set up the linear system at the given shape
    fn evaluate(&self, ls: &mut LinearSystem<T>, vtx2xy: &[[T; 2]]) -> State<T> {
        ls.begin_merge();
        let (w_elastic, w_external) = self.merge(ls, vtx2xy);
        crate::sparse_solver::sparse_square::set_fix_dof_to_rhs_vector(
            &mut ls.r_vec,
            &ls.blk2isfix,
        );
        State {
            energy: w_elastic + w_external,
            energy_scale: w_elastic + w_external.abs(),
            force: crate::vtx2xn::dot(&ls.r_vec, &ls.r_vec).sqrt(),
        }
    }
}

struct State<T> {
    energy: T,
    /// magnitude of the energy without cancellation, used to estimate the round-off error
    energy_scale: T,
    /// norm of the unbalanced force
    force: T,
}

impl<T: num_traits::Float> State<T> {
    /// `false` if the energy is NaN
    fn is_better_than(&self, old: &Self) -> bool {
        if self.energy < old.energy {
            return true;
        }
        // near the minimum, the decrease of the energy is hidden by the round-off error
        let eps = T::from(100).unwrap() * T::epsilon() * old.energy_scale;
        self.energy <= old.energy + eps && self.force < old.force
    }
}

#[cfg(test)]
mod tests {
    use super::{edge2length, ElasticRod, LinearSystem};

    fn straight(num_vtx: usize, len: f64) -> Vec<[f64; 2]> {
        (0..num_vtx).map(|i| [i as f64 * len, 0.0]).collect()
    }

    /// (energy, negative gradient)
    fn energy_and_force(rod: &ElasticRod<f64>, vtx2xy: &[[f64; 2]]) -> (f64, Vec<[f64; 2]>) {
        let mut ls = LinearSystem::<f64>::new(vtx2xy.len());
        let (w0, w1) = rod.merge(&mut ls, vtx2xy);
        (w0 + w1, ls.r_vec)
    }

    #[test]
    fn energy_and_gradient() {
        let vtx2xy = [[0.0, 0.1], [1.0, 0.0], [1.7, 0.9], [2.9, 0.8], [3.1, 2.0]];
        for num_vtx in 3..=5 {
            let vtx2xy = &vtx2xy[..num_vtx];
            let rod = ElasticRod {
                edge2len: vec![0.9, 1.3, 1.0, 1.1][..num_vtx - 1].to_vec(),
                stiff_stretch: 3.0,
                stiff_bend: 2.0,
                vtx2force: vec![[0.3, -0.2]; num_vtx],
            };
            let (w, r) = energy_and_force(&rod, vtx2xy);
            // every edge is counted exactly once
            let mut w_trg = 0.0;
            for (l, l0) in edge2length(vtx2xy).iter().zip(&rod.edge2len) {
                w_trg += 0.5 * 3.0 * (l - l0).powi(2);
            }
            for p in vtx2xy.windows(3) {
                use del_geo_core::vec2::Vec2;
                let theta = p[1].sub(&p[0]).angle_between_two_vecs(&p[2].sub(&p[1]));
                w_trg += 0.5 * 2.0 * (theta * 0.5).tan().powi(2);
            }
            w_trg -= vtx2xy.iter().map(|p| 0.3 * p[0] - 0.2 * p[1]).sum::<f64>();
            assert!((w - w_trg).abs() < 1.0e-12);
            let eps = 1.0e-5;
            for i_vtx in 0..num_vtx {
                for i_dim in 0..2 {
                    let [wp, wm] = [eps, -eps].map(|d| {
                        let mut p = vtx2xy.to_vec();
                        p[i_vtx][i_dim] += d;
                        energy_and_force(&rod, &p).0
                    });
                    assert!(((wm - wp) / (2.0 * eps) - r[i_vtx][i_dim]).abs() < 1.0e-8);
                }
            }
        }
    }

    /// small deflection of a cantilever with a load on the tip
    #[test]
    fn cantilever_small_deflection() {
        let num_vtx = 21;
        let (elen, ei, force) = (0.1, 2.0, 1.0e-5);
        let mut vtx2xy = straight(num_vtx, elen);
        let mut rod = ElasticRod {
            edge2len: edge2length(&vtx2xy),
            stiff_stretch: 1.0e4,
            stiff_bend: 4.0 * ei / elen,
            vtx2force: vec![[0.0; 2]; num_vtx],
        };
        rod.vtx2force[num_vtx - 1] = [0.0, -force];
        let mut vtx2isfix = vec![[0; 2]; num_vtx];
        vtx2isfix[0] = [1; 2];
        vtx2isfix[1] = [1; 2];
        let hist = rod.minimize_energy(&mut vtx2xy, &vtx2isfix, 1.0e-11, 100);
        println!("cantilever small: {} iterations", hist.len() - 1);
        assert!(*hist.last().unwrap() <= 1.0e-11, "{hist:?}");
        // the bending moment at k-th vertex from the tip is `force * k * elen`,
        // sum up the deflections caused by the turning angle `moment * elen / ei`
        let m = (num_vtx - 2) as f64;
        let y_trg = -force * elen.powi(3) / ei * m * (m + 1.0) * (2.0 * m + 1.0) / 6.0;
        let y = vtx2xy[num_vtx - 1][1];
        assert!((y / y_trg - 1.0).abs() < 1.0e-5, "{y} {y_trg}");
    }

    /// large deformations. The result needs to be a local minimum satisfying the constraint
    #[test]
    fn large_deformation() {
        let num_vtx = 31;
        let elen = 1.0 / (num_vtx - 1) as f64;
        let rest = straight(num_vtx, elen);
        let clamp_left = {
            let mut a = vec![[0; 2]; num_vtx];
            a[0] = [1; 2];
            a[1] = [1; 2];
            a
        };
        let clamp_both = {
            let mut a = clamp_left.clone();
            a[num_vtx - 2] = [1; 2];
            a[num_vtx - 1] = [1; 2];
            a
        };
        let pin_left = {
            let mut a = vec![[0; 2]; num_vtx];
            a[0] = [1; 2];
            a
        };
        // buckling: the right end is pushed to the left by 30%
        let buckled: Vec<[f64; 2]> = rest
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let i = i.clamp(1, num_vtx - 2) - 1;
                let t = i as f64 / (num_vtx - 3) as f64;
                let y = 0.2 * (std::f64::consts::PI * t).sin().powi(2);
                [p[0] - 0.3 * t, y]
            })
            .collect();
        for (name, isfix, ini, gravity) in [
            ("cantilever", &clamp_left, &rest, 20.0),
            ("buckling", &clamp_both, &buckled, 0.0),
            ("pendulum", &pin_left, &rest, 1.0),
        ] {
            let rod = ElasticRod {
                edge2len: edge2length(&rest),
                stiff_stretch: 1.0e3 / elen,
                stiff_bend: 4.0 / elen,
                vtx2force: vec![[0.0, -gravity * elen]; num_vtx],
            };
            let mut vtx2xy = ini.clone();
            let hist = rod.minimize_energy(&mut vtx2xy, isfix, 1.0e-8, 1000);
            println!(
                "{name}: {} iterations, tip {:?}, middle {:?}",
                hist.len() - 1,
                vtx2xy[num_vtx - 1],
                vtx2xy[num_vtx / 2]
            );
            assert!(*hist.last().unwrap() <= 1.0e-8, "{name} {:?}", hist.last());
            let (w0, force) = energy_and_force(&rod, &vtx2xy);
            for i_vtx in 0..num_vtx {
                for i_dim in 0..2 {
                    if isfix[i_vtx][i_dim] != 0 {
                        assert_eq!(vtx2xy[i_vtx][i_dim], ini[i_vtx][i_dim]);
                        continue;
                    }
                    assert!(force[i_vtx][i_dim].abs() < 1.0e-7);
                    for d in [1.0e-4, -1.0e-4] {
                        let mut p = vtx2xy.clone();
                        p[i_vtx][i_dim] += d;
                        assert!(energy_and_force(&rod, &p).0 > w0);
                    }
                }
            }
            match name {
                "cantilever" => assert!(vtx2xy[num_vtx - 1][1] < -0.5),
                "buckling" => assert!(vtx2xy[num_vtx / 2][1] > 0.2),
                _ => {
                    // hanging straight down
                    assert!(vtx2xy.iter().all(|p| p[0].abs() < 1.0e-5));
                    assert!(vtx2xy[num_vtx - 1][1] < -1.0);
                }
            }
        }
    }

    #[test]
    fn single_precision() {
        let num_vtx = 11;
        let mut vtx2xy: Vec<[f32; 2]> = (0..num_vtx).map(|i| [i as f32 * 0.1, 0.0]).collect();
        let rod = ElasticRod::<f32> {
            edge2len: edge2length(&vtx2xy),
            stiff_stretch: 1.0e3,
            stiff_bend: 40.0,
            vtx2force: vec![[0.0, -0.5]; num_vtx],
        };
        let mut vtx2isfix = vec![[0; 2]; num_vtx];
        vtx2isfix[0] = [1; 2];
        vtx2isfix[1] = [1; 2];
        let hist = rod.minimize_energy(&mut vtx2xy, &vtx2isfix, 1.0e-2, 100);
        println!("single precision: {hist:?}");
        assert!(*hist.last().unwrap() <= 1.0e-2);
        assert!(vtx2xy[num_vtx - 1][1] < -0.1);
    }
}
