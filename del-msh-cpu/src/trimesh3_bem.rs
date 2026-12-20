pub fn eval_kelvinlet_bruteforce<T>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[T; 3]],
    vtx2rhs: &[[T; 3]],
    wtx2xyz: &[[T; 3]],
    wtx2lhs: &mut [[T; 3]],
    mu: T,
    nu: T,
) where
    T: num_traits::Float + num_traits::FloatConst + Send + Sync,
{
    assert_eq!(vtx2rhs.len(), vtx2xyz.len());
    assert_eq!(wtx2lhs.len(), wtx2xyz.len());
    let eval_one = |xyz_wtx: &[T; 3]| {
        let mut acc = [T::zero(); 3];
        tri2vtx
            .iter()
            .map(|node2vtx| {
                let node2xyz = [
                    vtx2xyz[node2vtx[0]],
                    vtx2xyz[node2vtx[1]],
                    vtx2xyz[node2vtx[2]],
                ];
                let node2rhs = [
                    vtx2rhs[node2vtx[0]],
                    vtx2rhs[node2vtx[1]],
                    vtx2rhs[node2vtx[2]],
                ];
                del_geo_core::tri3_kelvinlet::eval_lhs_triangle_kelvinlet(
                    &node2xyz, &node2rhs, xyz_wtx, mu, nu,
                )
            })
            .for_each(|lhs_wtx| del_geo_core::vec3::add_in_place(&mut acc, &lhs_wtx));
        acc
    };
    use rayon::prelude::*;
    wtx2lhs
        .par_iter_mut()
        .zip(wtx2xyz.par_iter())
        .for_each(|(lhs, xyz_wtx)| {
            *lhs = eval_one(xyz_wtx);
        });
}

/// Multipole data of a BVH node: the force density integrated over the triangles in the node.
#[derive(Clone, Copy, Debug)]
struct KelvinletMoment<T> {
    /// total area
    area: T,
    /// area-weighted center of the triangles
    center: [T; 3],
    /// radius of the sphere around `center` enclosing all the triangles
    radius: T,
    /// zeroth moment `\int f(y) dA`
    force: [T; 3],
    /// first moment `\int f(y) (y - center)^T dA`, `dipole[j][l]` for force `j` and position `l`
    dipole: [[T; 3]; 3],
}

fn kelvinlet_moments<T, Index>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[T; 3]],
    vtx2rhs: &[[T; 3]],
    node2tri_btree: &[[Index; 3]],
    i_node: usize,
    node2moment: &mut [KelvinletMoment<T>],
) where
    T: num_traits::Float,
    Index: num_traits::PrimInt + num_traits::AsPrimitive<usize>,
{
    use del_geo_core::vec3;
    let zero = T::zero();
    let one = T::one();
    let three = one + one + one;
    let twelve = three + three + three + three;
    if node2tri_btree[i_node][2] == Index::max_value() {
        // leaf node
        let node2vtx = tri2vtx[node2tri_btree[i_node][1].as_()];
        let p = node2vtx.map(|i_vtx| vtx2xyz[i_vtx]);
        let area = del_geo_core::tri3::area(&p[0], &p[1], &p[2]);
        let sum = vec3::add(&vec3::add(&p[0], &p[1]), &p[2]);
        let center = vec3::scale(&sum, one / three);
        let radius = p
            .iter()
            .map(|q| vec3::distance(q, &center))
            .fold(zero, T::max);
        let mut force = [zero; 3];
        let mut dipole = [[zero; 3]; 3];
        for i_corner in 0..3 {
            let rhs = &vtx2rhs[node2vtx[i_corner]];
            // \int phi_i dA = A/3, \int phi_i (y - c) dA = A/12 (p_0 + p_1 + p_2 + p_i) - A/3 c
            let d = vec3::scale(&vec3::sub(&p[i_corner], &center), area / twelve);
            for j in 0..3 {
                force[j] = force[j] + rhs[j] * area / three;
                for l in 0..3 {
                    dipole[j][l] = dipole[j][l] + rhs[j] * d[l];
                }
            }
        }
        node2moment[i_node] = KelvinletMoment {
            area,
            center,
            radius,
            force,
            dipole,
        };
        return;
    }
    let i_child: [usize; 2] = [
        node2tri_btree[i_node][1].as_(),
        node2tri_btree[i_node][2].as_(),
    ];
    for &i_child in i_child.iter() {
        kelvinlet_moments(
            tri2vtx,
            vtx2xyz,
            vtx2rhs,
            node2tri_btree,
            i_child,
            node2moment,
        );
    }
    let m = i_child.map(|i| node2moment[i]);
    let area = m[0].area + m[1].area;
    let center = if area > zero {
        vec3::scale(
            &vec3::add(
                &vec3::scale(&m[0].center, m[0].area),
                &vec3::scale(&m[1].center, m[1].area),
            ),
            one / area,
        )
    } else {
        vec3::scale(&vec3::add(&m[0].center, &m[1].center), one / (one + one))
    };
    let radius = m
        .iter()
        .map(|mk| vec3::distance(&mk.center, &center) + mk.radius)
        .fold(zero, T::max);
    let force = vec3::add(&m[0].force, &m[1].force);
    // shift the first moments of the children to the new center
    let d = m.map(|mk| vec3::sub(&mk.center, &center));
    let dipole = std::array::from_fn(|j| {
        std::array::from_fn(|l| {
            m[0].dipole[j][l]
                + m[0].force[j] * d[0][l]
                + m[1].dipole[j][l]
                + m[1].force[j] * d[1][l]
        })
    });
    node2moment[i_node] = KelvinletMoment {
        area,
        center,
        radius,
        force,
        dipole,
    };
}

/// Barnes-Hut accelerated version of [`eval_kelvinlet_bruteforce`]
///
/// * `node2tri_btree` - BVH over the triangles with the root at 0 (`[parent, child0, child1]`,
///   leaf if `child1 == Index::max_value()` and then `child0` is the triangle index),
///   e.g., `bvhnodes_topdown_trimesh3::from_triangle_mesh` or `bvhnodes_morton`
/// * `theta` - opening angle. A node is approximated by its multipole (monopole + dipole) if
///   `radius < theta * distance`. `theta == 0` gives the exact result.
#[allow(clippy::too_many_arguments)]
pub fn eval_kelvinlet_barnes_hut<T, Index>(
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[T; 3]],
    vtx2rhs: &[[T; 3]],
    wtx2xyz: &[[T; 3]],
    wtx2lhs: &mut [[T; 3]],
    mu: T,
    nu: T,
    node2tri_btree: &[[Index; 3]],
    theta: T,
) where
    T: num_traits::Float + num_traits::FloatConst + Send + Sync,
    Index: num_traits::PrimInt + num_traits::AsPrimitive<usize> + Sync,
{
    assert_eq!(vtx2rhs.len(), vtx2xyz.len());
    assert_eq!(wtx2lhs.len(), wtx2xyz.len());
    if tri2vtx.is_empty() {
        wtx2lhs.fill([T::zero(); 3]);
        return;
    }
    assert_eq!(node2tri_btree.len(), tri2vtx.len() * 2 - 1);
    let mut node2moment = vec![
        KelvinletMoment {
            area: T::zero(),
            center: [T::zero(); 3],
            radius: T::zero(),
            force: [T::zero(); 3],
            dipole: [[T::zero(); 3]; 3],
        };
        node2tri_btree.len()
    ];
    kelvinlet_moments(
        tri2vtx,
        vtx2xyz,
        vtx2rhs,
        node2tri_btree,
        0,
        &mut node2moment,
    );
    let eval_one = |xyz_wtx: &[T; 3]| {
        let mut acc = [T::zero(); 3];
        let mut stack = vec![0usize];
        while let Some(i_node) = stack.pop() {
            let m = &node2moment[i_node];
            let dist = del_geo_core::edge3::length(xyz_wtx, &m.center);
            if m.radius < theta * dist {
                // far enough
                let lhs = del_geo_core::point3_kelvinlet::eval_lhs_point_kelvinlet_with_dipole(
                    &m.center, &m.force, &m.dipole, xyz_wtx, mu, nu,
                );
                del_geo_core::vec3::add_in_place(&mut acc, &lhs);
                continue;
            }
            if node2tri_btree[i_node][2] == Index::max_value() {
                // leaf node
                let node2vtx = tri2vtx[node2tri_btree[i_node][1].as_()];
                let node2xyz = node2vtx.map(|i_vtx| vtx2xyz[i_vtx]);
                let node2rhs = node2vtx.map(|i_vtx| vtx2rhs[i_vtx]);
                let lhs = del_geo_core::tri3_kelvinlet::eval_lhs_triangle_kelvinlet(
                    &node2xyz, &node2rhs, xyz_wtx, mu, nu,
                );
                del_geo_core::vec3::add_in_place(&mut acc, &lhs);
                continue;
            }
            stack.push(node2tri_btree[i_node][1].as_());
            stack.push(node2tri_btree[i_node][2].as_());
        }
        acc
    };
    use rayon::prelude::*;
    wtx2lhs
        .par_iter_mut()
        .zip(wtx2xyz.par_iter())
        .for_each(|(lhs, xyz_wtx)| {
            *lhs = eval_one(xyz_wtx);
        });
}

#[test]
fn test_eval_kelvinlet_barnes_hut() {
    let crate::trimesh3::TriMesh3Owned { tri2vtx, vtx2xyz } =
        crate::trimesh3_primitive::sphere_yup::<usize, f64>(1.0, 32, 32);
    let vtx2rhs: Vec<[f64; 3]> = vtx2xyz
        .iter()
        .map(|p| [p[1] * p[2] + 0.3, (3. * p[0]).sin(), p[0] - 0.5 * p[2]])
        .collect();
    // points both on and off the surface
    let wtx2xyz: Vec<[f64; 3]> = vtx2xyz
        .iter()
        .step_by(7)
        .copied()
        .chain(vtx2xyz.iter().step_by(11).map(|p| p.map(|v| v * 1.7)))
        .collect();
    let node2tri_btree = crate::bvhnodes_topdown_trimesh3::from_triangle_mesh(&tri2vtx, &vtx2xyz);
    let (mu, nu) = (1.3, 0.3);
    let mut wtx2lhs0 = vec![[0f64; 3]; wtx2xyz.len()];
    eval_kelvinlet_bruteforce(
        &tri2vtx,
        &vtx2xyz,
        &vtx2rhs,
        &wtx2xyz,
        &mut wtx2lhs0,
        mu,
        nu,
    );
    let max_norm = wtx2lhs0
        .iter()
        .map(del_geo_core::vec3::norm)
        .fold(0., f64::max);
    let max_err = |theta: f64| {
        let mut wtx2lhs1 = vec![[0f64; 3]; wtx2xyz.len()];
        eval_kelvinlet_barnes_hut(
            &tri2vtx,
            &vtx2xyz,
            &vtx2rhs,
            &wtx2xyz,
            &mut wtx2lhs1,
            mu,
            nu,
            &node2tri_btree,
            theta,
        );
        wtx2lhs0
            .iter()
            .zip(wtx2lhs1.iter())
            .map(|(a, b)| del_geo_core::edge3::length(a, b))
            .fold(0., f64::max)
            / max_norm
    };
    assert!(max_err(0.0) < 1.0e-12);
    let err_coarse = max_err(0.5);
    let err_fine = max_err(0.2);
    dbg!(err_coarse, err_fine);
    assert!(err_fine < err_coarse);
    assert!(err_fine < 2.0e-3);
}
