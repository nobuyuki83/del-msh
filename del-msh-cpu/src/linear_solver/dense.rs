/// Dense symmetric matrix stored in row-major order.
pub struct DenseMatrix {
    pub n: usize,
    pub ij2val: Vec<f64>,
}

impl DenseMatrix {
    /// Solves a positive definite system by Cholesky decomposition using the lower triangle.
    pub fn solve(mut self, rhs: &[f64]) -> Vec<f64> {
        let (n, a) = (self.n, &mut self.ij2val);
        for j in 0..n {
            for i in j..n {
                let sum: f64 = (0..j).map(|k| a[i * n + k] * a[j * n + k]).sum();
                a[i * n + j] -= sum;
                if i == j {
                    assert!(a[j * n + j] > 0., "the matrix is not positive definite");
                    a[j * n + j] = a[j * n + j].sqrt();
                } else {
                    a[i * n + j] /= a[j * n + j];
                }
            }
        }
        let mut x = rhs.to_vec();
        for i in 0..n {
            let sum: f64 = (0..i).map(|k| a[i * n + k] * x[k]).sum();
            x[i] = (x[i] - sum) / a[i * n + i];
        }
        for i in (0..n).rev() {
            let sum: f64 = (i + 1..n).map(|k| a[k * n + i] * x[k]).sum();
            x[i] = (x[i] - sum) / a[i * n + i];
        }
        x
    }
}
