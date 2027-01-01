use crate::{MtlVec, MtlVecMut, Queue};
use objc2_metal::MTLCommandQueue;

pub fn gpu<T: Copy>(queue: &Queue, v: &[T]) -> MtlVecMut<T> {
    MtlVecMut::from_slice(&queue.device(), v).unwrap()
}

pub fn cpu<T: Copy>(v: &MtlVec<T>) -> Vec<T> {
    v.copy_to_host().unwrap()
}

/// check that the maximum difference is less than `tol` times the maximum magnitude of `expected`
pub fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(scale > 0. && scale.is_finite(), "scale: {scale}");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol * scale,
            "{i}: {a} {b} (scale: {scale})"
        );
    }
}

pub fn random(num: usize, seed: u64) -> Vec<f32> {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(seed);
    (0..num).map(|_| rng.random_range(-1f32..1f32)).collect()
}
