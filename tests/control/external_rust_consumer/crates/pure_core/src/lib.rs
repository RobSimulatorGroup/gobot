//! Pure-Rust core crate demonstrating strict isolation from `gobot` native builds.

pub fn build_diagonal_dominant_spd(dim: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0_f64; dim * dim];
    let mut x_true = vec![0.0_f64; dim];
    let mut b = vec![0.0_f64; dim];
    for i in 0..dim {
        x_true[i] = 0.2 * (i as f64) - 0.8;
        a[i * dim + i] = 6.0 + 0.15 * (i as f64);
        if i + 1 < dim {
            a[(i + 1) * dim + i] = -0.5;
            a[i * dim + (i + 1)] = -0.5;
        }
    }
    for r in 0..dim {
        let mut acc = 0.0;
        for c in 0..dim {
            acc += a[c * dim + r] * x_true[c];
        }
        b[r] = acc;
    }
    (a, b, x_true)
}
