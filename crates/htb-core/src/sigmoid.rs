//! Numerically stable logistic sigmoid and its Wilson-Cowan variant.

/// Logistic function `1 / (1 + exp(-z))`, evaluated without overflow.
pub fn logistic(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Wilson-Cowan response function
/// `S(x) = 1/(1+exp(-a(x-theta))) - 1/(1+exp(a*theta))`.
///
/// The offset makes `S(0) = 0`, so a network with zero input has the
/// quiescent state `x = 0` as an exact fixed point.
pub fn sigmoid(x: f64, a: f64, theta: f64) -> f64 {
    logistic(a * (x - theta)) - logistic(-a * theta)
}

/// Derivative `dS/dx = a * s * (1 - s)` with `s = logistic(a(x-theta))`.
pub fn sigmoid_deriv(x: f64, a: f64, theta: f64) -> f64 {
    let s = logistic(a * (x - theta));
    a * s * (1.0 - s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_is_zero_at_origin() {
        assert!(sigmoid(0.0, 1.3, 4.0).abs() < 1e-15);
        assert!(sigmoid(0.0, 2.0, 3.7).abs() < 1e-15);
    }

    #[test]
    fn sigmoid_is_monotone_and_bounded() {
        let a = 1.3;
        let theta = 4.0;
        let mut prev = sigmoid(-50.0, a, theta);
        for i in -500..500 {
            let x = i as f64 / 10.0;
            let s = sigmoid(x, a, theta);
            assert!(s >= prev - 1e-12, "not monotone at {x}");
            prev = s;
        }
        assert!(sigmoid(1e6, a, theta) <= 1.0 + 1e-12);
    }

    #[test]
    fn derivative_matches_finite_difference() {
        let (a, theta) = (1.3, 4.0);
        for &x in &[-2.0, 0.0, 1.0, 4.0, 8.0] {
            let h = 1e-6;
            let fd = (sigmoid(x + h, a, theta) - sigmoid(x - h, a, theta)) / (2.0 * h);
            assert!((fd - sigmoid_deriv(x, a, theta)).abs() < 1e-6);
        }
    }

    #[test]
    fn logistic_is_stable_for_large_negative_inputs() {
        assert_eq!(logistic(-1000.0), 0.0);
        assert!((logistic(1000.0) - 1.0).abs() < 1e-15);
    }
}
