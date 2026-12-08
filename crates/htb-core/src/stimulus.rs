//! External stimuli used by perturbation experiments.

use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// A rectangular pulse applied to a subset of populations.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stimulus {
    /// Time (same units as the integrator) at which the pulse starts.
    pub onset: f64,
    pub duration: f64,
    /// Amplitude added to the excitatory background input.
    pub amplitude: f64,
    /// Population indices receiving the pulse. Empty means all populations.
    pub targets: Vec<usize>,
    /// If true the pulse is subtracted from the excitatory input.
    pub inhibitory: bool,
    /// If true the pulse is applied to the inhibitory populations instead.
    pub to_inhibitory: bool,
}

impl Default for Stimulus {
    fn default() -> Self {
        Self {
            onset: 20.0,
            duration: 5.0,
            amplitude: 4.0,
            targets: Vec::new(),
            inhibitory: false,
            to_inhibitory: false,
        }
    }
}

impl Stimulus {
    /// Drive vector for the full `2n`-dimensional state at time `t`.
    pub fn drive(&self, t: f64, n: usize) -> DVector<f64> {
        let mut d = DVector::zeros(2 * n);
        if t < self.onset || t >= self.onset + self.duration {
            return d;
        }
        let sign = if self.inhibitory { -1.0 } else { 1.0 };
        let value = sign * self.amplitude;
        let target_block = if self.to_inhibitory { n } else { 0 };
        if self.targets.is_empty() {
            for i in 0..n {
                d[target_block + i] += value;
            }
        } else {
            for &i in &self.targets {
                if i < n {
                    d[target_block + i] += value;
                }
            }
        }
        d
    }

    pub fn end(&self) -> f64 {
        self.onset + self.duration
    }
}

/// Sum of several stimuli, evaluated lazily.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StimulusTrain {
    pub pulses: Vec<Stimulus>,
}

impl StimulusTrain {
    pub fn new(pulses: Vec<Stimulus>) -> Self {
        Self { pulses }
    }

    pub fn drive(&self, t: f64, n: usize) -> DVector<f64> {
        let mut d = DVector::zeros(2 * n);
        for p in &self.pulses {
            d += p.drive(t, n);
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pulse_is_active_only_inside_window() {
        let s = Stimulus {
            onset: 1.0,
            duration: 2.0,
            amplitude: 3.0,
            ..Default::default()
        };
        assert_eq!(s.drive(0.5, 2).norm(), 0.0);
        assert!((s.drive(1.5, 2).sum() - 6.0).abs() < 1e-12);
        assert_eq!(s.drive(3.0, 2).norm(), 0.0);
    }

    #[test]
    fn targets_and_inhibitory_sign() {
        let s = Stimulus {
            onset: 0.0,
            duration: 10.0,
            amplitude: 2.0,
            targets: vec![1],
            inhibitory: true,
            to_inhibitory: false,
        };
        let d = s.drive(1.0, 3);
        assert_eq!(d[0], 0.0);
        assert_eq!(d[1], -2.0);
        assert_eq!(d[3], 0.0);
    }
}
