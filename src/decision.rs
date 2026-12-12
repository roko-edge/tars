use crate::tensor_core::Tensor;
use std::fmt::Debug;

pub trait Decision: Debug {
    fn is_correct(&self, pred: &Tensor<f32>, target: &Tensor<f32>) -> bool;
}

#[derive(Debug, Copy, Clone, Default)]
pub struct Hardmax;

#[derive(Debug, Copy, Clone, Default)]
pub struct Threshold(pub f32);

fn argmax_1d(t: &Tensor<f32>) -> usize {
    let contig;

    let slice = match t.as_slice() {
        Some(s) => s,
        None => {
            contig = t.make_contiguous();
            contig.as_slice().expect("contiguous 1D tensor")
        }
    };

    let mut best_idx = 0;
    let mut best_val = slice[0];

    assert!(
        best_val.is_finite(),
        "non-finite value in Hardmax evaluation"
    );

    // starts at idx 1
    for (i, &val) in slice.iter().enumerate().skip(1) {
        assert!(val.is_finite(), "non-finite value in Hardmax evaluation");
        if val > best_val {
            best_val = val;
            best_idx = i;
        }
    }
    best_idx
}

impl Decision for Hardmax {
    fn is_correct(&self, pred: &Tensor<f32>, target: &Tensor<f32>) -> bool {
        assert_eq!(
            pred.shape(),
            target.shape(),
            "prediction and target shapes must match"
        );

        assert_eq!(
            pred.shape().len(),
            1,
            "Hardmax expects 1D prediction and target tensors"
        );

        assert!(
            pred.shape()[0] >= 2,
            "Hardmax requires at least 2 classes; use Threshold for single-output binary tasks"
        );

        argmax_1d(pred) == argmax_1d(target)
    }
}

impl Decision for Threshold {
    fn is_correct(&self, pred: &Tensor<f32>, target: &Tensor<f32>) -> bool {
        assert!(
            self.0.is_finite(),
            "threshold must be finite, got {}",
            self.0
        );

        assert_eq!(
            pred.shape(),
            target.shape(),
            "prediction and target shapes must match"
        );

        assert_eq!(
            pred.shape(),
            &[1],
            "Threshold expects 1D single-output tensors of shape [1]"
        );

        let p = pred.get(&[0]);
        let y = target.get(&[0]);

        assert!(
            p.is_finite() && y.is_finite(),
            "non-finite value in Threshold evaluation"
        );

        (p >= self.0) == (y >= self.0)
    }
}
