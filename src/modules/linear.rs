use crate::modules::Module;
use crate::quant::*;
pub use crate::rng_gen::random_mat;
use crate::tensor_core::{MatMul, Tensor};
use rand::SeedableRng;
use rand::rngs::ChaCha8Rng;

#[derive(Clone, Debug)]
pub struct Linear {
    pub in_sz: usize,
    pub out_sz: usize,
    pub weights: Tensor<f32>,
    pub bias: Tensor<f32>,
}

impl Linear {
    pub fn new(in_sz: usize, out_sz: usize, weights: Tensor<f32>, bias: Tensor<f32>) -> Self {
        assert_eq!(weights.shape().len(), 2, "weights is not a matrix");
        assert_eq!(bias.shape().len(), 1, "bias is not a vector");
        assert_eq!(
            weights.shape(),
            [out_sz, in_sz],
            "Dimensionas of weights is not correct"
        );
        assert_eq!(bias.shape(), [out_sz], "Dimensionas of bias is not correct");
        Self {
            in_sz,
            out_sz,
            weights,
            bias,
        }
    }

    pub fn zeros(in_sz: usize, out_sz: usize) -> Self {
        let weights = Tensor::zeros(vec![out_sz, in_sz]);
        let bias = Tensor::zeros(vec![out_sz]);

        Self {
            in_sz,
            out_sz,
            weights,
            bias,
        }
    }

    pub fn random(in_sz: usize, out_sz: usize) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(67);
        let weights_random = random_mat(&mut rng, in_sz, out_sz);

        let weights = Tensor::from_vec(
            weights_random.into_iter().flatten().collect(),
            vec![out_sz, in_sz],
        );

        let bias = Tensor::zeros(vec![out_sz]);

        Self {
            in_sz,
            out_sz,
            weights,
            bias,
        }
    }
    fn w0_from_slice(weights: &[f32]) -> f32 {
        let sum: f32 = weights.iter().map(|w| w.abs()).sum();
        if sum > 1e-7 {
            sum / weights.len() as f32
        } else {
            sum
        }
    }
    pub fn quantize(&self) -> (Self, f32) {
        let contig;
        let src_w = match self.weights.as_slice() {
            Some(s) => s,
            None => {
                contig = self.weights.make_contiguous();
                contig
                    .as_slice()
                    .expect("make_contiguous must yield a contiguous slice")
            }
        };
        let w0 = Self::w0_from_slice(src_w);
        let q_weights = src_w
            .iter()
            .map(|&w| quantize_scalar(w, w0).as_f32() * w0)
            .collect();
        (
            Self {
                in_sz: self.in_sz,
                out_sz: self.out_sz,
                weights: Tensor::from_vec(q_weights, self.weights.shape().to_vec()),
                bias: self.bias.clone(),
            },
            w0,
        )
    }
    pub fn quantize_into(&self, other: &mut Self) -> f32 {
        assert_eq!(
            self.in_sz, other.in_sz,
            "input size mismatch in quantize_into"
        );
        assert_eq!(
            self.out_sz, other.out_sz,
            "output size mismatch in quantize_into"
        );

        if let (Some(src_b), Some(dst_b)) = (self.bias.as_slice(), other.bias.as_mut_slice()) {
            dst_b.copy_from_slice(src_b);
        } else {
            other.bias = self.bias.make_contiguous();
        }

        if let (Some(src_w), Some(dst_w)) = (self.weights.as_slice(), other.weights.as_mut_slice())
        {
            let w0 = Self::w0_from_slice(src_w);
            dst_w
                .iter_mut()
                .zip(src_w.iter().map(|&w| quantize_scalar(w, w0).as_f32() * w0))
                .for_each(|(d, q)| *d = q);
            w0
        } else {
            let (q, w0) = self.quantize();
            other.weights = q.weights;
            w0
        }
    }
    pub fn sparsity(&self, w0: f32) -> (usize, f32) {
        let contig;
        let slice = match self.weights.as_slice() {
            Some(s) => s,
            None => {
                contig = self.weights.make_contiguous();
                contig
                    .as_slice()
                    .expect("make_contiguous must yield a contiguous slice")
            }
        };
        let zeros = slice.iter().filter(|&&w| w.abs() < w0).count();
        (zeros, zeros as f32 / slice.len() as f32)
    }
}

impl Module for Linear {
    fn forward(&self, input: &Tensor<f32>) -> Tensor<f32> {
        let rank = input.shape().len();

        match rank {
            1 => {
                let mut out = self.weights.matvec(input);
                out.add_mut(&self.bias);

                out
            }
            2 => {
                let mut out = input.matmul(&self.weights.transpose(0, 1));

                if !out.is_contiguous() {
                    out = out.make_contiguous();
                }
                let out_slice = out.as_mut_slice().unwrap();

                let bias_temp;

                let bias_slice = if let Some(s) = self.bias.as_slice() {
                    s
                } else {
                    bias_temp = self.bias.make_contiguous();
                    bias_temp.as_slice().unwrap()
                };

                for row in out_slice.chunks_exact_mut(self.out_sz) {
                    for (o, &b) in row.iter_mut().zip(bias_slice) {
                        *o += b;
                    }
                }

                out
            }
            _ => {
                panic!("The rank used is neither 1 or 2");
            }
        }
    }
}
