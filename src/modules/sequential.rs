use rand::SeedableRng;
use rand::rngs::ChaCha8Rng;

use crate::Activation;
use crate::AnyModule;
use crate::Decision;
use crate::Linear;
use crate::Module;
use crate::data::Data;
use crate::tensor_core::Tensor;

pub const DEFAULT_INIT_SEED: u64 = 67;

#[derive(Clone, Debug)]
pub struct Sequential {
    pub modules: Vec<AnyModule>,
    input_size: usize,
    init_seed: u64,
    rng_word_pos: u128,
}

#[derive(Clone, Debug)]
pub struct ForwardCache {
    trace: Vec<Tensor<f32>>,
}

impl ForwardCache {
    pub fn input(&self) -> &Tensor<f32> {
        &self.trace[0]
    }

    pub fn output(&self) -> &Tensor<f32> {
        &self.trace[self.trace.len() - 1]
    }

    pub fn module_input(&self, i: usize) -> &Tensor<f32> {
        &self.trace[i]
    }

    pub fn module_output(&self, i: usize) -> &Tensor<f32> {
        &self.trace[i + 1]
    }

    pub fn len(&self) -> usize {
        self.trace.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            trace: Vec::with_capacity(capacity),
        }
    }
}

impl Sequential {
    pub fn new(input_size: usize, prox_size: usize) -> Self {
        Self::with_seed(input_size, prox_size, DEFAULT_INIT_SEED)
    }

    pub fn with_seed(input_size: usize, prox_size: usize, seed: u64) -> Self {
        assert_ne!(input_size, 0);
        assert_ne!(prox_size, 0);

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let linear = Linear::random_with_rng(input_size, prox_size, &mut rng);

        Self {
            modules: vec![AnyModule::Linear(linear)],
            input_size: prox_size,
            init_seed: seed,
            rng_word_pos: rng.get_word_pos(),
        }
    }

    pub fn init_seed(&self) -> u64 {
        self.init_seed
    }

    pub fn linear(mut self, output_size: usize) -> Self {
        assert_ne!(output_size, 0);

        let mut rng = ChaCha8Rng::seed_from_u64(self.init_seed);
        rng.set_word_pos(self.rng_word_pos);

        let linear = Linear::random_with_rng(self.input_size, output_size, &mut rng);
        self.modules.push(AnyModule::Linear(linear));
        self.input_size = output_size;
        self.rng_word_pos = rng.get_word_pos();
        self
    }

    pub fn relu(mut self) -> Self {
        self.modules.push(AnyModule::Activation(Activation::Relu));
        self
    }

    pub fn sigmoid(mut self) -> Self {
        self.modules
            .push(AnyModule::Activation(Activation::Sigmoid));
        self
    }
    
    pub fn silu(mut self) -> Self {
        self.modules.push(AnyModule::Activation(Activation::Silu));
        self
    }
    
    pub fn forward_cache(&self, input: &Tensor<f32>) -> ForwardCache {
        let mut cache = ForwardCache::with_capacity(self.modules.len() + 1);
        cache.trace.push(input.clone());

        for module in &self.modules {
            let prev = cache.trace.last().unwrap();
            let out = module.forward(prev);
            cache.trace.push(out);
        }

        cache
    }

    pub fn num_weights(&self) -> usize {
        self.modules
            .iter()
            .map(|m| match m {
                AnyModule::Linear(l) => l.weights.numel(),
                AnyModule::Activation(_) => 0,
            })
            .sum()
    }

    pub fn num_parameters(&self) -> usize {
        self.modules
            .iter()
            .map(|m| match m {
                AnyModule::Linear(l) => l.weights.numel() + l.bias.numel(),
                AnyModule::Activation(_) => 0,
            })
            .sum()
    }

    pub fn zeros_like(&self) -> Self {
        let modules = self
            .modules
            .iter()
            .map(|m| match m {
                AnyModule::Linear(l) => AnyModule::Linear(Linear::zeros(l.in_sz, l.out_sz)),
                AnyModule::Activation(a) => AnyModule::Activation(*a),
            })
            .collect();

        Self {
            modules,
            input_size: self.input_size,
            init_seed: self.init_seed,
            rng_word_pos: self.rng_word_pos,
        }
    }

    pub fn quantize(&self) -> (Sequential, Vec<f32>) {
        let mut out = self.clone();
        let mut scales = Vec::new();

        for m in &mut out.modules {
            match m {
                AnyModule::Linear(l) => {
                    let w0;
                    (*l, w0) = l.quantize();
                    scales.push(w0);
                }

                AnyModule::Activation(_) => (),
            }
        }
        (out, scales)
    }

    pub fn quantize_into(&self, other: &mut Sequential, scales: &mut Vec<f32>) {
        assert_eq!(
            self.modules.len(),
            other.modules.len(),
            "model topology mismatch in quantize_into"
        );

        scales.clear();
        for (m, t_m) in self.modules.iter().zip(other.modules.iter_mut()) {
            match (m, t_m) {
                (AnyModule::Linear(l), AnyModule::Linear(t_l)) => {
                    scales.push(l.quantize_into(t_l));
                }
                (AnyModule::Activation(_), AnyModule::Activation(_)) => {}
                _ => panic!("layer type mismatch in quantize_into"),
            }
        }
    }

    pub fn copy_into(&self, other: &mut Sequential) {
        assert_eq!(
            self.modules.len(),
            other.modules.len(),
            "model topology mismatch in copy_into"
        );
        for (m, dst_m) in self.modules.iter().zip(other.modules.iter_mut()) {
            match (m, dst_m) {
                (AnyModule::Linear(src_l), AnyModule::Linear(dst_l)) => src_l.copy_into(dst_l),
                (AnyModule::Activation(_), AnyModule::Activation(_)) => {}
                _ => panic!("layer type mismatch in copy_into"),
            }
        }
    }

    pub fn sparsity(&self, scales: &[f32]) -> (f32, Vec<f32>) {
        let mut sparsities = Vec::with_capacity(scales.len());
        let mut total_zeros = 0;
        let mut total_weights = 0;
        let mut pos = 0;

        for m in &self.modules {
            if let AnyModule::Linear(l) = m {
                let (zeros, s0) = l.sparsity(scales[pos]);
                total_zeros += zeros;
                total_weights += l.weights.numel();
                sparsities.push(s0);
                pos += 1;
            }
        }

        let s_total = if total_weights == 0 {
            0.0
        } else {
            total_zeros as f32 / total_weights as f32
        };

        (s_total, sparsities)
    }

    pub fn evaluate_accuracy(&self, dataset: &[Data], decision: &impl Decision) -> f32 {
        assert!(
            !dataset.is_empty(),
            "cannot evaluate accurary on a empty dataset!"
        );

        let correct = dataset
            .iter()
            .filter(|sample| {
                let pred = self.forward(&sample.input);
                decision.is_correct(&pred, &sample.target)
            })
            .count();

        (correct as f32 / dataset.len() as f32) * 100.0
    }

    pub fn export_npu(
        &self,
        dir: impl AsRef<std::path::Path>,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let (q_model, scales) = self.quantize();
        crate::export::export_quantized_model_to(&q_model, &scales, dir)?;
        Ok(scales)
    }
}
impl Module for Sequential {
    fn forward(&self, input: &Tensor<f32>) -> Tensor<f32> {
        let mut output = input.clone();

        for module in &self.modules {
            output = module.forward(&output);
        }

        output
    }
}

impl std::fmt::Display for Sequential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut sep = "";

        for module in &self.modules {
            match module {
                AnyModule::Linear(l) => write!(f, "{sep}Linear({}, {})", l.in_sz, l.out_sz)?,
                AnyModule::Activation(Activation::Relu) => write!(f, "{sep}ReLU")?,
                AnyModule::Activation(Activation::Sigmoid) => write!(f, "{sep}Sigmoid")?,
                AnyModule::Activation(Activation::Silu) => write!(f, "{sep}SiLU")?,
            }
            sep = " -> ";
        }

        Ok(())
    }
}
