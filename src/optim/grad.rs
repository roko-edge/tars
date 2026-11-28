use crate::Activation;
use crate::AnyModule;
use crate::ForwardCache;
use crate::Loss;
use crate::Sequential;
use crate::act_functions::*;
use crate::activations;
use crate::tensor_core::{MatMul, Tensor};

#[derive(Clone, Debug)]
pub struct LinearGrad {
    pub weights: Tensor<f32>,
    pub bias: Tensor<f32>,
}

#[derive(Clone, Debug)]
pub struct Grad {
    pub modules: Vec<Option<LinearGrad>>,
}

pub fn backward(
    model: &Sequential,
    cache: &ForwardCache,
    target: &Tensor<f32>,
    loss: &dyn Loss,
) -> Grad {
    let pred = cache.output();
    let mut delta = loss.backward(pred, target);

    let b = pred.shape()[0];

    let mut grad = Grad {
        modules: vec![None; model.modules.len()],
    };

    for m in (0..model.modules.len()).rev() {
        match &model.modules[m] {
            AnyModule::Linear(linear) => {
                let a_prev = cache.module_input(m);
                let dw = delta.transpose(0, 1).matmul(a_prev);

                // Fazer: Implementar um método de add entre tensores que suporte as operações [B,out] + [out] para operações com min-batches com o bias, pra ficar só uma linha
                let mut db = Tensor::zeros(vec![linear.out_sz]);
                for i in 0..b {
                    for o in 0..linear.out_sz {
                        db.set(&[o], db.get(&[o]) + delta.get(&[i, o]));
                    }
                }
                grad.modules[m] = Some(LinearGrad {
                    weights: dw,
                    bias: db,
                });

                if m > 0 {
                    delta = delta.matmul(&linear.weights);
                }
            }

            AnyModule::Activation(activation) => {
                let d_slice = delta.as_mut_slice().unwrap();

                match activation {
                    Activation::Relu => {
                        let z_slice = cache.module_input(m).as_slice().unwrap();

                        for (d, &z) in d_slice.iter_mut().zip(z_slice.iter()) {
                            if z <= 0.0 {
                                *d = 0.0;
                            }
                        }
                    }
                    Activation::Sigmoid => {
                        let a_slice = cache.module_input(m).as_slice().unwrap();

                        for (d, &a) in d_slice.iter_mut().zip(a_slice.iter()) {
                            *d *= a * (1.0 - a);
                        }
                    }
                }
            }
        }
    }

    grad
}
