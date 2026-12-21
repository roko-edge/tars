use crate::Activation;
use crate::AnyModule;
use crate::ForwardCache;
use crate::Loss;
use crate::Sequential;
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
    let delta = loss.backward(cache.output(), target);
    backward_with_delta(model, cache, delta)
}

pub fn backward_with_delta(
    model: &Sequential,
    cache: &ForwardCache,
    mut delta: Tensor<f32>,
) -> Grad {
    assert_eq!(
        model.modules.len() + 1,
        cache.len(),
        "cache size is not correct"
    );
    assert_eq!(
        delta.shape(),
        cache.output().shape(),
        "shape of delta and cache output doesn't match"
    );

    let mut grad = Grad {
        modules: vec![None; model.modules.len()],
    };

    for m in (0..model.modules.len()).rev() {
        match &model.modules[m] {
            AnyModule::Linear(linear) => {
                let z_tensor = cache.module_input(m);
                let dw = delta.transpose(0, 1).matmul(z_tensor);

                let delta_temp;
                let delta_slice = if let Some(s) = delta.as_slice() {
                    s
                } else {
                    delta_temp = delta.make_contiguous();
                    delta_temp.as_slice().unwrap()
                };

                let mut db_data = vec![0.0f32; linear.out_sz];
                for row in delta_slice.chunks_exact(linear.out_sz) {
                    for (acc, &val) in db_data.iter_mut().zip(row.iter()) {
                        *acc += val;
                    }
                }

                grad.modules[m] = Some(LinearGrad {
                    weights: dw,
                    bias: Tensor::from_vec(db_data, vec![linear.out_sz]),
                });

                if m > 0 {
                    delta = delta.matmul(&linear.weights);
                }
            }

             AnyModule::Activation(activation) => {
                if !delta.is_contiguous() {
                    delta = delta.make_contiguous()
                };

                let d_slice = delta.as_mut_slice().unwrap();
                match activation {
                    Activation::Relu | Activation::Sigmoid => {
                        let a_tensor = cache.module_output(m);
                        let a_temp;
                        let a_slice = if let Some(s) = a_tensor.as_slice() {
                            s
                        } else {
                            a_temp = a_tensor.make_contiguous();
                            a_temp.as_slice().unwrap()
                        };

                        match activation {
                            Activation::Relu => {
                                for (d, &z) in d_slice.iter_mut().zip(a_slice.iter()) {
                                    if z <= 0.0 {
                                        *d = 0.0;
                                    }
                                }
                            }

                            Activation::Sigmoid => {
                                for (d, &a) in d_slice.iter_mut().zip(a_slice.iter()) {
                                    *d *= a * (1.0 - a);
                                }
                            }
                            //tells the program that the option Silu in this case(Relu or Sigmoid)
                            //will never happen
                            _ => unreachable!(),
                        }
                    }

                    Activation::Silu => {
                        let z_tensor = &cache.module_input(m);
                        let z_temp;
                        let z_slice = if let Some(s) = z_tensor.as_slice() {
                            s
                        } else {
                            z_temp = z_tensor.make_contiguous();
                            z_temp.as_slice().unwrap()
                        };
                        for (d, &inp) in d_slice.iter_mut().zip(z_slice.iter()) {
                            let s = 1.0 / (1.0 + (-inp).exp());
                            *d *= s * (1.0 + inp * (1.0 - s));
                        }
                    }
                }
            }
        }
    }
    grad
}
