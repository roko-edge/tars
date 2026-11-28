use crate::AnyModule;
use crate::Optimizer;
use crate::grad::Grad;
use crate::sequential::Sequential;
pub use crate::tensor_core::Tensor;
#[derive(Clone, Copy, Debug)]
pub struct BGD {
    lr: f32,
}

impl BGD {
    pub fn new(lr: f32) -> Self {
        Self { lr }
    }

    pub fn step(&self, model: &mut Sequential, grad: &Grad) {
        for (module, grad_opt) in model.modules.iter_mut().zip(&grad.modules) {
<<<<<<< Updated upstream
            if let (AnyModule::Linear(linear), Some(linear_grad)) = (module, grad_opt) {
                for o in 0..linear.out_sz {
                    for w in 0..linear.in_sz {
                        let old_w = linear.weights.get(&[o, w]);

                        linear
                            .weights
                            .set(&[o, w], old_w - linear_grad.weights.get(&[o, w]) * self.lr);
                    }

                    let old_b = linear.bias.get(&[o]);

                    linear
                        .bias
                        .set(&[o], old_b - linear_grad.bias.get(&[o]) * self.lr);
                }
=======
            if let (AnyModule::Linear(linear), Some(g)) = (module, grad_opt) {
                Self::update_slice(&mut linear.weights, &g.weights, self.lr);
                Self::update_slice(&mut linear.bias, &g.bias, self.lr);
>>>>>>> Stashed changes
            }
        }
    }

    fn update_slice(param: &mut Tensor<f32>, grad: &Tensor<f32>, lr: f32) {
        assert_eq!(
            param.shape(),
            grad.shape(),
            "shape of parameter differ tha the gradient",
        );

        param.make_contiguous();
        let p_slice = param.as_mut_slice().unwrap();

        let grad_temp;

        let g_slice = if let Some(s) = grad.as_slice() {
            s
        } else {
            grad_temp = grad.clone();
            grad_temp.make_contiguous();
            grad_temp.as_slice().unwrap()
        };
        for (p, &g) in p_slice.iter_mut().zip(g_slice.iter()) {
            *p -= lr * g;
        }
    }
}
impl Optimizer for BGD {
    fn lr(&self) -> f32 {
        self.lr
    }
    fn step(&mut self, model: &mut Sequential, grad: &Grad) {
        BGD::step(self, model, grad);
    }
}
