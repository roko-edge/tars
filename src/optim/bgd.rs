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
        assert!(lr.is_finite() && lr >= 0.0, "invalid lr for BGD");
        Self { lr }
    }

    pub fn step(&self, model: &mut Sequential, grad: &Grad) {
        for (module, grad_opt) in model.modules.iter_mut().zip(&grad.modules) {
            if let (AnyModule::Linear(linear), Some(g)) = (module, grad_opt) {
                Self::update_slice(&mut linear.weights, &g.weights, self.lr);
                Self::update_slice(&mut linear.bias, &g.bias, self.lr);
            }
        }
    }

    fn update_slice(param: &mut Tensor<f32>, grad: &Tensor<f32>, lr: f32) {
        assert_eq!(
            param.shape(),
            grad.shape(),
            "shape of parameter differ tha the gradient",
        );

        if !param.is_contiguous() {
            *param = param.make_contiguous();
        }
        let param_slice = param.as_mut_slice().unwrap();

        let grad_temp;

        let g_slice = if let Some(s) = grad.as_slice() {
            s
        } else {
            grad_temp = grad.make_contiguous();
            grad_temp.as_slice().unwrap()
        };
        for (p, &g) in param_slice.iter_mut().zip(g_slice.iter()) {
            *p -= lr * g;
        }
    }
}
impl Optimizer for BGD {
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    fn step(&mut self, model: &mut Sequential, grad: &Grad) {
        BGD::step(self, model, grad);
    }
}
