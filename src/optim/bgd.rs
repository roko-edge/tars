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
                let lr = self.lr;
                linear.weights.zip_map_mut(&g.weights, |w, gw| w - lr * gw);
                linear.bias.zip_map_mut(&g.bias, |b, gb| b - lr * gb);
            }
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
