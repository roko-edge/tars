#[derive(Clone, Copy, Debug)]
pub enum LrSchedule {
    Cosine { min_lr: f32, warmup: usize },
    Step { factor: f32, every: usize },
}

impl LrSchedule {
    pub fn validate(self) {
        match self {
            Self::Cosine { min_lr, .. } => {
                assert!(
                    min_lr.is_finite() && min_lr >= 0.0,
                    "Cosine min_lr must be finite and non-negative"
                );
            }
            Self::Step { factor, every } => {
                assert!(
                    factor.is_finite() && factor > 0.0 && every > 0,
                    "Step schedule requires positive finite factor and every > 0"
                );
            }
        }
    }

    pub fn at(self, base_lr: f32, epoch: usize, epochs: usize) -> f32 {
        match self {
            Self::Cosine { min_lr, warmup } => {
                if warmup > 0 && epoch <= warmup {
                    base_lr * (epoch as f32 / warmup as f32)
                } else {
                    let t = if warmup == 0 {
                        (epoch - 1) as f32 / (epochs - 1).max(1) as f32
                    } else {
                        (epoch - warmup) as f32 / (epochs - warmup).max(1) as f32
                    };
                    let min_lr = min_lr.min(base_lr);
                    min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (std::f32::consts::PI * t).cos())
                }
            }
            Self::Step { factor, every } => {
                let steps = ((epoch - 1) / every) as i32;
                base_lr * factor.powi(steps)
            }
        }
    }
}
