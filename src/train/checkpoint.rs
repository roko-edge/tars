use crate::Sequential;
use crate::data::{Data, XorRandomizer};

#[derive(Clone, Copy, Debug)]
pub(super) struct BestMetric {
    pub(super) epoch: usize,
    pub(super) loss: f32,
    pub(super) acc: Option<(usize, usize)>,
}
impl BestMetric {
    pub(super) fn acc_pct(&self) -> Option<f32> {
        self.acc
            .map(|(correct, total)| (correct as f32 / total as f32) * 100.0)
    }
    pub(super) fn is_better_than(self, prev: Option<Self>) -> bool {
        if !self.loss.is_finite() {
            return false;
        }
        let Some(p) = prev else {
            return true;
        };
        match (self.acc, p.acc) {
            (Some((c, _)), Some((pc, _))) if c != pc => c > pc,
            _ => self.loss < p.loss,
        }
    }
}

#[derive(Debug)]
pub(super) struct BestCheckpoint {
    model: Sequential,
    best: Option<BestMetric>,
}

impl BestCheckpoint {
    pub(super) fn new(template: &Sequential) -> Self {
        Self {
            model: template.zeros_like(),
            best: None,
        }
    }

    pub(super) fn best(&self) -> Option<BestMetric> {
        self.best
    }

    pub(super) fn update(&mut self, model: &Sequential, candidate: BestMetric) {
        if candidate.is_better_than(self.best) {
            self.best = Some(candidate);
            model.copy_into(&mut self.model);
        }
    }

    pub(super) fn restore_into(&mut self, target: &mut Sequential) -> Option<BestMetric> {
        let best = self.best.take()?;
        std::mem::swap(target, &mut self.model);
        Some(best)
    }
}

pub(super) fn split_fit_val(dataset: &[Data], ratio: f32) -> (Vec<Data>, Vec<Data>) {
    let val_len = ((dataset.len() as f32) * ratio).round() as usize;
    assert!(
        val_len > 0 && val_len < dataset.len(),
        "val_split produced an empty fit or validation partition"
    );
    let mut indices: Vec<usize> = (0..dataset.len()).collect();
    let mut rng = XorRandomizer::new(42);
    for i in (1..indices.len()).rev() {
        let j = (rng.next_rng() as usize) % (i + 1);
        indices.swap(i, j);
    }
    let fit_len = dataset.len() - val_len;
    let val_indices = indices.split_off(fit_len);
    let fit_data = indices.into_iter().map(|i| dataset[i].clone()).collect();
    let val_data = val_indices
        .into_iter()
        .map(|i| dataset[i].clone())
        .collect();
    (fit_data, val_data)
}
