pub use crate::tensor_core::Tensor;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Data {
    pub input: Tensor<f32>,
    pub target: Tensor<f32>,
}
#[derive(Debug, Clone)]
pub struct DatasetSplit {
    pub train: Vec<Data>,
    pub eval: Vec<Data>,
}

impl Data {
    pub fn new(input: &[f32], target: &[f32]) -> Self {
        Self {
            input: Tensor::from_vec(input.to_vec(), vec![input.len()]),
            target: Tensor::from_vec(target.to_vec(), vec![target.len()]),
        }
    }
}

pub struct Batch {
    pub input: Tensor<f32>,
    pub target: Tensor<f32>,
}

impl Batch {
    fn push_tensor(dst: &mut Vec<f32>, t: &Tensor<f32>) {
        if let Some(s) = t.as_slice() {
            dst.extend_from_slice(s);
        } else {
            let temp = t.make_contiguous();
            dst.extend_from_slice(temp.as_slice().unwrap());
        }
    }

    pub(crate) fn from_samples(samples: &[Data]) -> Self {
        let b = samples.len();
        let in_sz = samples[0].input.shape()[0];
        let out_sz = samples[0].target.shape()[0];

        let mut inputs = Vec::with_capacity(b * in_sz);
        let mut targets = Vec::with_capacity(b * out_sz);

        for sample in samples {
            Self::push_tensor(&mut inputs, &sample.input);
            Self::push_tensor(&mut targets, &sample.target);
        }

        Self {
            input: Tensor::from_vec(inputs, vec![b, in_sz]),
            target: Tensor::from_vec(targets, vec![b, out_sz]),
        }
    }
    pub fn len(&self) -> usize {
        self.input.shape()[0]
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct DataMiniBatches {
    data: Vec<Data>,
    indices: Vec<usize>,
    input_buf: Arc<Vec<f32>>,
    target_buf: Arc<Vec<f32>>,
    batch_size: usize,
    in_sz: usize,
    out_sz: usize,
    seed: u64,
    epoch: u64,
}

pub struct XorRandomizer {
    rng: u64,
}

impl XorRandomizer {
    pub fn new(seed: u64) -> Self {
        assert_ne!(seed, 0, "seed must be diferent than 0");
        Self { rng: seed }
    }

    pub fn next_rng(&mut self) -> u64 {
        let mut rng = self.rng;

        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        self.rng = rng;

        rng
    }
}

impl DataMiniBatches {
    pub fn new(data: &[Data], batch_size: usize, seed: u64) -> Self {
        assert!(batch_size > 0);
        assert!(!data.is_empty());

        let in_sz = data[0].input.shape()[0];
        let out_sz = data[0].target.shape()[0];
        let cap_b = batch_size.min(data.len());

        for s in data {
            assert_eq!(s.input.shape(), &[in_sz]);
            assert_eq!(s.target.shape(), &[out_sz]);
        }

        Self {
            data: data.to_vec(),
            indices: (0..data.len()).collect(),
            input_buf: Arc::new(Vec::with_capacity(cap_b * in_sz)),
            target_buf: Arc::new(Vec::with_capacity(cap_b * out_sz)),
            batch_size,
            in_sz,
            out_sz,
            seed,
            epoch: 0,
        }
    }

    pub fn iter_epoch(&mut self) -> impl Iterator<Item = Batch> + '_ {
        let seed = self.seed.wrapping_add(self.epoch);
        let mut rng = XorRandomizer::new(if seed == 0 { 1 } else { seed });
        self.epoch += 1;

        for i in 0..self.indices.len() {
            self.indices[i] = i;
        }
        for i in (1..self.indices.len()).rev() {
            let j = (rng.next_rng() as usize) % (i + 1);
            self.indices.swap(i, j);
        }

        let data = &self.data;
        let indices = &self.indices;
        let input_buf = &mut self.input_buf;
        let target_buf = &mut self.target_buf;
        let batch_size = self.batch_size;
        let in_sz = self.in_sz;
        let out_sz = self.out_sz;
        let mut pos = 0;

        std::iter::from_fn(move || {
            if pos >= indices.len() {
                return None;
            }
            let end = (pos + batch_size).min(indices.len());
            let b = end - pos;

            let inputs = Arc::make_mut(input_buf);
            let targets = Arc::make_mut(target_buf);
            inputs.clear();
            targets.clear();

            for &i in &indices[pos..end] {
                let s = &data[i];
                Batch::push_tensor(inputs, &s.input);
                Batch::push_tensor(targets, &s.target);
            }
            pos = end;

            Some(Batch {
                input: Tensor::new(Arc::clone(input_buf), vec![b, in_sz]),
                target: Tensor::new(Arc::clone(target_buf), vec![b, out_sz]),
            })
        })
    }
}
