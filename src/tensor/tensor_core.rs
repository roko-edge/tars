use num_traits::Zero;
use std::clone::Clone;
use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, Mul, Sub};
use std::{sync::Arc, vec};

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DType {
    F32,
    T3,
}

// Backend operations used by Tensor<T> instead of indexing a Vec directly.
// Indices refer to logical elements
pub trait StorageOps<T>: Clone + Debug {
    fn from_vec(data: Vec<T>) -> Self;
    fn len(&self) -> usize;
    fn get(&self, index: usize) -> T;
    fn set(&mut self, index: usize, value: T);

    fn filled(len: usize, value: T) -> Self
    where
        T: Clone,
    {
        Self::from_vec(vec![value; len])
    }

    fn as_slice(&self) -> Option<&[T]> {
        None
    }

    fn as_mut_slice(&mut self) -> Option<&mut [T]> {
        None
    }

    fn is_empty(&self) -> bool;
}

// Copy-on-write backend for regular elements such as f32.
impl<T: Clone + Debug> StorageOps<T> for Arc<Vec<T>> {
    fn from_vec(data: Vec<T>) -> Self {
        Arc::new(data)
    }

    fn len(&self) -> usize {
        self.as_ref().len()
    }

    fn get(&self, index: usize) -> T {
        self[index].clone()
    }

    fn set(&mut self, index: usize, value: T) {
        Arc::make_mut(self)[index] = value;
    }

    fn as_slice(&self) -> Option<&[T]> {
        Some(self.as_ref().as_slice())
    }

    fn as_mut_slice(&mut self) -> Option<&mut [T]> {
        Some(Arc::make_mut(self).as_mut_slice())
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// "Sized" keywork means that the type size should be known at compile time
pub trait Element: Sized {
    type Storage: StorageOps<Self>;
    const DTYPE: DType;
}

#[derive(Debug, Clone)]
pub struct Tensor<T: Element> {
    storage: <T as Element>::Storage,
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
}

// rhs = right hand side
pub trait MatMul<Rhs> {
    type Output;
    fn matmul(&self, rhs: &Rhs) -> Self::Output;
}

// Geometry
impl<T: Element> Tensor<T> {
    pub fn new(data: T::Storage, shape: Vec<usize>) -> Self {
        assert!(data.len() >= shape.iter().product());
        Self::from(data, shape, 0)
    }

    fn from(data: T::Storage, shape: Vec<usize>, offset: usize) -> Self {
        assert!(data.len() >= shape.iter().product());
        let strides = Self::contiguous_strides(&shape);
        Self {
            storage: data,
            shape,
            strides,
            offset,
        }
    }

    pub fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![0; shape.len()];
        let mut actual_stride = 1;
        for i in (0..shape.len()).rev() {
            strides[i] = actual_stride;
            actual_stride *= shape[i];
        }
        strides
    }

    pub fn step_logical(shape: &[usize], v: &mut [usize]) {
        if shape.is_empty() || shape.contains(&0) {
            return;
        }

        v[shape.len() - 1] += 1;

        let mut i = shape.len() - 1;

        while v[i] >= shape[i] {
            v[i] = 0;

            if i > 0 {
                v[i - 1] += 1;
                i -= 1;
            }
        }
    }

    pub fn storage_idx(&self, indices: &[usize]) -> usize {
        assert_eq!(
            indices.len(),
            self.shape.len(),
            "indices must match with shape len"
        );

        for (&index, &dim) in indices.iter().zip(self.shape.iter()) {
            assert!(index < dim, "tensor index out of bounds!");
        }
        Self::physical_offset(&self.strides, self.offset, indices)
    }

    fn physical_offset(strides: &[usize], offset: usize, indices: &[usize]) -> usize {
        let rel: usize = indices
            .iter()
            .zip(strides.iter())
            .map(|(&index, &stride)| index * stride)
            .sum();
        offset + rel
    }

    pub fn is_contiguous(&self) -> bool {
        self.offset == 0
            && self
                .shape
                .iter()
                .zip(&self.strides)
                .rev()
                .try_fold(1usize, |exp, (&dim, &stride)| {
                    (stride == exp).then_some(exp * dim)
                })
                .is_some()
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn transpose_mut(&mut self, dim0: usize, dim1: usize) {
        assert!(
            dim0 < self.shape.len() && dim1 < self.shape.len(),
            "dimension/s out of bounds"
        );

        self.shape.swap(dim0, dim1);
        self.strides.swap(dim0, dim1);
    }

    pub fn transpose(&self, dim0: usize, dim1: usize) -> Self {
        assert!(
            dim0 < self.shape.len() && dim1 < self.shape.len(),
            "dimension/s out of bounds"
        );

        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();

        new_shape.swap(dim0, dim1);
        new_strides.swap(dim0, dim1);

        Self {
            storage: self.storage.clone(),
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
        }
    }

    pub fn storage(&self) -> T::Storage {
        self.storage.clone()
    }

    pub fn storage_ref(&self) -> &T::Storage {
        &self.storage
    }

    pub fn from_vec(data: Vec<T>, shape: Vec<usize>) -> Self {
        assert!(data.len() >= shape.iter().product());
        Self::new(<T::Storage as StorageOps<T>>::from_vec(data), shape)
    }

    pub fn as_slice(&self) -> Option<&[T]> {
        if self.is_contiguous() {
            let offset = self.offset;
            let numel = self.numel();
            self.storage.as_slice().map(|s| &s[offset..offset + numel])
        } else {
            None
        }
    }

    pub fn as_mut_slice(&mut self) -> Option<&mut [T]> {
        if self.is_contiguous() {
            let offset = self.offset;
            let numel = self.numel();
            self.storage
                .as_mut_slice()
                .map(|s| &mut s[offset..offset + numel])
        } else {
            None
        }
    }

    pub fn as_transposed_slice(&self) -> Option<&[T]> {
        if self.shape.len() == 2 && self.offset == 0 && self.strides == [1, self.shape[0]] {
            self.storage.as_slice().map(|s| &s[..self.numel()])
        } else {
            None
        }
    }
}

// Copy and acess
impl<T> Tensor<T>
where
    T: Clone + Element,
{
    pub fn get(&self, index: &[usize]) -> T {
        self.storage.get(self.storage_idx(index))
    }

    pub fn set(&mut self, index: &[usize], value: T) {
        let idx = self.storage_idx(index);
        self.storage.set(idx, value);
    }

    pub fn from_slice(data: &[T], shape: Vec<usize>) -> Self {
        Self::from_vec(data.to_vec(), shape)
    }

    pub fn map(&self, mut f: impl FnMut(T) -> T) -> Self {
        if let Some(slice) = self.as_slice() {
            let mut out = Vec::with_capacity(slice.len());
            for val in slice {
                out.push(f(val.clone()));
            }
            return Self::from_vec(out, self.shape.clone());
        }

        let mut out = Vec::with_capacity(self.numel());
        let mut idx = vec![0usize; self.shape.len()];

        for _ in 0..self.numel() {
            out.push(f(self.get(&idx)));
            if !self.shape.is_empty() {
                Self::step_logical(&self.shape, &mut idx);
            }
        }

        Self::from_vec(out, self.shape.clone())
    }

    pub fn map_mut(&mut self, mut f: impl FnMut(T) -> T) {
        if let Some(slice) = self.as_mut_slice() {
            for val in slice.iter_mut() {
                *val = f(val.clone());
            }
            return;
        }
        let mut idx = vec![0usize; self.shape.len()];
        for _ in 0..self.numel() {
            self.set(&idx, f(self.get(&idx)));
            if !self.shape.is_empty() {
                Self::step_logical(&self.shape, &mut idx);
            }
        }
    }

    pub fn zip_map(&self, other: &Self, mut f: impl FnMut(T, T) -> T) -> Self {
        assert_eq!(
            self.shape, other.shape,
            "shape mismatch in zip_map: {:?} vs {:?}",
            self.shape, other.shape
        );

        let numel = self.numel();
        if numel == 0 {
            return Self::from_vec(Vec::new(), self.shape.clone());
        }

        // contiguous in memory
        if let (Some(lhs), Some(rhs)) = (self.as_slice(), other.as_slice()) {
            let mut out = Vec::with_capacity(numel);
            for (a, b) in lhs.iter().zip(rhs.iter()) {
                out.push(f(a.clone(), b.clone()));
            }
            return Self::from_vec(out, self.shape.clone());
        }

        let mut out = Vec::with_capacity(numel);
        let mut idx = vec![0_usize; self.shape.len()];

        for _ in 0..numel {
            out.push(f(self.get(&idx), other.get(&idx)));
            Self::step_logical(&self.shape, &mut idx);
        }

        Self::from_vec(out, self.shape.clone())
    }
    pub fn zip_map_mut(&mut self, other: &Self, mut f: impl FnMut(T, T) -> T) {
        assert_eq!(
            self.shape, other.shape,
            "shape mismatch in zip_map_mut: {:?} vs {:?}",
            self.shape, other.shape
        );

        let numel = self.numel();
        if numel == 0 {
            return;
        }

        if let Some(dst) = self.as_mut_slice() {
            if let Some(rhs) = other.as_slice() {
                for (d, r) in dst.iter_mut().zip(rhs.iter()) {
                    *d = f(d.clone(), r.clone());
                }
            } else {
                let mut idx = vec![0usize; other.shape.len()];
                for d in dst.iter_mut() {
                    *d = f(d.clone(), other.get(&idx));
                    Self::step_logical(&other.shape, &mut idx);
                }
            }
            return;
        }

        let mut idx = vec![0usize; self.shape.len()];
        if let Some(dst_buf) = self.storage.as_mut_slice() {
            for _ in 0..numel {
                let dst_idx = Self::physical_offset(&self.strides, self.offset, &idx);
                dst_buf[dst_idx] = f(dst_buf[dst_idx].clone(), other.get(&idx));
                Self::step_logical(&self.shape, &mut idx);
            }
            return;
        }

        for _ in 0..numel {
            self.set(&idx, f(self.get(&idx), other.get(&idx)));
            Self::step_logical(&self.shape, &mut idx);
        }
    }
}

// Zeroes and Mapping
impl<T> Tensor<T>
where
    T: Clone + Zero + Element,
{
    pub fn zeros(shape: Vec<usize>) -> Self {
        let numel = shape.iter().product();
        let storage = <T::Storage as StorageOps<T>>::filled(numel, T::zero());
        Self::from(storage, shape, 0)
    }

    pub fn make_contiguous(&self) -> Self {
        if self.is_contiguous() {
            self.clone()
        } else {
            let mut tensor = Self::zeros(self.shape.clone());
            let mut idx = vec![0usize; self.shape.len()];

            for _ in 0..self.numel() {
                tensor.set(&idx, self.get(&idx));
                Self::step_logical(&self.shape, &mut idx);
            }

            tensor
        }
    }

    pub fn copy_into(&self, dst: &mut Self) {
        assert_eq!(self.shape, dst.shape, "shape mismatch in copy_into");
        if let (Some(src_s), Some(dst_s)) = (self.as_slice(), dst.as_mut_slice()) {
            dst_s.clone_from_slice(src_s);
        } else {
            *dst = self.make_contiguous();
        }
    }
}

// Numerical operations

impl<T> Tensor<T>
where
    T: AddAssign + Element + Zero + Clone,
{
    pub fn sum(&self) -> T {
        let mut out = T::zero();

        if self.is_contiguous()
            && let Some(slice) = self.as_slice()
        {
            for v in slice {
                out += v.clone();
            }
        } else {
            let mut idx = vec![0usize; self.shape.len()];
            for _ in 0..self.numel() {
                out += self.get(&idx);
                Self::step_logical(&self.shape, &mut idx);
            }
        }

        out
    }
}

impl<T> Tensor<T>
where
    T: Add<Output = T> + Sub<Output = T> + Element + Clone,
{
    pub fn add(&self, other: &Self) -> Self {
        self.zip_map(other, |a, b| a + b)
    }
    pub fn add_mut(&mut self, other: &Self) {
        self.zip_map_mut(other, |a, b| a + b);
    }
    pub fn sub(&self, other: &Self) -> Self {
        self.zip_map(other, |a, b| a - b)
    }
    pub fn sub_mut(&mut self, other: &Self) {
        self.zip_map_mut(other, |a, b| a - b);
    }
}
impl<T> Tensor<T>
where
    T: Clone + Mul<Output = T> + Div<Output = T> + Element,
{
    pub fn mul(&self, other: &Self) -> Self {
        self.zip_map(other, |a, b| a * b)
    }
    pub fn mul_mut(&mut self, other: &Self) {
        self.zip_map_mut(other, |a, b| a * b);
    }
    pub fn div(&self, other: &Self) -> Self {
        self.zip_map(other, |a, b| a / b)
    }
    pub fn div_mut(&mut self, other: &Self) {
        self.zip_map_mut(other, |a, b| a / b);
    }
}

impl<T> Tensor<T>
where
    T: Clone + Mul<Output = T> + Zero + Element,
{
    pub fn outer(&self, other: &Self) -> Self {
        assert_eq!(self.shape.len(), 1);
        assert_eq!(other.shape.len(), 1);

        let mut out = Tensor::zeros(vec![self.shape[0], other.shape[0]]);
        for i in 0..self.numel() {
            for j in 0..other.numel() {
                out.set(&[i, j], self.get(&[i]) * other.get(&[j]));
            }
        }
        out
    }
}

impl<T> Tensor<T>
where
    T: Clone + AddAssign + Mul<Output = T> + Zero + Element,
{
    pub fn matvec(&self, other: &Self) -> Self {
        assert_eq!(self.shape.len(), 2);
        assert_eq!(other.shape.len(), 1);
        assert_eq!(self.shape[1], other.shape[0]);

        let (rows, cols) = (self.shape[0], self.shape[1]);
        if rows == 0 || cols == 0 {
            return Tensor::zeros(vec![rows]);
        }

        if let (Some(a), Some(v)) = (self.as_slice(), other.as_slice()) {
            let out: Vec<T> = a
                .chunks_exact(cols)
                .map(|row| {
                    row.iter().zip(v).fold(T::zero(), |mut acc, (x, y)| {
                        acc += x.clone() * y.clone();
                        acc
                    })
                })
                .collect();
            return Tensor::from_vec(out, vec![rows]);
        }

        let mut out = Tensor::zeros(vec![rows]);
        for i in 0..rows {
            let acc = (0..cols).fold(T::zero(), |mut acc, j| {
                acc += self.get(&[i, j]) * other.get(&[j]);
                acc
            });
            out.set(&[i], acc);
        }
        out
    }
}
