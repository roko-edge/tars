use tars::tensor_core::{MatMul, Tensor};
use tars::ternary_tensor::*;

#[test]
fn mul_scalar_test() {
    let t = Tensor::<f32>::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);

    let u = t.mul_scalar(2.0);
    assert_eq!(u.storage().as_slice(), &[2.0, 4.0, 6.0, 8.0]);

    let u = t.mul_scalar(5.0);
    assert_eq!(u.storage().as_slice(), &[5.0, 10.0, 15.0, 20.0]);

    let u = t.mul_scalar(0.0);
    assert_eq!(u.storage().as_slice(), &[0.0, 0.0, 0.0, 0.0]);

    let u = t.mul_scalar(1.0);
    assert_eq!(u.storage().as_slice(), &[1.0, 2.0, 3.0, 4.0]);

    let u = t.mul_scalar(-2.0);
    assert_eq!(u.storage().as_slice(), &[-2.0, -4.0, -6.0, -8.0]);

    let u = t.mul_scalar(0.5);
    assert_eq!(u.storage().as_slice(), &[0.5, 1.0, 1.5, 2.0]);
}

#[test]
fn mul_scalar_mut_test() {
    let mut t = Tensor::<f32>::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);

    t.mul_scalar_mut(2.0);
    assert_eq!(t.storage().as_slice(), &[2.0, 4.0, 6.0, 8.0]);

    t.mul_scalar_mut(0.5);
    assert_eq!(t.storage().as_slice(), &[1.0, 2.0, 3.0, 4.0]);

    t.mul_scalar_mut(-1.0);
    assert_eq!(t.storage().as_slice(), &[-1.0, -2.0, -3.0, -4.0]);

    t.mul_scalar_mut(3.0);
    assert_eq!(t.storage().as_slice(), &[-3.0, -6.0, -9.0, -12.0]);

    t.mul_scalar_mut(0.0);
    assert_eq!(t.storage().as_slice(), &[0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn div_scalar_test() {
    let t = Tensor::<f32>::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2]);

    let u = t.div_scalar(2.0);
    assert_eq!(u.storage().as_slice(), &[1.0, 2.0, 3.0, 4.0]);

    let u = t.div_scalar(1.0);
    assert_eq!(u.storage().as_slice(), &[2.0, 4.0, 6.0, 8.0]);

    let u = t.div_scalar(4.0);
    assert_eq!(u.storage().as_slice(), &[0.5, 1.0, 1.5, 2.0]);

    let u = t.div_scalar(-2.0);
    assert_eq!(u.storage().as_slice(), &[-1.0, -2.0, -3.0, -4.0]);

    let u = t.div_scalar(0.5);
    assert_eq!(u.storage().as_slice(), &[4.0, 8.0, 12.0, 16.0]);

    let u = t.div_scalar(8.0);
    assert_eq!(u.storage().as_slice(), &[0.25, 0.5, 0.75, 1.0]);
}

#[test]
fn div_scalar_mut_test() {
    let mut t = Tensor::<f32>::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2]);

    t.div_scalar_mut(2.0);
    assert_eq!(t.storage().as_slice(), &[1.0, 2.0, 3.0, 4.0]);

    t.div_scalar_mut(0.5);
    assert_eq!(t.storage().as_slice(), &[2.0, 4.0, 6.0, 8.0]);

    t.div_scalar_mut(-2.0);
    assert_eq!(t.storage().as_slice(), &[-1.0, -2.0, -3.0, -4.0]);

    t.div_scalar_mut(4.0);
    assert_eq!(t.storage().as_slice(), &[-0.25, -0.5, -0.75, -1.0]);

    t.div_scalar_mut(-1.0);
    assert_eq!(t.storage().as_slice(), &[0.25, 0.5, 0.75, 1.0]);
}

#[test]
fn add_test() {
    let t1 = Tensor::<f32>::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2]);
    let t2 = Tensor::<f32>::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2]);
    let t3 = Tensor::<f32>::add(&t1, &t2);
    assert_eq!(t3.storage().as_slice(), &[4.0, 8.0, 12.0, 16.0]);

    let t2 = Tensor::<f32>::from_vec(vec![0.0, 0.0, 0.0, 0.0], vec![2, 2]);
    let t3 = Tensor::<f32>::add(&t1, &t2);
    assert_eq!(t3.storage().as_slice(), &[2.0, 4.0, 6.0, 8.0]);

    let t2 = Tensor::<f32>::from_vec(vec![-2.0, -4.0, -6.0, -8.0], vec![2, 2]);
    let t3 = Tensor::<f32>::add(&t1, &t2);
    assert_eq!(t3.storage().as_slice(), &[0.0, 0.0, 0.0, 0.0]);

    let t2 = Tensor::<f32>::from_vec(vec![1.0, -2.0, 3.0, -4.0], vec![2, 2]);
    let t3 = Tensor::<f32>::add(&t1, &t2);
    assert_eq!(t3.storage().as_slice(), &[3.0, 2.0, 9.0, 4.0]);

    let t2 = Tensor::<f32>::from_vec(vec![0.5, 1.5, 2.5, 3.5], vec![2, 2]);
    let t3 = Tensor::<f32>::add(&t1, &t2);
    assert_eq!(t3.storage().as_slice(), &[2.5, 5.5, 8.5, 11.5]);
}

#[test]
fn test_matmul() {
    let l1 = Tensor::<f32>::from_vec(vec![2.0, 2.0, 2.0, 2.0], vec![2, 2]);
    let l2 = Tensor::<f32>::from_vec(vec![2.0, 2.0, 2.0, 2.0], vec![2, 2]);
    let out = l1.matmul(&l2);

    assert_eq!(out.storage().as_slice(), &[8.0, 8.0, 8.0, 8.0]);
}

#[test]
fn add_mut_test() {
    let mut t1 = Tensor::<f32>::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2]);
    let t2 = Tensor::<f32>::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2]);
    t1.add_mut(&t2);
    assert_eq!(t1.storage().as_slice(), &[4.0, 8.0, 12.0, 16.0]);

    let t2 = Tensor::<f32>::from_vec(vec![0.0, 0.0, 0.0, 0.0], vec![2, 2]);
    t1.add_mut(&t2);
    assert_eq!(t1.storage().as_slice(), &[4.0, 8.0, 12.0, 16.0]);

    let t2 = Tensor::<f32>::from_vec(vec![-2.0, -4.0, -6.0, -8.0], vec![2, 2]);
    t1.add_mut(&t2);
    assert_eq!(t1.storage().as_slice(), &[2.0, 4.0, 6.0, 8.0]);

    let t2 = Tensor::<f32>::from_vec(vec![1.0, -2.0, 3.0, -4.0], vec![2, 2]);
    t1.add_mut(&t2);
    assert_eq!(t1.storage().as_slice(), &[3.0, 2.0, 9.0, 4.0]);

    let t2 = Tensor::<f32>::from_vec(vec![0.5, 1.5, 2.5, 3.5], vec![2, 2]);
    t1.add_mut(&t2);
    assert_eq!(t1.storage().as_slice(), &[3.5, 3.5, 11.5, 7.5]);
}

#[test]
fn sub_test() {
    let t1 = Tensor::<f32>::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2]);
    let t2 = Tensor::<f32>::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2]);
    let t3 = Tensor::<f32>::sub(&t1, &t2);
    assert_eq!(t3.storage().as_slice(), &[0.0, 0.0, 0.0, 0.0]);

    let t2 = Tensor::<f32>::from_vec(vec![0.0, 0.0, 0.0, 0.0], vec![2, 2]);
    let t3 = Tensor::<f32>::sub(&t1, &t2);
    assert_eq!(t3.storage().as_slice(), &[2.0, 4.0, 6.0, 8.0]);

    let t2 = Tensor::<f32>::from_vec(vec![-2.0, -4.0, -6.0, -8.0], vec![2, 2]);
    let t3 = Tensor::<f32>::sub(&t1, &t2);
    assert_eq!(t3.storage().as_slice(), &[4.0, 8.0, 12.0, 16.0]);

    let t2 = Tensor::<f32>::from_vec(vec![4.0, 8.0, 12.0, 16.0], vec![2, 2]);
    let t3 = Tensor::<f32>::sub(&t1, &t2);
    assert_eq!(t3.storage().as_slice(), &[-2.0, -4.0, -6.0, -8.0]);

    let t2 = Tensor::<f32>::from_vec(vec![1.0, -2.0, 3.0, -4.0], vec![2, 2]);
    let t3 = Tensor::<f32>::sub(&t1, &t2);
    assert_eq!(t3.storage().as_slice(), &[1.0, 6.0, 3.0, 12.0]);

    let t2 = Tensor::<f32>::from_vec(vec![0.5, 1.5, 2.5, 3.5], vec![2, 2]);
    let t3 = Tensor::<f32>::sub(&t1, &t2);
    assert_eq!(t3.storage().as_slice(), &[1.5, 2.5, 3.5, 4.5]);
}

#[test]
fn sub_mut_test() {
    let mut t1 = Tensor::<f32>::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2]);
    let t2 = Tensor::<f32>::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2]);
    t1.sub_mut(&t2);
    assert_eq!(t1.storage().as_slice(), &[0.0, 0.0, 0.0, 0.0]);

    let t2 = Tensor::<f32>::from_vec(vec![0.0, 0.0, 0.0, 0.0], vec![2, 2]);
    t1.sub_mut(&t2);
    assert_eq!(t1.storage().as_slice(), &[0.0, 0.0, 0.0, 0.0]);

    let t2 = Tensor::<f32>::from_vec(vec![-2.0, -4.0, -6.0, -8.0], vec![2, 2]);
    t1.sub_mut(&t2);
    assert_eq!(t1.storage().as_slice(), &[2.0, 4.0, 6.0, 8.0]);

    let t2 = Tensor::<f32>::from_vec(vec![4.0, 8.0, 12.0, 16.0], vec![2, 2]);
    t1.sub_mut(&t2);
    assert_eq!(t1.storage().as_slice(), &[-2.0, -4.0, -6.0, -8.0]);

    let t2 = Tensor::<f32>::from_vec(vec![1.0, -2.0, 3.0, -4.0], vec![2, 2]);
    t1.sub_mut(&t2);
    assert_eq!(t1.storage().as_slice(), &[-3.0, -2.0, -9.0, -4.0]);

    let t2 = Tensor::<f32>::from_vec(vec![0.5, 1.5, 2.5, 3.5], vec![2, 2]);
    t1.sub_mut(&t2);
    assert_eq!(t1.storage().as_slice(), &[-3.5, -3.5, -11.5, -7.5]);
}

#[test]
fn zeros_test() {
    let t: Tensor<f32> = Tensor::zeros(vec![2, 2]);
    assert_eq!(t.storage().as_slice(), &[0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn storage_idx_test() {
    let t = Tensor::<f32>::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    assert_eq!(t.storage_idx(&[0, 0]), 0);
    assert_eq!(t.storage_idx(&[0, 2]), 2);
    assert_eq!(t.storage_idx(&[1, 0]), 3);
    assert_eq!(t.storage_idx(&[1, 2]), 5);
}

#[test]
fn contiguous_strides_test() {
    let strides = Tensor::<f32>::contiguous_strides(&[2, 3, 4]);
    assert_eq!(strides, &[12, 4, 1]);
}

#[test]
fn packed_storage_crosses_word_boundary() {
    let mut data = vec![T3::Zero; 65];

    data[0] = T3::Neg;
    data[31] = T3::Pos;
    data[32] = T3::Neg;
    data[64] = T3::Pos;

    let mut tensor = Tensor::<T3>::from_vec(data, vec![65]);

    assert_eq!(tensor.storage_ref().words().len(), 3);
    assert_eq!(tensor.get(&[31]), T3::Pos);
    assert_eq!(tensor.get(&[32]), T3::Neg);

    tensor.set(&[32], T3::Pos);

    assert_eq!(tensor.get(&[32]), T3::Pos);
    assert_eq!(tensor.get(&[0]), T3::Neg);
    assert_eq!(tensor.get(&[64]), T3::Pos);
}

#[test]
fn packed_storage_is_copy_on_write() {
    let mut a = Tensor::<T3>::from_vec(vec![T3::Neg, T3::Zero], vec![2]);
    let b = a.clone();
    a.set(&[0], T3::Pos);

    assert_eq!(a.get(&[0]), T3::Pos);
    assert_eq!(b.get(&[0]), T3::Neg);
}

#[test]
pub fn tensor_map_operations_test() {
     let mut t = Tensor::<f32>::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
     t.mul_scalar_mut(2.0);
     assert_eq!(t.storage().as_slice(), &[2.0, 4.0, 6.0, 8.0]);
}

