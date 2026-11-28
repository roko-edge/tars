use tars::{Loss, MSE, SoftmaxCE, Tensor};

fn c(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-5, "{a} != {b}");
}

#[test]
fn ln2() {
    let t = Tensor::from_vec(vec![1., 0.], vec![2]);
    c(
        SoftmaxCE.forward(&Tensor::from_vec(vec![0., 0.], vec![2]), &t),
        2f32.ln(),
    );

    let x = SoftmaxCE.forward(&Tensor::from_vec(vec![1000., 1000.], vec![2]), &t);
    assert!(x.is_finite());
    c(x, 2f32.ln());
}

#[test]
fn mean() {
    let p = Tensor::from_vec(vec![0., 0., 1., 2.], vec![2, 2]);

    let t = Tensor::from_vec(vec![1., 0., 0., 1.], vec![2, 2]);

    c(
        SoftmaxCE.forward(&p, &t),
        (2f32.ln() + (1f32 + (-1f32).exp()).ln()) / 2.,
    );
}

#[test]
fn grad() {
    let p = Tensor::from_vec(vec![0., 0.], vec![2]);

    let t = Tensor::from_vec(vec![1., 0.], vec![2]);

    assert_eq!(
        SoftmaxCE.backward(&p, &t).storage().as_slice(),
        &[-0.5, 0.5]
    );
}

#[test]
fn fused() {
    let p = Tensor::from_vec(vec![0., 0., 1., 2.], vec![2, 2]);
    let t = Tensor::from_vec(vec![1., 0., 0., 1.], vec![2, 2]);

    let (l, g) = SoftmaxCE.forward_and_backward(&p, &t);
    c(l, SoftmaxCE.forward(&p, &t));

    let b = SoftmaxCE.backward(&p, &t);

    for (a, b) in g.storage().as_slice().iter().zip(b.storage().as_slice()) {
        c(*a, *b);
    }
}

#[test]
fn view() {
    let base = Tensor::from_vec(vec![0., 1., 2., 3., 4., 5.], vec![2, 3]);

    let p = base.transpose(0, 1);

    let q = Tensor::from_vec(vec![0., 3., 1., 4., 2., 5.], vec![3, 2]);

    let t = Tensor::from_vec(vec![1., 0., 0., 1., 1., 0.], vec![3, 2]);

    let (a, ga) = SoftmaxCE.forward_and_backward(&p, &t);

    let (b, gb) = SoftmaxCE.forward_and_backward(&q, &t);

    c(a, b);

    for (x, y) in ga.storage().as_slice().iter().zip(gb.storage().as_slice()) {
        c(*x, *y);
    }
}

#[test]
fn mse() {
    let p = Tensor::from_vec(vec![1., 0.], vec![2]);

    let t = Tensor::from_vec(vec![0., 0.], vec![2]);

    c(MSE.forward(&p, &t), 0.5);
    assert_eq!(MSE.backward(&p, &t).storage().as_slice(), &[1., 0.]);
}
