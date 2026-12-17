use tars::{Loss, MSE, SoftmaxCE, Tensor};

const EPS: f32 = 1e-5;
const EXACT: f32 = 1e-6;

fn close(a: f32, b: f32, tol: f32, msg: &str) {
    let diff = (a - b).abs();
    assert!(
        a.is_finite() && b.is_finite() && diff <= tol,
        "{msg}: {a:?} != {b:?} (diff={diff:.3e}, tol={tol:.1e})"
    );
}

fn check_tensor(t: &Tensor<f32>, shape: &[usize], want: &[f32], tol: f32, msg: &str) {
    assert_eq!(t.shape(), shape, "{msg}: shape {:?}", t.shape());
    let data = t
        .as_slice()
        .unwrap_or_else(|| panic!("{msg}: not contiguous"));
    assert_eq!(data.len(), want.len(), "{msg}: len {}", data.len());
    for (i, (&a, &b)) in data.iter().zip(want).enumerate() {
        close(a, b, tol, &format!("{msg}[{i}]"));
    }
}

fn views_fixture() -> (Tensor<f32>, Tensor<f32>, Tensor<f32>, Tensor<f32>) {
    let p_base = Tensor::from_vec(vec![0., 1., -1., 0., 3., 0.], vec![2, 3]);
    let t_base = Tensor::from_vec(vec![1., 0., 1., 0., 1., 0.], vec![2, 3]);
    let p_view = p_base.transpose(0, 1);
    let t_view = t_base.transpose(0, 1);
    let p_contig = Tensor::from_vec(vec![0., 0., 1., 3., -1., 0.], vec![3, 2]);
    let t_contig = Tensor::from_vec(vec![1., 0., 0., 1., 1., 0.], vec![3, 2]);
    assert!(p_view.as_slice().is_none() && t_view.as_slice().is_none());
    (p_contig, p_view, t_contig, t_view)
}

#[test]
fn softmax_ce_1d() {
    let p2 = Tensor::from_vec(vec![0., 0.], vec![2]);
    let t2 = Tensor::from_vec(vec![1., 0.], vec![2]);
    close(SoftmaxCE.forward(&p2, &t2), 2f32.ln(), EPS, "k=2 loss");
    let g2 = SoftmaxCE.backward(&p2, &t2);
    check_tensor(&g2, &[2], &[-0.5, 0.5], EXACT, "k=2 grad");

    let p3 = Tensor::from_vec(vec![0., 0., 0.], vec![3]);
    let t3 = Tensor::from_vec(vec![0., 1., 0.], vec![3]);
    close(SoftmaxCE.forward(&p3, &t3), 3f32.ln(), EPS, "k=3 loss");
    let g3 = SoftmaxCE.backward(&p3, &t3);
    check_tensor(&g3, &[3], &[1. / 3., -2. / 3., 1. / 3.], EXACT, "k=3 grad");

    let soft = Tensor::from_vec(vec![0.25, 0.75], vec![2]);
    close(SoftmaxCE.forward(&p2, &soft), 2f32.ln(), EPS, "soft loss");
    let gs = SoftmaxCE.backward(&p2, &soft);
    check_tensor(&gs, &[2], &[0.25, -0.25], EXACT, "soft grad");
}

#[test]
fn softmax_ce_extreme() {
    let t = Tensor::from_vec(vec![1., 0.], vec![2]);
    let cases = [
        ("pos_uniform", vec![1000., 1000.], 2f32.ln(), [-0.5, 0.5]),
        ("neg_uniform", vec![-1000., -1000.], 2f32.ln(), [-0.5, 0.5]),
        ("gap_right", vec![1000., 0.], 0., [0., 0.]),
        ("gap_wrong", vec![0., 1000.], 1000., [-1., 1.]),
    ];
    for (name, vals, want_l, want_g) in cases {
        let p = Tensor::from_vec(vals, vec![2]);
        let (l, g) = SoftmaxCE.forward_and_backward(&p, &t);
        close(l, want_l, EPS, name);
        check_tensor(&g, &[2], &want_g, EXACT, name);
    }
}

#[test]
fn softmax_ce_fused() {
    let p = Tensor::from_vec(vec![1., -2., 0.5], vec![3]);
    let t = Tensor::from_vec(vec![0., 0., 1.], vec![3]);
    let (l, g) = SoftmaxCE.forward_and_backward(&p, &t);
    close(l, SoftmaxCE.forward(&p, &t), EPS, "1d loss");
    let b = SoftmaxCE.backward(&p, &t);
    check_tensor(&g, &[3], b.as_slice().unwrap(), EPS, "1d grad");
    close(g.as_slice().unwrap().iter().sum(), 0., EPS, "1d grad sum");
}

#[test]
fn softmax_ce_2d() {
    let p = Tensor::from_vec(vec![0., 0., 1., 2.], vec![2, 2]);
    let t = Tensor::from_vec(vec![1., 0., 0., 1.], vec![2, 2]);
    let shifted = Tensor::from_vec(vec![500., 500., -499., -498.], vec![2, 2]);

    let s0 = 1. / (1. + 1f32.exp());
    let s1 = 1. / (1. + (-1f32).exp());
    let want_l = (2f32.ln() + (1. + (-1f32).exp()).ln()) / 2.;
    let want_g = [-0.25, 0.25, s0 / 2., (s1 - 1.) / 2.];

    close(SoftmaxCE.forward(&p, &t), want_l, EPS, "2d loss");
    check_tensor(
        &SoftmaxCE.backward(&p, &t),
        &[2, 2],
        &want_g,
        EPS,
        "2d grad",
    );
    for (name, input) in [("fused", &p), ("shifted", &shifted)] {
        let (l, g) = SoftmaxCE.forward_and_backward(input, &t);
        close(l, want_l, EPS, name);
        check_tensor(&g, &[2, 2], &want_g, EPS, name);
    }
}

#[test]
fn softmax_ce_views() {
    let (pc, pv, tc, tv) = views_fixture();
    let s1_0 = 1. / (1. + 2f32.exp());
    let s1_1 = 1. / (1. + (-2f32).exp());
    let s2_0 = 1. / (1. + 1f32.exp());
    let s2_1 = 1. / (1. + (-1f32).exp());
    let want_l = (2f32.ln() + (1. + (-2f32).exp()).ln() + (1. + 1f32.exp()).ln()) / 3.;
    let want_g = [
        -0.5 / 3.,
        0.5 / 3.,
        s1_0 / 3.,
        (s1_1 - 1.) / 3.,
        (s2_0 - 1.) / 3.,
        s2_1 / 3.,
    ];
    let combos = [
        ("cc", &pc, &tc),
        ("vc", &pv, &tc),
        ("cv", &pc, &tv),
        ("vv", &pv, &tv),
    ];

    for (name, p, t) in combos {
        close(SoftmaxCE.forward(p, t), want_l, EPS, name);
        check_tensor(&SoftmaxCE.backward(p, t), &[3, 2], &want_g, EPS, name);
        let (l, g) = SoftmaxCE.forward_and_backward(p, t);
        close(l, want_l, EPS, &format!("{name} fused"));
        check_tensor(&g, &[3, 2], &want_g, EPS, &format!("{name} fused"));
    }
}

#[test]
fn mse_1d() {
    let p = Tensor::from_vec(vec![1., -2., 3., 0.5], vec![4]);
    let t = Tensor::from_vec(vec![0., 0., 1., 1.5], vec![4]);
    close(MSE.forward(&p, &t), 2.5, EXACT, "1d loss");
    let g = MSE.backward(&p, &t);
    check_tensor(&g, &[4], &[0.5, -1., 1., -0.5], EXACT, "1d grad");

    let same = Tensor::from_vec(vec![2., -3.5], vec![2]);
    close(MSE.forward(&same, &same), 0., EXACT, "zero loss");
    let gz = MSE.backward(&same, &same);
    check_tensor(&gz, &[2], &[0., 0.], EXACT, "zero grad");
}

#[test]
fn mse_views() {
    let (pc, pv, tc, tv) = views_fixture();
    let want_l = 5. / 3.;
    let want_g = [-1. / 3., 0., 1. / 3., 2. / 3., -2. / 3., 0.];
    let combos = [
        ("cc", &pc, &tc),
        ("vc", &pv, &tc),
        ("cv", &pc, &tv),
        ("vv", &pv, &tv),
    ];

    for (name, p, t) in combos {
        close(MSE.forward(p, t), want_l, EXACT, name);
        check_tensor(&MSE.backward(p, t), &[3, 2], &want_g, EXACT, name);
    }
}

#[test]
fn mse_empty() {
    for shape in [vec![0], vec![0, 3], vec![2, 0]] {
        let e = Tensor::from_vec(vec![], shape.clone());
        close(MSE.forward(&e, &e), 0., EXACT, "empty loss");
        check_tensor(&MSE.backward(&e, &e), &shape, &[], EXACT, "empty grad");
    }
}

#[test]
#[should_panic(expected = "same shape")]
fn mse_shape_mismatch() {
    let p = Tensor::from_vec(vec![0.; 6], vec![2, 3]);
    let t = Tensor::from_vec(vec![0.; 6], vec![3, 2]);
    let _ = MSE.forward(&p, &t);
}

#[test]
#[should_panic(expected = "1d or 2d")]
fn mse_bad_rank() {
    let t = Tensor::from_vec(vec![0.; 4], vec![1, 2, 2]);
    let _ = MSE.forward(&t, &t);
}
