use crate::Module;
use crate::data::Data;
use crate::decision::Decision;
use crate::sequential::Sequential;

// NOTE: mcnemar test consider independence between each sample pair (Eliasziw, M.; Donner, A. (1991)). So, wouldn't be useful to
// apply it on a recursive model time-series forecasting problem.
//
// Other useful metrics:
// Diebold-Mariano,
// Wilcoxon,
// Friedman

// Null hypotesis -> There is no statistical discrepancy between the two analyzed groups
// Alternative hypotesis -> ~Null hypotesis

pub fn mcnemar_statistic(b: usize, c: usize, correction: bool) -> f64 {
    let diff = b.abs_diff(c) as f64;

    let numerator = if correction {
        (diff - 1.0).max(0.0).powi(2)
    } else {
        diff.powi(2)
    };

    let denominator = (b + c) as f64;

    // when b + c == 0, the test has no relevance
    if denominator == 0.0 {
        return denominator;
    }

    numerator / denominator
}

// Generates a contigency matrix using two already trained models
pub fn contingency_matrix(
    model_a: &Sequential,
    model_b: &Sequential,
    dataset: &[Data],
    decision: &impl Decision,
) -> Vec<Vec<i32>> {
    assert!(
        !dataset.is_empty(),
        "Can't compare two models with empty data."
    );

    let mut case_1 = 0;
    let mut case_2 = 0;
    let mut case_3 = 0;
    let mut case_4 = 0;

    for sample in dataset {
        let a_pred = model_a.forward(&sample.input);
        let b_pred = model_b.forward(&sample.input);

        let ok_a = decision.is_correct(&a_pred, &sample.target);
        let ok_b = decision.is_correct(&b_pred, &sample.target);

        match (ok_a, ok_b) {
            (true, true) => case_1 += 1,
            (true, false) => case_2 += 1,
            (false, true) => case_3 += 1,
            (false, false) => case_4 += 1,
        }
    }

    vec![vec![case_1, case_2], vec![case_3, case_4]]
}

// Returns the numerical mcnemar test value by a contigency matrix
pub fn mcnemar_from_matrix(contigency_matrix: &[Vec<i32>], correction: bool) -> f64 {
    mcnemar_statistic(
        contigency_matrix[0][1] as usize, // b
        contigency_matrix[1][0] as usize, // c
        correction,
    )
}
