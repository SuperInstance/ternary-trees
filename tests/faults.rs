use ternary_trees::*;

fn rng(x: &mut u64) -> u64 {
    *x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
    *x >> 33
}

fn label(v: i8) -> Ternary {
    Ternary::from_i8(v).unwrap()
}

/// Ninety rows whose label is the feature.
fn identity() -> Vec<Sample> {
    (0..90)
        .map(|i| (vec![i % 3 - 1], label(i % 3 - 1)))
        .collect()
}

#[test]
fn forest_learns_label_equals_feature() {
    let s = identity();
    let mut f = RandomForest::new(5, 5, 1, 1);
    f.fit(&s);
    assert_eq!(f.accuracy(&s), 1.0);
}

#[test]
fn a_two_valued_feature_splits() {
    let s: Vec<Sample> = (0..40)
        .map(|i| (vec![i % 2 * 2 - 1], label(i % 2 * 2 - 1)))
        .collect();
    let mut t = TernaryDecisionTree::new(5, 1);
    t.fit(&s);
    assert_eq!(t.predict(&[-1]), Some(Ternary::Neg));
    assert_eq!(t.predict(&[1]), Some(Ternary::Pos));
}

#[test]
fn an_empty_branch_answers_with_the_majority_not_neg() {
    let s: Vec<Sample> = (0..30)
        .map(|i| {
            if i < 10 {
                (vec![-1], Ternary::Zero)
            } else {
                (vec![1], Ternary::Pos)
            }
        })
        .collect();
    let mut t = TernaryDecisionTree::new(5, 1);
    t.fit(&s);
    // Nothing was below -1 in training.
    assert_eq!(t.predict(&[-2]), Some(Ternary::Pos));
}

#[test]
fn pruning_keeps_what_no_validation_row_reaches_and_never_loses_accuracy() {
    let mut x = 3;
    for _ in 0..1500 {
        let mut rows = |n: u64| -> Vec<Sample> {
            (0..n)
                .map(|_| {
                    let f: Vec<i8> = (0..3).map(|_| (rng(&mut x) % 3) as i8 - 1).collect();
                    let l = if rng(&mut x) % 4 < 1 {
                        label((rng(&mut x) % 3) as i8 - 1)
                    } else {
                        label(f[0].max(f[1]))
                    };
                    (f, l)
                })
                .collect()
        };
        let (train, valid) = (rows(60), rows(12));
        let mut t = TernaryDecisionTree::new(4, 1);
        t.fit(&train);
        let right = |t: &TernaryDecisionTree| {
            valid
                .iter()
                .filter(|(f, l)| t.predict(f) == Some(*l))
                .count()
        };
        let before = right(&t);
        let mut p = t.clone();
        p.prune(&valid);
        assert!(right(&p) >= before);
        assert!(p.count_leaves() <= t.count_leaves());
    }
}

/// Only rows with `a == 1` depend on `b`. Scoring that node on every row, most
/// of which have `a == -1`, would throw it away.
#[test]
fn pruning_routes_rows() {
    let mut s = Vec::new();
    for _ in 0..10 {
        for (a, b, l) in [(-1, -1, -1), (-1, 1, -1), (1, -1, 0), (1, 1, 1)] {
            s.push((vec![a, b], label(l)));
        }
    }
    let mut t = TernaryDecisionTree::new(5, 1);
    t.fit(&s);
    let mut valid: Vec<Sample> = vec![(vec![-1, -1], Ternary::Neg); 5];
    valid.push((vec![1, 1], Ternary::Pos));
    valid.push((vec![1, -1], Ternary::Zero));
    t.prune(&valid);
    assert_eq!(t.predict(&[1, 1]), Some(Ternary::Pos));
    assert_eq!(t.predict(&[1, -1]), Some(Ternary::Zero));
}

#[test]
fn importance_is_high_for_the_real_feature_only() {
    let mut x = 5;
    let s: Vec<Sample> = (0..600)
        .map(|_| {
            let a = (rng(&mut x) % 3) as i8 - 1;
            (vec![a, 0], label(a))
        })
        .collect();
    let mut f = RandomForest::new(9, 5, 1, 1);
    f.fit(&s);
    let imp = f.feature_importance(&s, 3);
    println!("importance {imp:?}");
    assert!(imp[0] > 0.5, "{imp:?}");
    assert_eq!(&imp[1..], [0.0, 0.0]);
}

/// Sorted data defeats reversing a column: reversed, an even column is unchanged.
#[test]
fn importance_shuffles_rather_than_reverses() {
    let s: Vec<Sample> = (0..60)
        .map(|i| {
            let v = if !(15..45).contains(&i) { -1 } else { 1 };
            (vec![v], label(v))
        })
        .collect();
    let mut f = RandomForest::new(5, 5, 1, 1);
    f.fit(&s);
    let imp = f.feature_importance(&s, 1);
    assert!(imp[0] > 0.2, "{imp:?}");
}
