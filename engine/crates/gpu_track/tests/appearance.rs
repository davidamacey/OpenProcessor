//! The appearance seam: features, the gallery's similarity rules, the track vector, the merge.

use gpu_track::appearance::{
    AppearanceError, BOT_SORT_ALPHA, Feature, Gallery, GalleryRule, normalize,
};

fn feat(values: &[f32]) -> Feature {
    Feature::new(values.to_vec(), values.len()).expect("a valid feature")
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

#[test]
fn normalize_gives_unit_norm() {
    let mut v = [3.0f32, 4.0];
    normalize(&mut v).unwrap();
    assert!(close(v[0], 0.6) && close(v[1], 0.8));
}

#[test]
fn zero_nan_and_infinite_features_are_refused() {
    for bad in [
        vec![0.0f32, 0.0],
        vec![f32::NAN, 1.0],
        vec![f32::INFINITY, 1.0],
    ] {
        assert_eq!(
            Feature::new(bad.clone(), 2),
            Err(AppearanceError::Degenerate)
        );
        let mut copy = bad;
        assert_eq!(normalize(&mut copy), Err(AppearanceError::Degenerate));
    }
}

#[test]
fn a_wrong_dimension_is_refused() {
    assert_eq!(
        Feature::new(vec![1.0, 0.0, 0.0], 2),
        Err(AppearanceError::Dimension {
            expected: 2,
            got: 3
        })
    );
    let mut gallery = Gallery::new(GalleryRule::Max, 2, 2).unwrap();
    assert_eq!(
        gallery.push(0, feat(&[1.0, 0.0, 0.0])),
        Err(AppearanceError::Dimension {
            expected: 2,
            got: 3
        })
    );
    assert!(gallery.is_empty());
    assert_eq!(gallery.similarity(&feat(&[1.0, 0.0, 0.0])), None);
}

#[test]
fn gallery_settings_are_checked() {
    assert!(Gallery::new(GalleryRule::Max, 0, 2).is_err());
    assert!(Gallery::new(GalleryRule::Max, 2, 0).is_err());
    for alpha in [-0.1, 1.0, f32::NAN] {
        assert!(Gallery::new(GalleryRule::Ema { alpha }, 1, 2).is_err());
    }
}

#[test]
fn the_ring_keeps_at_most_history_size_and_scores_the_maximum() {
    let mut gallery = Gallery::new(GalleryRule::Max, 2, 2).unwrap();
    assert_eq!(gallery.similarity(&feat(&[1.0, 0.0])), None);
    gallery.push(0, feat(&[1.0, 0.0])).unwrap();
    gallery.push(1, feat(&[0.0, 1.0])).unwrap();
    // Both stored: the best of cos 1 and cos 0.
    assert!(close(gallery.similarity(&feat(&[1.0, 0.0])).unwrap(), 1.0));
    gallery.push(2, feat(&[0.0, -1.0])).unwrap();
    assert_eq!(gallery.len(), 2);
    // (1, 0) was evicted: remaining (0, 1) and (0, -1) give 0 against (1, 0).
    assert!(close(gallery.similarity(&feat(&[1.0, 0.0])).unwrap(), 0.0));
    assert!(close(gallery.similarity(&feat(&[0.0, -1.0])).unwrap(), 1.0));
}

#[test]
fn the_ema_rule_matches_bot_sort_on_a_hand_computed_sequence() {
    assert!(close(BOT_SORT_ALPHA, 0.9));
    let mut gallery = Gallery::new(
        GalleryRule::Ema {
            alpha: BOT_SORT_ALPHA,
        },
        30,
        2,
    )
    .unwrap();
    // The first feature is taken as is.
    gallery.push(0, feat(&[1.0, 0.0])).unwrap();
    assert_eq!(gallery.len(), 1);
    // e1 = 0.9 (1, 0) + 0.1 (0, 1) = (0.9, 0.1); / sqrt(0.82) = (0.993884, 0.110432).
    gallery.push(1, feat(&[0.0, 1.0])).unwrap();
    let e1 = gallery.summary().unwrap();
    assert!(close(e1.as_slice()[0], 0.993_884) && close(e1.as_slice()[1], 0.110_432));
    // e2 = 0.9 e1 + 0.1 (0, 1) = (0.894496, 0.199389); / sqrt(0.83988) = (0.976037, 0.217567).
    gallery.push(2, feat(&[0.0, 1.0])).unwrap();
    let e2 = gallery.summary().unwrap();
    assert!(close(e2.as_slice()[0], 0.976_037) && close(e2.as_slice()[1], 0.217_567));
    assert_eq!(gallery.len(), 1);
    // The similarity is the cosine to the smoothed vector.
    assert!(close(
        gallery.similarity(&feat(&[1.0, 0.0])).unwrap(),
        0.976_037
    ));
}

#[test]
fn summary_is_unit_norm_and_equals_the_normalised_mean() {
    let mut gallery = Gallery::new(GalleryRule::Max, 4, 3).unwrap();
    assert!(gallery.summary().is_none());
    let rows = [[1.0f32, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, 1.0]];
    for (t, row) in rows.iter().enumerate() {
        gallery.push(t as u64, feat(row)).unwrap();
    }
    let summary = gallery.summary().unwrap();
    let norm: f32 = summary.as_slice().iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(close(norm, 1.0));
    // Mean of the unit vectors, normalised, computed here independently.
    let s = 1.0 / 3.0f32.sqrt();
    let mean = [1.0 + s, 1.0 + s, s];
    let mean_norm = mean.iter().map(|v| v * v).sum::<f32>().sqrt();
    for (got, want) in summary.as_slice().iter().zip(mean) {
        assert!(close(*got, want / mean_norm));
    }
}

#[test]
fn features_that_cancel_have_no_summary() {
    let mut gallery = Gallery::new(GalleryRule::Max, 2, 2).unwrap();
    gallery.push(0, feat(&[1.0, 0.0])).unwrap();
    gallery.push(1, feat(&[-1.0, 0.0])).unwrap();
    assert!(gallery.summary().is_none());
}

#[test]
fn merge_keeps_the_newest_history_size_by_time() {
    let mut a = Gallery::new(GalleryRule::Max, 3, 2).unwrap();
    let mut b = Gallery::new(GalleryRule::Max, 3, 2).unwrap();
    // a: times 0, 4; b: times 1, 5 (distinct directions so the survivors can be told apart).
    a.push(0, feat(&[1.0, 0.0])).unwrap();
    a.push(4, feat(&[0.0, 1.0])).unwrap();
    b.push(1, feat(&[1.0, 1.0])).unwrap();
    b.push(5, feat(&[-1.0, 0.0])).unwrap();
    a.merge(b).unwrap();
    assert_eq!(a.len(), 3);
    // Times 0 (1, 0) is the oldest and dropped; (1, 0) now scores below the kept (1, 1)/sqrt2.
    let probe = feat(&[1.0, 0.0]);
    assert!(close(
        a.similarity(&probe).unwrap(),
        std::f32::consts::FRAC_1_SQRT_2
    ));
    // Time order, not push order: the kept ring is 1, 4, 5, so the next push evicts time 1.
    a.push(6, feat(&[0.0, -1.0])).unwrap();
    assert!(a.similarity(&probe).unwrap() < 1e-5);
}

#[test]
fn merge_refuses_mismatches_and_the_ema_rule() {
    let mut a = Gallery::new(GalleryRule::Max, 3, 2).unwrap();
    assert_eq!(
        a.merge(Gallery::new(GalleryRule::Max, 2, 2).unwrap()),
        Err(AppearanceError::Mismatch)
    );
    assert_eq!(
        a.merge(Gallery::new(GalleryRule::Max, 3, 4).unwrap()),
        Err(AppearanceError::Mismatch)
    );
    let ema = GalleryRule::Ema { alpha: 0.9 };
    let mut e = Gallery::new(ema, 3, 2).unwrap();
    assert_eq!(
        e.merge(Gallery::new(ema, 3, 2).unwrap()),
        Err(AppearanceError::MergeEma)
    );
}
