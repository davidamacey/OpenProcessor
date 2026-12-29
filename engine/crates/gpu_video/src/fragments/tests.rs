use mp4_atom::{Tfdt, Tfhd, Traf, Trun, TrunEntry, TrunSamples};

use super::*;

fn traf(tfhd: Tfhd, tfdt: Option<u64>, runs: Vec<Trun>) -> Traf {
    Traf {
        tfhd: Tfhd {
            track_id: 1,
            ..tfhd
        },
        tfdt: tfdt.map(|base_media_decode_time| Tfdt {
            base_media_decode_time,
        }),
        trun: runs,
        ..Traf::default()
    }
}

fn run(offset: Option<i32>, entries: Vec<TrunEntry>) -> Trun {
    Trun {
        data_offset: offset,
        samples: TrunSamples::Explicit(entries),
    }
}

fn entry(size: u32, duration: u32, key: bool, cts: i64) -> TrunEntry {
    TrunEntry {
        duration: Some(duration),
        size: Some(size),
        flags: Some(if key { 0x0200_0000 } else { 0x0101_0000 }),
        cts: Some(cts),
    }
}

const TREX: Defaults = Defaults {
    duration: 0,
    size: 0,
    flags: 0,
};

fn add(
    traf: &Traf,
    moof_at: u64,
    trex: Defaults,
    next: i64,
) -> Result<(Vec<Sample>, i64), VideoError> {
    let bounds = Bounds {
        file_len: 1_000_000,
        reading: Reading::VIDEO,
    };
    let mut out = Vec::new();
    let end = each_sample(traf, moof_at, (trex, next), |sample| {
        bounds.hold(&sample, out.len())?;
        out.push(sample);
        Ok(())
    })?;
    Ok((out, end))
}

#[test]
fn samples_follow_the_runs_data_offset_one_after_the_other_from_the_moof() {
    let t = traf(
        Tfhd::default(),
        Some(0),
        vec![run(
            Some(100),
            vec![entry(10, 40, true, 0), entry(20, 40, false, 0)],
        )],
    );
    let (samples, end) = add(&t, 5000, TREX, 0).expect("reads");
    assert_eq!(samples[0].offset, 5100);
    assert_eq!(samples[1].offset, 5110);
    assert_eq!((samples[0].size, samples[1].size), (10, 20));
    assert_eq!(end, 80);
}

#[test]
fn a_base_data_offset_replaces_the_moof_as_the_base() {
    let t = traf(
        Tfhd {
            base_data_offset: Some(700),
            ..Tfhd::default()
        },
        Some(0),
        vec![run(Some(8), vec![entry(10, 40, true, 0)])],
    );
    assert_eq!(add(&t, 5000, TREX, 0).expect("reads").0[0].offset, 708);
}

#[test]
fn a_run_without_a_data_offset_continues_after_the_run_before() {
    let t = traf(
        Tfhd::default(),
        Some(0),
        vec![
            run(Some(100), vec![entry(10, 40, true, 0)]),
            run(None, vec![entry(30, 40, false, 0)]),
        ],
    );
    let (samples, _) = add(&t, 0, TREX, 0).expect("reads");
    assert_eq!(samples[1].offset, 110);
}

#[test]
fn fields_a_run_leaves_out_come_from_the_tfhd_then_the_trex() {
    let from_tfhd = traf(
        Tfhd {
            default_sample_size: Some(7),
            default_sample_duration: Some(30),
            default_sample_flags: Some(0x0101_0000),
            ..Tfhd::default()
        },
        Some(0),
        vec![Trun {
            data_offset: Some(0),
            samples: TrunSamples::Inherited {
                count: 3,
                first_flags: Some(0x0200_0000),
            },
        }],
    );
    let (s, end) = add(&from_tfhd, 0, TREX, 0).expect("reads");
    assert_eq!(s.iter().map(|x| x.size).collect::<Vec<_>>(), [7, 7, 7]);
    assert_eq!(s.iter().map(|x| x.pts).collect::<Vec<_>>(), [0, 30, 60]);
    assert_eq!(
        s.iter().map(|x| x.key).collect::<Vec<_>>(),
        [true, false, false]
    );
    assert_eq!(end, 90);

    let trex = Defaults {
        duration: 50,
        size: 4,
        flags: 0x0101_0000,
    };
    let bare = traf(
        Tfhd::default(),
        Some(0),
        vec![Trun {
            data_offset: Some(0),
            samples: TrunSamples::Inherited {
                count: 2,
                first_flags: None,
            },
        }],
    );
    let (s, _) = add(&bare, 0, trex, 0).expect("reads");
    assert_eq!((s[1].size, s[1].pts, s[1].key), (4, 50, false));
}

#[test]
fn the_composition_offset_moves_the_presentation_time_not_the_decode_time() {
    let t = traf(
        Tfhd::default(),
        Some(1000),
        vec![run(
            Some(0),
            vec![entry(1, 100, true, 200), entry(1, 100, false, -100)],
        )],
    );
    let (s, end) = add(&t, 0, TREX, 0).expect("reads");
    assert_eq!((s[0].pts, s[1].pts), (1200, 1000));
    assert_eq!(end, 1200);
}

#[test]
fn without_a_tfdt_the_decode_time_runs_on_from_the_last_fragment() {
    let t = traf(
        Tfhd::default(),
        None,
        vec![run(Some(0), vec![entry(1, 100, true, 0)])],
    );
    assert_eq!(add(&t, 0, TREX, 4000).expect("reads").0[0].pts, 4000);
}

#[test]
fn a_sample_past_the_end_of_the_file_is_a_sample_table_error() {
    let t = traf(
        Tfhd::default(),
        Some(0),
        vec![run(Some(999_999), vec![entry(10, 40, true, 0)])],
    );
    assert!(matches!(
        add(&t, 0, TREX, 0),
        Err(VideoError::SampleTable(_))
    ));
}

#[test]
fn a_data_offset_before_the_start_of_the_file_is_refused() {
    let t = traf(
        Tfhd::default(),
        Some(0),
        vec![run(Some(-10), vec![entry(10, 40, true, 0)])],
    );
    assert!(matches!(
        add(&t, 4, TREX, 0),
        Err(VideoError::SampleTable(_))
    ));
}
