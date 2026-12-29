//! What a clip shows and which of its frames a call answers. The fake reads no video: a clip lasts
//! one second for each 64 KiB it holds, and each second shows four frames that do not last equally
//! long, so that a frame number times a rate gives a wrong time. The sample times are walked and
//! not the frames, so a call costs what it answers.

use std::time::Duration;

use op_vision_proto::v1beta1::Sampling;

use crate::{State, clock};

const BYTES_PER_SECOND: u64 = 65_536;
/// When the frames of each second start.
const FRAMES_MS: [u64; 4] = [0, 100, 200, 600];
const DEFAULT_EVERY: Duration = Duration::from_secs(1);

const SECOND: u128 = 1_000_000_000;
const MILLISECOND: u128 = 1_000_000;

/// A clip as the sampling sees it.
#[derive(Clone, Copy)]
pub(crate) struct Media {
    seconds: u64,
    /// No frame from this time on decodes.
    cut: Option<Duration>,
}

/// What one call answers of a clip.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Picked {
    /// The times of the frames, ascending.
    pub(crate) frames: Vec<Duration>,
    /// The first sample time that picks a frame above the most that may be answered.
    pub(crate) next: Option<Duration>,
    /// The time of the first frame that does not decode, when a sample time needs it or a later one.
    pub(crate) first_missing: Option<Duration>,
}

impl Media {
    pub(crate) fn of(size: u64, cut: Option<Duration>) -> Self {
        Self {
            seconds: size.div_ceil(BYTES_PER_SECOND),
            cut,
        }
    }

    pub(crate) fn duration(self) -> Duration {
        Duration::from_secs(self.seconds)
    }

    /// Whether not even the first frame decodes.
    pub(crate) fn unreadable(self) -> bool {
        self.cut.is_some_and(|cut| cut.is_zero())
    }

    /// The start of the first frame at or after the cut, if the clip has one.
    fn first_missing(self) -> Option<u128> {
        let cut = self.cut?.as_nanos();
        let (shown, next) = around(cut);
        let first = if shown == cut { shown } else { next };
        (first < self.duration().as_nanos()).then_some(first)
    }
}

/// The start of the frame shown at `time` and of the one after it.
fn around(time: u128) -> (u128, u128) {
    let second = time - time % SECOND;
    let starts = FRAMES_MS.map(|ms| second + u128::from(ms) * MILLISECOND);
    let shown = starts.into_iter().rfind(|start| *start <= time);
    let next = starts.into_iter().find(|start| *start > time);
    (shown.unwrap_or(second), next.unwrap_or(second + SECOND))
}

/// The frames `sampling` picks, at most `most` of them.
pub(crate) fn pick(media: Media, sampling: &Sampling, most: usize, state: &State) -> Picked {
    let start = clock::duration(sampling.start_offset).unwrap_or_default();
    let every = clock::duration(sampling.every)
        .filter(|every| !(every.is_zero() && planted!(state, EveryZeroIsDefault)))
        .unwrap_or(DEFAULT_EVERY)
        .as_nanos();
    let whole = media.duration();
    let end = clock::duration(sampling.end_offset)
        .filter(|_| !planted!(state, EndOffsetIgnored))
        .map_or(whole, |end| end.min(whole))
        .as_nanos();
    let anchor = if planted!(state, GridFromZero) {
        0
    } else {
        start.as_nanos()
    };
    let sample_from = |time: u128| {
        if every == 0 {
            time
        } else {
            anchor + (time - anchor).div_ceil(every) * every
        }
    };
    let first_missing = media.first_missing();
    let mut picked = Picked {
        frames: Vec::new(),
        next: None,
        first_missing: None,
    };
    let mut sample = sample_from(start.as_nanos());
    while sample < end {
        let (shown, next) = around(sample);
        if picked.frames.len() >= most {
            picked.next = Some(Duration::from_nanos_u128(sample));
            break;
        }
        if first_missing.is_some_and(|missing| shown >= missing) {
            picked.first_missing = first_missing.map(Duration::from_nanos_u128);
            break;
        }
        picked.frames.push(Duration::from_nanos_u128(shown));
        sample = sample_from(next);
    }
    picked
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: usize = usize::MAX;

    fn ms(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    fn wire(ms: u64) -> Option<prost_types::Duration> {
        prost_types::Duration::try_from(self::ms(ms)).ok()
    }

    /// `[every, start, end]` in milliseconds.
    fn sampling([every, start, end]: [Option<u64>; 3]) -> Sampling {
        Sampling {
            every: every.and_then(wire),
            start_offset: start.and_then(wire),
            end_offset: end.and_then(wire),
            max_frames: 0,
        }
    }

    fn state() -> State {
        State {
            limits: crate::default_limits(),
            keys: Vec::new(),
            calls: std::sync::atomic::AtomicU64::new(0),
            #[cfg(feature = "test-support")]
            defect: None,
        }
    }

    fn two_seconds(cut: Option<u64>) -> Media {
        Media::of(2 * BYTES_PER_SECOND, cut.map(ms))
    }

    fn picked(asked: [Option<u64>; 3], cut: Option<u64>, most: usize) -> Picked {
        pick(two_seconds(cut), &sampling(asked), most, &state())
    }

    fn times(asked: [Option<u64>; 3]) -> Vec<u64> {
        let picked = picked(asked, None, ALL);
        assert_eq!((picked.next, picked.first_missing), (None, None));
        let millis = |time: &Duration| u64::try_from(time.as_millis()).unwrap();
        picked.frames.iter().map(millis).collect()
    }

    #[test]
    fn the_grid_starts_at_the_start_and_picks_the_frame_shown_then() {
        assert_eq!(times([None, None, None]), [0, 1000]);
        assert_eq!(times([None, Some(700), None]), [600, 1600]);
        // 150, 450, 750, 1050 .. 1950: the frame at 200 is shown at 450.
        assert_eq!(
            times([Some(300), Some(150), None]),
            [100, 200, 600, 1000, 1200, 1600]
        );
    }

    #[test]
    fn a_frame_that_covers_many_sample_times_is_picked_once() {
        let every_frame = [0, 100, 200, 600, 1000, 1100, 1200, 1600];
        assert_eq!(times([Some(1), None, None]), every_frame);
        assert_eq!(times([Some(0), None, None]), every_frame);
    }

    #[test]
    fn the_end_is_not_part_of_the_range() {
        assert_eq!(times([Some(0), Some(200), Some(1000)]), [200, 600]);
        assert_eq!(times([Some(0), Some(200), Some(1001)]), [200, 600, 1000]);
        // The frame at 200 is shown from 200 to 600: it is the one frame of this range.
        assert_eq!(times([Some(0), Some(300), Some(301)]), [200]);
        assert_eq!(times([Some(1000), Some(0), Some(1000)]), [0]);
    }

    #[test]
    fn a_start_past_the_end_of_the_clip_picks_nothing() {
        assert_eq!(times([Some(0), Some(2000), None]), [] as [u64; 0]);
        let longest = Sampling {
            every: Some(prost_types::Duration {
                seconds: i64::MAX,
                nanos: 0,
            }),
            ..Sampling::default()
        };
        let picked = pick(two_seconds(None), &longest, ALL, &state());
        assert_eq!(picked.frames, [ms(0)]);
    }

    #[test]
    fn a_call_that_goes_on_loses_and_repeats_no_frame() {
        for every in [0, 1, 70, 300, 1000] {
            let whole = times([Some(every), Some(150), Some(1950)]);
            let mut joined = Vec::new();
            let mut start = Some(ms(150));
            while let Some(at) = start {
                let from = Sampling {
                    start_offset: prost_types::Duration::try_from(at).ok(),
                    ..sampling([Some(every), None, Some(1950)])
                };
                let part = pick(two_seconds(None), &from, 2, &state());
                joined.extend(part.frames);
                start = part.next;
            }
            let whole: Vec<Duration> = whole.into_iter().map(ms).collect();
            assert_eq!(joined, whole, "every {every} ms");
        }
    }

    #[test]
    fn exactly_as_many_frames_as_allowed_is_not_truncated() {
        assert_eq!(picked([Some(0), None, None], None, 8).next, None);
        assert_eq!(picked([Some(0), None, None], None, 7).next, Some(ms(1600)));
    }

    #[test]
    fn a_clip_that_stops_decoding_names_the_first_frame_it_misses() {
        let cut = picked([Some(0), None, None], Some(150), ALL);
        assert_eq!(cut.frames, [ms(0), ms(100)]);
        assert_eq!(cut.first_missing, Some(ms(200)));
        assert_eq!(cut.next, None);
        // The next sample time passes over the first missing frame: the time is still its own.
        let sparse = picked([Some(1000), None, None], Some(150), ALL);
        assert_eq!(sparse.first_missing, Some(ms(200)));
        // Nothing past the cut was asked for.
        let before = picked([Some(0), None, Some(200)], Some(150), ALL);
        assert_eq!(before.first_missing, None);
        // A cut after the last frame misses none.
        assert_eq!(
            picked([Some(0), None, None], Some(1601), ALL).first_missing,
            None
        );
    }
}
