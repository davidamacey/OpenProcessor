//! Which frames of a clip a call is answered: the contract's `Sampling` over the frame times the
//! container states. The sample times are walked and not the frames, so a call costs what it answers.
//! The whole of it is known before the first frame is decoded.

use std::time::Duration;

use gpu_video::facts::ClipFacts;
use op_vision_proto::v1beta1::Sampling;

use crate::video::clip::ClipFrames;

/// The time between two sample times of a call that states none.
const DEFAULT_EVERY: Duration = Duration::from_secs(1);

const NS_PER_US: i128 = 1000;

/// What of a clip is analysed and what of it is answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Picked {
    /// The frames for the decoder; `None` when no sample time picks a frame.
    pub(crate) frames: Option<ClipFrames>,
    /// The first sample time that picks a frame over the most that may be answered.
    pub(crate) next: Option<Duration>,
    /// The time of the first frame the file lacks, when a sample time needs it or a later one.
    pub(crate) cut_us: Option<i64>,
}

fn ns(at_us: i64) -> i128 {
    i128::from(at_us) * NS_PER_US
}

/// A time a request states, `None` when it states none. The bounds refused a negative one.
fn asked(time: Option<prost_types::Duration>) -> Option<i128> {
    let time = time?;
    Some(i128::from(time.seconds) * 1_000_000_000 + i128::from(time.nanos))
}

/// The sample times of a call, in nanoseconds.
struct Grid {
    start: i128,
    every: i128,
}

impl Grid {
    /// The first sample time at or after `at`, which is not before the start.
    fn from(&self, at: i128) -> i128 {
        if self.every == 0 {
            return at;
        }
        let since = at - self.start;
        let steps = since.div_euclid(self.every) + i128::from(since.rem_euclid(self.every) != 0);
        self.start + steps * self.every
    }
}

/// The frames `sampling` picks of the clip, at most `most` of them. The frames between them are
/// analysed too up to the end of the range when objects are followed (`tracks`).
pub(crate) fn pick(facts: &ClipFacts, sampling: &Sampling, most: usize, tracks: bool) -> Picked {
    let mut times = facts.frames.clone();
    times.sort_unstable();
    times.dedup();
    let grid = Grid {
        start: asked(sampling.start_offset).unwrap_or(0),
        every: asked(sampling.every).unwrap_or(DEFAULT_EVERY.as_nanos() as i128),
    };
    let last = ns(facts.end_us);
    let end = asked(sampling.end_offset).map_or(last, |end| end.min(last));
    let mut picked: Vec<i64> = Vec::new();
    let (mut next, mut cut_us) = (None, None);
    let mut sample = grid.start;
    while sample < end {
        let after = times.partition_point(|&at| ns(at) <= sample);
        let following = times.get(after).copied().or(facts.missing_us);
        // a sample time before the first frame picks none
        if let Some(&shown) = after.checked_sub(1).and_then(|at| times.get(at)) {
            if picked.len() >= most {
                next = u128::try_from(sample).ok().map(Duration::from_nanos_u128);
                break;
            }
            if let Some(missing) = facts.missing_us.filter(|&missing| ns(missing) <= sample) {
                cut_us = Some(missing);
                break;
            }
            picked.push(shown);
        }
        let Some(following) = following else { break };
        sample = grid.from(ns(following).max(grid.start));
    }
    let frames = picked.first().zip(picked.last()).map(|(&first, &last)| {
        let in_range = times.iter().rev().copied().find(|&at| ns(at) < end);
        let last = match in_range {
            Some(at) if tracks && next.is_none() => at.max(last),
            _ => last,
        };
        // the decoder is fed up to the last packet, in the order of the file, of a frame it shows
        let feed_until_us = facts.frames.iter().rev().copied().find(|&at| at <= last);
        ClipFrames {
            first_us: first,
            last_us: last,
            feed_until_us: feed_until_us.unwrap_or(last),
            picked: picked.clone(),
        }
    });
    Picked {
        frames,
        next,
        cut_us,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: usize = usize::MAX;

    fn wire(ms: u64) -> Option<prost_types::Duration> {
        prost_types::Duration::try_from(Duration::from_millis(ms)).ok()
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

    /// Frames that do not last equally long, in the order of a file with B frames, up to 2 s.
    fn clip() -> ClipFacts {
        ClipFacts {
            orientation: None,
            frames: [0, 200, 100, 600, 1100, 1000, 1200, 1600]
                .map(|ms| ms * 1000)
                .to_vec(),
            end_us: 2_000_000,
            missing_us: None,
        }
    }

    /// The clip whose frames from `ms` on are not in the file.
    fn cut_at(ms: i64) -> ClipFacts {
        let whole = clip();
        ClipFacts {
            frames: whole
                .frames
                .into_iter()
                .filter(|&at| at < ms * 1000)
                .collect(),
            missing_us: Some(ms * 1000),
            ..whole
        }
    }

    fn times(picked: &Picked) -> Vec<i64> {
        let frames = picked.frames.iter().flat_map(|frames| &frames.picked);
        frames.map(|us| us / 1000).collect()
    }

    fn whole(asked: [Option<u64>; 3]) -> Vec<i64> {
        let picked = pick(&clip(), &sampling(asked), ALL, false);
        assert_eq!((picked.next, picked.cut_us), (None, None));
        times(&picked)
    }

    #[test]
    fn the_grid_starts_at_the_start_and_picks_the_frame_shown_then() {
        assert_eq!(whole([None, None, None]), [0, 1000]);
        assert_eq!(whole([None, Some(700), None]), [600, 1600]);
        assert_eq!(
            whole([Some(300), Some(150), None]),
            [100, 200, 600, 1000, 1200, 1600]
        );
    }

    #[test]
    fn a_frame_that_covers_many_sample_times_is_answered_once() {
        let every_frame = [0, 100, 200, 600, 1000, 1100, 1200, 1600];
        assert_eq!(whole([Some(1), None, None]), every_frame);
        assert_eq!(whole([Some(0), None, None]), every_frame);
    }

    #[test]
    fn the_end_is_not_part_of_the_range() {
        assert_eq!(whole([Some(0), Some(200), Some(1000)]), [200, 600]);
        assert_eq!(whole([Some(0), Some(200), Some(1001)]), [200, 600, 1000]);
        assert_eq!(whole([Some(0), Some(300), Some(301)]), [200]);
        assert_eq!(whole([Some(1000), Some(0), Some(1000)]), [0]);
        assert_eq!(whole([Some(0), Some(2000), None]), [] as [i64; 0]);
    }

    #[test]
    fn a_sample_time_before_the_first_frame_picks_none() {
        let late = ClipFacts {
            frames: vec![500_000, 900_000],
            end_us: 1_300_000,
            ..clip()
        };
        let picked = |asked| times(&pick(&late, &sampling(asked), ALL, false));
        assert_eq!(picked([Some(300), None, None]), [500, 900]);
        assert_eq!(picked([Some(0), None, None]), [500, 900]);
        assert_eq!(picked([Some(0), None, Some(500)]), [] as [i64; 0]);
        // from 100 on every 300: 100 and 400 pick none, 700 and 1000 pick the two
        assert_eq!(picked([Some(300), Some(100), None]), [500, 900]);
    }

    #[test]
    fn a_time_beyond_every_clock_is_no_overflow() {
        let far = Some(prost_types::Duration {
            seconds: i64::MAX,
            nanos: 999_999_999,
        });
        let every = Sampling {
            every: far,
            ..Sampling::default()
        };
        assert_eq!(times(&pick(&clip(), &every, ALL, false)), [0]);
        let start = Sampling {
            start_offset: far,
            ..Sampling::default()
        };
        assert_eq!(pick(&clip(), &start, ALL, false).frames, None);
    }

    #[test]
    fn a_call_that_goes_on_loses_and_repeats_no_frame() {
        for every in [0, 1, 70, 300, 1000] {
            let all = whole([Some(every), Some(150), Some(1950)]);
            let mut joined = Vec::new();
            let mut start = Some(Duration::from_millis(150));
            while let Some(at) = start {
                let from = Sampling {
                    start_offset: prost_types::Duration::try_from(at).ok(),
                    ..sampling([Some(every), None, Some(1950)])
                };
                let part = pick(&clip(), &from, 2, false);
                joined.extend(times(&part));
                start = part.next;
            }
            assert_eq!(joined, all, "every {every} ms");
        }
    }

    #[test]
    fn exactly_as_many_frames_as_allowed_is_not_truncated() {
        let every = sampling([Some(0), None, None]);
        assert_eq!(pick(&clip(), &every, 8, false).next, None);
        let short = pick(&clip(), &every, 7, false);
        assert_eq!(short.next, Some(Duration::from_millis(1600)));
        assert_eq!(times(&short).len(), 7);
    }

    #[test]
    fn a_file_that_breaks_off_names_the_first_frame_it_lacks() {
        let cut = pick(&cut_at(200), &sampling([Some(0), None, None]), ALL, false);
        assert_eq!(times(&cut), [0, 100]);
        assert_eq!((cut.cut_us, cut.next), (Some(200_000), None));
        // the next sample time passes over the first missing frame: the time is still its own
        let sparse = pick(&cut_at(200), &sampling([None, None, None]), ALL, false);
        assert_eq!((times(&sparse), sparse.cut_us), (vec![0], Some(200_000)));
        // nothing past the cut was asked for
        let before = sampling([Some(0), None, Some(200)]);
        assert_eq!(pick(&cut_at(200), &before, ALL, false).cut_us, None);
        let after = sampling([Some(0), Some(700), None]);
        let after = pick(&cut_at(200), &after, ALL, false);
        assert_eq!((after.frames, after.cut_us), (None, Some(200_000)));
    }

    #[test]
    fn the_decoder_is_fed_no_further_than_the_frames_it_shows() {
        let frames = |asked, tracks| {
            let picked = pick(&clip(), &sampling(asked), ALL, tracks);
            let frames = picked.frames.expect("frames");
            (frames.first_us, frames.last_us, frames.feed_until_us)
        };
        // 200 comes before 100 in the file: both are fed for the frame at 200
        let asked = [Some(100), Some(100), Some(300)];
        assert_eq!(frames(asked, false), (100_000, 200_000, 100_000));
        // objects are followed to the end of the range, past the last frame answered
        let asked = [Some(5000), None, Some(1100)];
        assert_eq!(frames(asked, false), (0, 0, 0));
        assert_eq!(frames(asked, true), (0, 1_000_000, 1_000_000));
    }

    #[test]
    fn a_call_that_stops_at_its_most_frames_follows_objects_no_further() {
        let every = sampling([Some(0), None, None]);
        let frames = pick(&clip(), &every, 2, true).frames.expect("frames");
        assert_eq!(frames.last_us, 100_000);
    }
}
