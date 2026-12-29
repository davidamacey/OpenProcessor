//! What the video service says of objects and tracks, as the contract states it: times as they are in
//! the file, boxes in the picture as it is shown, and of a frame's objects those the call asks for.

use op_vision_proto::limits::MAX_RESULTS_PER_IMAGE;
use op_vision_proto::v1beta1 as pb;

use crate::video::proto;

/// The time of a frame of the video service, in the microseconds the container states it in: the service
/// divides them by a million, which a double holds exactly enough to undo.
pub(super) fn micros(seconds: f64) -> i64 {
    (seconds * 1e6).round() as i64
}

/// A time of the clip on the wire. It is never negative: the frames before zero are not shown.
pub(super) fn wire(at_us: i64) -> prost_types::Duration {
    prost_types::Duration {
        seconds: at_us.div_euclid(1_000_000),
        nanos: i32::try_from(at_us.rem_euclid(1_000_000) * 1000).unwrap_or(0),
    }
}

/// The boxes of a run: left and right swapped where the picture is `mirrored`, which the decoder does
/// not do.
#[derive(Debug, Clone, Copy)]
pub(super) struct Boxes {
    pub(super) mirrored: bool,
}

impl Boxes {
    fn area(self, area: &proto::Box) -> pb::Box {
        let [x1, y1, x2, y2] =
            [area.x1, area.y1, area.x2, area.y2].map(|side| side.clamp(0.0, 1.0));
        let (x1, x2) = if self.mirrored {
            (1.0 - x2, 1.0 - x1)
        } else {
            (x1, x2)
        };
        pb::Box { x1, y1, x2, y2 }
    }

    /// The objects of a frame. A number is given only where objects are followed (`follow`).
    pub(super) fn objects(
        self,
        found: Vec<proto::TrackedBox>,
        follow: bool,
    ) -> Vec<pb::TrackedDetection> {
        let number = |track_no: u32| i32::try_from(track_no).unwrap_or(i32::MAX);
        found
            .into_iter()
            .map(|object| pb::TrackedDetection {
                track_number: if follow { number(object.track_no) } else { 0 },
                detection: Some(pb::Detection {
                    r#box: object.r#box.as_ref().map(|area| self.area(area)),
                    class_name: object.class_name,
                    score: object.score,
                }),
            })
            .collect()
    }

    /// A track that ended; its vector where one was asked for (`vector`).
    pub(super) fn track(self, ended: proto::TrackEnded, vector: bool) -> pb::TrackEnded {
        let at = |seconds: f64| Some(wire(micros(seconds)));
        pb::TrackEnded {
            track_number: i32::try_from(ended.track_no).unwrap_or(i32::MAX),
            class_name: ended.class_name,
            start_offset: at(ended.start_s),
            end_offset: at(ended.end_s),
            best_offset: at(ended.best_t_s),
            best_box: ended.best_box.as_ref().map(|area| self.area(area)),
            score: ended.score,
            frame_count: i32::try_from(ended.n_frames).unwrap_or(i32::MAX),
            appearance: vector.then_some(pb::Vector {
                values: ended.appearance,
            }),
        }
    }
}

/// The objects a call wants of those `found`, best first: the class names were asked of the detector.
pub(super) fn wanted(
    mut found: Vec<pb::TrackedDetection>,
    filter: Option<&pb::BoxFilter>,
) -> Vec<pb::TrackedDetection> {
    let score = |object: &pb::TrackedDetection| object.detection.as_ref().map_or(0.0, |d| d.score);
    if let Some(least) = filter.and_then(|filter| filter.score_min) {
        found.retain(|object| score(object) >= least);
    }
    found.sort_by(|a, b| score(b).total_cmp(&score(a)));
    let most = filter
        .and_then(|filter| filter.max_results)
        .and_then(|most| usize::try_from(most).ok())
        .map_or(MAX_RESULTS_PER_IMAGE, |most| {
            most.min(MAX_RESULTS_PER_IMAGE)
        });
    found.truncate(most);
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(track_no: u32, score: f32) -> proto::TrackedBox {
        proto::TrackedBox {
            track_no,
            class_name: "car".to_owned(),
            r#box: Some(proto::Box {
                x1: 0.1,
                y1: 0.2,
                x2: 0.4,
                y2: 1.2,
            }),
            score,
        }
    }

    #[test]
    fn a_time_comes_back_to_the_microsecond_of_the_file() {
        for us in [0, 1, 33_333, 66_667, 999_999, 3_599_999_999] {
            assert_eq!(micros(us as f64 / 1e6), us);
        }
        assert_eq!(
            wire(1_033_333),
            prost_types::Duration {
                seconds: 1,
                nanos: 33_333_000,
            }
        );
    }

    #[test]
    fn the_boxes_of_a_mirrored_picture_change_sides() {
        let area = |mirrored| {
            let objects = Boxes { mirrored }.objects(vec![seen(3, 0.5)], true);
            let detection = objects[0].detection.clone().expect("an object");
            assert_eq!(objects[0].track_number, 3);
            let b = detection.r#box.expect("a box");
            [b.x1, b.y1, b.x2, b.y2]
        };
        assert_eq!(area(false), [0.1, 0.2, 0.4, 1.0]);
        assert_eq!(area(true), [0.6, 0.2, 0.9, 1.0]);
        let ended = proto::TrackEnded {
            best_box: seen(1, 0.5).r#box,
            ..proto::TrackEnded::default()
        };
        let track = Boxes { mirrored: true }.track(ended, false);
        assert_eq!(track.best_box.map(|b| (b.x1, b.x2)), Some((0.6, 0.9)));
        assert_eq!(track.appearance, None);
    }

    #[test]
    fn no_object_has_a_number_where_none_is_followed() {
        let objects = Boxes { mirrored: false }.objects(vec![seen(3, 0.5)], false);
        assert_eq!(objects[0].track_number, 0);
    }

    #[test]
    fn the_best_objects_over_the_floor_are_answered() {
        let found = || {
            let all = vec![seen(1, 0.3), seen(2, 0.9), seen(3, 0.6)];
            Boxes { mirrored: false }.objects(all, true)
        };
        let numbers = |filter: pb::BoxFilter| -> Vec<i32> {
            let kept = wanted(found(), Some(&filter));
            kept.iter().map(|object| object.track_number).collect()
        };
        assert_eq!(numbers(pb::BoxFilter::default()), [2, 3, 1]);
        let floor = pb::BoxFilter {
            score_min: Some(0.5),
            ..pb::BoxFilter::default()
        };
        assert_eq!(numbers(floor), [2, 3]);
        let one = pb::BoxFilter {
            max_results: Some(1),
            ..pb::BoxFilter::default()
        };
        assert_eq!(numbers(one), [2]);
        assert_eq!(wanted(found(), None).len(), 3);
    }
}
