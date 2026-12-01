//! The feed's lines as the server writes them (`INTERFACE.md` section 5), read into `SyncLine`.

use op_phone_core::wire::{BackupCheckAnswer, Media, SyncLine, SyncStreamRequest};

const PHOTO: &str = r#"{"type": "photo.v1", "data": {"image_id": "a1", "aspect": 1.5, "thumbhash": null, "taken_local": "2019-06-14T18:22:05", "taken_utc": null, "favourite": false, "in_timeline": true, "media": "live", "duration_s": null, "stack_id": null, "stack_pick": null, "badges": ["location"], "alt": "Photo", "updated": "2026-12-01T10:00:00Z"}, "ack": "photo.v1:7330213:1882:0"}"#;

fn parse(line: &str) -> Result<SyncLine, serde_json::Error> {
    serde_json::from_str(line)
}

#[test]
fn every_line_type_of_the_feed_reads() {
    let lines = [
        PHOTO,
        r#"{"type": "photo.delete.v1", "data": {"image_id": "a1"}, "ack": "photo.v1:7330215:1901:0"}"#,
        r#"{"type": "album.v1", "data": {"album_id": "b1", "name": "Trip", "cover_image_id": null, "count": 3, "sort": "manual", "updated": "u"}, "ack": "album.v1:1:2:0"}"#,
        r#"{"type": "album.delete.v1", "data": {"album_id": "b1"}, "ack": "album.v1:2:2:0"}"#,
        r#"{"type": "album_member.v1", "data": {"album_id": "b1", "image_id": "a1", "position": 3.0}, "ack": "album_member.v1:3:1:1"}"#,
        r#"{"type": "album_member.delete.v1", "data": {"album_id": "b1", "image_id": "a1"}, "ack": "album_member.v1:4:1:1"}"#,
        r#"{"type": "sync.reset.v1", "data": {}}"#,
        r#"{"type": "sync.complete.v1", "data": {"horizon": "7330300"}, "ack": "photo.v1:7330300:0:0", "acks": ["photo.v1:7330300:0:0", "album.v1:7330300:0:0"]}"#,
    ];
    for line in lines {
        let parsed = parse(line).unwrap_or_else(|e| panic!("{line}: {e}"));
        let again = serde_json::to_string(&parsed).unwrap();
        assert_eq!(parse(&again).unwrap(), parsed, "{line}");
    }
}

#[test]
fn a_photo_line_carries_its_row_and_ack() {
    match parse(PHOTO).unwrap() {
        SyncLine::Photo { data, ack } => {
            assert_eq!(data.media, Media::Live);
            assert_eq!(data.badges, ["location"]);
            assert_eq!(ack, "photo.v1:7330213:1882:0");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_new_field_inside_a_row_is_ignored_but_an_unknown_line_type_is_not() {
    let newer = PHOTO.replace(r#""alt": "Photo""#, r#""alt": "Photo", "future": 1"#);
    assert!(parse(&newer).is_ok());
    assert!(parse(r#"{"type": "photo.v9", "data": {}, "ack": "x"}"#).is_err());
}

#[test]
fn requests_and_answers_refuse_unknown_fields() {
    let request = r#"{"device_id": "d", "kinds": [], "reset": false, "extra": 1}"#;
    assert!(serde_json::from_str::<SyncStreamRequest>(request).is_err());
    let answer = r#"{"items": [], "extra": 1}"#;
    assert!(serde_json::from_str::<BackupCheckAnswer>(answer).is_err());
}
