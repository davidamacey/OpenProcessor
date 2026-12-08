//! The feed's lines as the server writes them (`INTERFACE.md` section 5), read into `SyncLine`.

use op_phone_core::wire::{BackupCheckAnswer, HdrKind, Media, SyncLine, SyncStreamRequest};

const PHOTO: &str = r#"{"type": "photo.v2", "data": {"image_id": "a1", "aspect": 1.5, "thumbhash": null, "taken_local": "2019-06-14T18:22:05", "taken_utc": null, "favourite": false, "in_timeline": true, "media": "live", "duration_s": null, "stack_id": null, "stack_pick": null, "badges": ["location"], "alt": "Photo", "updated": "2026-12-01T10:00:00Z", "hdr_kind": "gain_map"}, "ack": "photo.v2:7330213:1882:0"}"#;

fn parse(line: &str) -> Result<SyncLine, serde_json::Error> {
    serde_json::from_str(line)
}

#[test]
fn every_line_type_of_the_feed_reads() {
    let lines = [
        PHOTO,
        r#"{"type": "photo.delete.v2", "data": {"image_id": "a1"}, "ack": "photo.v2:7330215:1901:0"}"#,
        r#"{"type": "album.v1", "data": {"album_id": "b1", "name": "Trip", "cover_image_id": null, "count": 3, "sort": "manual", "updated": "u"}, "ack": "album.v1:1:2:0"}"#,
        r#"{"type": "album.delete.v1", "data": {"album_id": "b1"}, "ack": "album.v1:2:2:0"}"#,
        r#"{"type": "album_member.v1", "data": {"album_id": "b1", "image_id": "a1", "position": 3.0}, "ack": "album_member.v1:3:1:1"}"#,
        r#"{"type": "album_member.delete.v1", "data": {"album_id": "b1", "image_id": "a1"}, "ack": "album_member.v1:4:1:1"}"#,
        r#"{"type": "shared_album.v1", "data": {"share_id": "s1", "album_id": "b1", "name": "Trip", "cover_image_id": null, "count": 3, "sort": "position", "shared_by": null, "details": "strip", "allow_download": false, "updated": "u"}, "ack": "shared_album.v1:5:2:0"}"#,
        r#"{"type": "shared_album.delete.v1", "data": {"share_id": "s1", "album_id": "b1"}, "ack": "shared_album.v1:6:2:0"}"#,
        r#"{"type": "shared_album_member.v1", "data": {"share_id": "s1", "album_id": "b1", "image_id": "a1", "position": 1.0, "aspect": 1.0, "thumbhash": null, "taken_local": null, "taken_utc": null, "place": null, "file_name": null, "alt": "Photo"}, "ack": "shared_album_member.v1:7:2:1"}"#,
        r#"{"type": "shared_album_member.delete.v1", "data": {"share_id": "s1", "album_id": "b1", "image_id": "a1"}, "ack": "shared_album_member.v1:8:2:1"}"#,
        r#"{"type": "shared_album.set.v1", "data": {"share_ids": ["s1"]}}"#,
        r#"{"type": "sync.reset.v1", "data": {"reason": "requested"}}"#,
        r#"{"type": "sync.complete.v1", "data": {"horizon": "7330300", "acks": ["photo.v2:7330300:0:0", "album.v1:7330300:0:0"]}, "ack": "photo.v2:7330300:0:0"}"#,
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
            assert_eq!(data.hdr_kind, Some(HdrKind::GainMap));
            assert_eq!(ack, "photo.v2:7330213:1882:0");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_hdr_words_read_and_a_row_not_yet_read_is_null() {
    for (word, kind) in [
        ("none", HdrKind::Sdr),
        ("gain_map", HdrKind::GainMap),
        ("pq", HdrKind::Pq),
        ("hlg", HdrKind::Hlg),
    ] {
        let line = PHOTO.replace(
            r#""hdr_kind": "gain_map""#,
            &format!(r#""hdr_kind": "{word}""#),
        );
        match parse(&line).unwrap() {
            SyncLine::Photo { data, .. } => {
                assert_eq!(data.hdr_kind, Some(kind));
                assert_eq!(kind.as_str(), word);
            }
            other => panic!("{other:?}"),
        }
    }
    let unread = PHOTO.replace(r#""hdr_kind": "gain_map""#, r#""hdr_kind": null"#);
    match parse(&unread).unwrap() {
        SyncLine::Photo { data, .. } => assert_eq!(data.hdr_kind, None),
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_v1_photo_lines_are_no_longer_read() {
    let v1 = PHOTO.replace("photo.v2", "photo.v1");
    assert!(parse(&v1).is_err());
    let gone =
        r#"{"type": "photo.delete.v1", "data": {"image_id": "a1"}, "ack": "photo.v1:1:1:0"}"#;
    assert!(parse(gone).is_err());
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

#[test]
fn the_front_hand_off_reads_the_examples_of_the_server_models() {
    use op_phone_core::wire::{AdoptAnswer, AdoptRequest};
    // The examples of `AdoptRequest` and `AdoptAnswer` in src/schemas/curation/phone.py.
    let request = r#"{"project_key": 7, "path": "/data/store/phone-uploads/12-0f3a9c1e", "expect_sha256": "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"}"#;
    assert_eq!(
        serde_json::from_str::<AdoptRequest>(request)
            .unwrap()
            .project_key,
        7
    );
    let answer = r#"{"landing_key": "landing/7/0f3a9c1e5b7d.jpg", "sha256": "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9", "imohash": "1c0f5a7b9d2e4f6a8b0c1d3e5f7a9b2c", "size": 3481920}"#;
    assert_eq!(
        serde_json::from_str::<AdoptAnswer>(answer).unwrap().size,
        3_481_920
    );
    assert!(serde_json::from_str::<AdoptAnswer>(&answer.replace("size", "bytes")).is_err());
}
