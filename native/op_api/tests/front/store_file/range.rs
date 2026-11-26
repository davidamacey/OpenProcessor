//! One byte range of a stored file: `206` and `416` by RFC 9110 section 14, `If-Range` by section
//! 13.1.5. The bucket stub counts the bytes it returns, so a test can tell a range that was read
//! from the store from one cut from a whole object.

use std::ops::Range;
use std::sync::atomic::Ordering;

use axum::body::Body;
use http::StatusCode;

use super::{ETAG, EXPORT, Rig, THUMB, VIDEO, bucket_rig, local_rig, original, pattern};
use crate::support::{Answer, bounded, request, send};

const SIZE: usize = 1000;

async fn ranged(rig: &Rig, key: &str, headers: &[(&str, &str)]) -> Answer {
    let mut builder = request(&rig.front, "GET", &format!("/send/{key}"));
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    send(builder.body(Body::empty()).unwrap()).await
}

fn returned(rig: &Rig) -> u64 {
    rig.bucket.probe.returned.load(Ordering::SeqCst)
}

#[tokio::test]
async fn a_range_of_an_original_is_206_with_only_those_bytes_read_from_the_store() {
    bounded("original_ranges", async {
        let rig = bucket_rig(false).await;
        let key = original();
        rig.put(&key, &pattern(SIZE)).await;
        let whole = pattern(SIZE);
        // (Range header, status, Content-Range, the part of the object that is sent)
        // (Range header, status, Content-Range, the part of the object that is sent: empty for 416)
        let cases: [(&str, u16, &str, Range<usize>); 7] = [
            ("bytes=0-99", 206, "bytes 0-99/1000", 0..100),
            ("bytes=100-", 206, "bytes 100-999/1000", 100..1000),
            ("bytes=-50", 206, "bytes 950-999/1000", 950..1000),
            ("bytes=0-99,200-299", 206, "bytes 0-99/1000", 0..100),
            ("bytes=900-5000", 206, "bytes 900-999/1000", 900..1000),
            ("bytes=1000-", 416, "bytes */1000", 0..0),
            ("bytes=-0", 416, "bytes */1000", 0..0),
        ];
        for (header, status, content_range, part) in cases {
            let before = returned(&rig);
            let answer = ranged(&rig, &key, &[("range", header)]).await;
            assert_eq!(answer.status.as_u16(), status, "{header}");
            assert_eq!(answer.headers["content-range"], content_range, "{header}");
            assert_eq!(answer.headers["accept-ranges"], "bytes", "{header}");
            assert!(answer.headers.get("x-op-store-key").is_none());
            let sent = part.len();
            assert_eq!(
                answer.headers["content-length"],
                sent.to_string(),
                "{header}"
            );
            assert!(answer.body[..] == whole[part], "{header}");
            assert_eq!(
                returned(&rig) - before,
                sent as u64,
                "{header}: only the range is read"
            );
            assert_eq!(answer.headers["etag"], ETAG, "{header}");
        }
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_bad_range_value_sends_the_whole_object_200() {
    bounded("bad_range", async {
        let rig = bucket_rig(false).await;
        let key = original();
        rig.put(&key, &pattern(SIZE)).await;
        for header in ["bytes=zzz", "items=0-9", "bytes=9-1", "bytes=", "nonsense"] {
            let answer = ranged(&rig, &key, &[("range", header)]).await;
            assert_eq!(answer.status, StatusCode::OK, "{header}");
            assert!(answer.headers.get("content-range").is_none(), "{header}");
            assert_eq!(answer.headers["accept-ranges"], "bytes");
            assert_eq!(answer.body.len(), SIZE, "{header}");
        }
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn if_range_keeps_the_range_only_for_the_etag_python_sent() {
    bounded("if_range", async {
        let rig = bucket_rig(false).await;
        let key = original();
        rig.put(&key, &pattern(SIZE)).await;
        let equal = ranged(&rig, &key, &[("range", "bytes=0-9"), ("if-range", ETAG)]).await;
        assert_eq!(equal.status, StatusCode::PARTIAL_CONTENT);
        assert_eq!(equal.body.len(), 10);
        for other in ["\"v2\"", "W/\"v1\"", "Wed, 21 Oct 2015 07:28:00 GMT"] {
            let answer = ranged(&rig, &key, &[("range", "bytes=0-9"), ("if-range", other)]).await;
            assert_eq!(answer.status, StatusCode::OK, "{other}");
            assert_eq!(answer.body.len(), SIZE, "{other}");
            assert!(answer.headers.get("content-range").is_none());
        }
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_range_of_a_small_file_is_cut_from_the_cached_bytes() {
    bounded("small_range", async {
        let rig = bucket_rig(true).await;
        rig.put(THUMB, &pattern(200)).await;
        let first = ranged(&rig, THUMB, &[("range", "bytes=2-5")]).await;
        assert_eq!(first.status, StatusCode::PARTIAL_CONTENT);
        assert_eq!(first.headers["content-range"], "bytes 2-5/200");
        assert_eq!(first.headers["content-length"], "4");
        assert_eq!(&first.body[..], &pattern(6)[2..]);
        let second = ranged(&rig, THUMB, &[("range", "bytes=-10")]).await;
        assert_eq!(second.headers["content-range"], "bytes 190-199/200");
        assert_eq!(&second.body[..], &pattern(200)[190..]);
        let past = ranged(&rig, THUMB, &[("range", "bytes=200-")]).await;
        assert_eq!(past.status, StatusCode::RANGE_NOT_SATISFIABLE);
        assert_eq!(past.headers["content-range"], "bytes */200");
        assert_eq!(
            returned(&rig),
            200,
            "the object came from the store once; the rest was cached"
        );
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_range_of_a_large_derived_file_is_read_from_the_store_too() {
    bounded("large_derived_range", async {
        let rig = bucket_rig(true).await;
        rig.put(VIDEO, &pattern(4000)).await;
        rig.put(EXPORT, &pattern(3000)).await;
        let answer = ranged(&rig, VIDEO, &[("range", "bytes=1000-1999")]).await;
        assert_eq!(answer.status, StatusCode::PARTIAL_CONTENT);
        assert_eq!(answer.headers["content-range"], "bytes 1000-1999/4000");
        assert_eq!(&answer.body[..], &pattern(2000)[1000..]);
        assert_eq!(returned(&rig), 1000);
        let past = ranged(&rig, EXPORT, &[("range", "bytes=3000-")]).await;
        assert_eq!(past.status, StatusCode::RANGE_NOT_SATISFIABLE);
        assert_eq!(past.headers["content-range"], "bytes */3000");
        let text = rig.state.metrics.render().unwrap();
        for line in [
            "store_files_sent_total{kind=\"video\",outcome=\"partial\"} 1",
            "store_files_sent_total{kind=\"exports\",outcome=\"range_not_satisfiable\"} 1",
        ] {
            assert!(text.contains(line), "{line}: {text}");
        }
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn the_whole_object_and_head_say_that_ranges_are_accepted() {
    bounded("accept_ranges", async {
        let rig = bucket_rig(false).await;
        rig.put(THUMB, &pattern(50)).await;
        let whole = rig.get(THUMB).await;
        assert_eq!(whole.status, StatusCode::OK);
        assert_eq!(whole.headers["accept-ranges"], "bytes");
        let head = rig.with("HEAD", THUMB, "range", "bytes=0-9").await;
        assert_eq!(head.status, StatusCode::OK);
        assert_eq!(head.headers["accept-ranges"], "bytes");
        assert_eq!(head.headers["content-length"], "50");
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_local_file_store_answers_the_same_ranges() {
    bounded("local_ranges", async {
        let rig = local_rig().await;
        let (thumb, original) = (
            "projects/9102/derived/thumbs/img1/a.jpg".to_owned(),
            format!("projects/9102/originals/ab/{}", super::HASH),
        );
        rig.put_local(&thumb, &pattern(200)).await;
        rig.put_local(&original, &pattern(SIZE)).await;
        let tail = ranged(&rig, &original, &[("range", "bytes=-10")]).await;
        assert_eq!(tail.status, StatusCode::PARTIAL_CONTENT);
        assert_eq!(tail.headers["content-range"], "bytes 990-999/1000");
        assert_eq!(&tail.body[..], &pattern(SIZE)[990..]);
        let small = ranged(&rig, &thumb, &[("range", "bytes=0-3")]).await;
        assert_eq!(small.headers["content-range"], "bytes 0-3/200");
        let past = ranged(&rig, &original, &[("range", "bytes=5000-")]).await;
        assert_eq!(past.status, StatusCode::RANGE_NOT_SATISFIABLE);
        assert_eq!(past.headers["content-range"], "bytes */1000");
        rig.front.stop().await;
    })
    .await;
}
