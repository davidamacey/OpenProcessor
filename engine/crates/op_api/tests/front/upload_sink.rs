//! The sink's own rules, called directly: a photo's admission permit is held until `finish` has
//! run, and a photo that arrives after its request was aborted is dropped, not held.

use std::sync::Arc;
use std::time::Duration;

use op_api::metrics::Metrics;
use op_api::upload::PyCall;
use op_api::upload::sink::UploadSink;
use op_ingest::admission::Admission;
use op_ingest::upload::{FileChoice, PartSink, ReceivedPart, UploadEnd, UploadGrant};
use op_storage::keys::{ContentHash, ProjectId, StorageKey};
use op_storage::landing::{LandedPhoto, Landing};
use uuid::Uuid;

use crate::fake_python::{self, Mode};
use crate::support::{bounded, permit, settings};

struct Rig {
    sink: Arc<UploadSink>,
    admission: Admission,
    landing: Landing,
    control: Arc<fake_python::Control>,
    project: ProjectId,
}

async fn rig(project: i64) -> Rig {
    let (python, control) = fake_python::start(Mode::Ok).await;
    let settings = settings(python, &[]);
    let landing = Landing::new(&settings.roots);
    let sink = Arc::new(UploadSink::new(
        landing.clone(),
        PyCall::new(&settings.py_call).unwrap(),
        Arc::new(Metrics::new()),
    ));
    Rig {
        sink,
        admission: Admission::new(4, 1 << 20, Duration::from_secs(5)),
        landing,
        control,
        project: ProjectId(project),
    }
}

impl Rig {
    async fn part(&self, upload_id: Uuid, index: usize) -> ReceivedPart {
        let sha = ContentHash([index as u8 + 1; 32]);
        let key = StorageKey::landing(self.project, &sha, upload_id, index as u32);
        let dir = self.landing.root().join(self.project.to_string());
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{sha}.{upload_id}.{index}"));
        std::fs::write(&path, b"photo bytes").unwrap();
        ReceivedPart {
            upload_id,
            project: self.project,
            index,
            identifier: format!("{index}.jpg"),
            extension: ".jpg".to_owned(),
            filename: None,
            photo: LandedPhoto {
                project: self.project,
                key,
                path,
                size: 11,
                sha256: sha,
            },
            permit: self.admission.admit_photo().await.unwrap(),
        }
    }

    fn end(&self, upload_id: Uuid) -> UploadEnd {
        UploadEnd {
            upload_id,
            project: self.project,
            source: "upload".to_owned(),
            run_id: None,
            stages: None,
            stages_by_file: std::collections::BTreeMap::new(),
            options: None,
            grant: UploadGrant::default(),
        }
    }
}

#[tokio::test]
async fn the_permit_is_released_after_finish_and_not_before() {
    bounded("the_permit_is_released_after_finish", async {
        let rig = rig(201).await;
        rig.control.gate.forget_permits(1 << 20);
        let id = Uuid::new_v4();
        let part = rig.part(id, 0).await;
        let path = part.photo.path.clone();
        assert_eq!(rig.admission.available().photos, 3);
        rig.sink.accept(part).await.unwrap();
        assert_eq!(rig.admission.available().photos, 3, "held after accept");
        let finishing = tokio::spawn({
            let (sink, end) = (Arc::clone(&rig.sink), rig.end(id));
            async move { sink.finish(end).await }
        });
        permit(&rig.control.arrived, "the `uploaded` call").await;
        assert_eq!(
            rig.admission.available().photos,
            3,
            "held while Python works"
        );
        assert!(path.exists(), "the file stays until Python is done");
        rig.control.gate.add_permits(1);
        let batch = finishing.await.unwrap().unwrap();
        assert_eq!(batch.results.len(), 1);
        assert_eq!(rig.admission.available().photos, 4, "released after finish");
        assert!(!path.exists(), "the landing file is removed after finish");
    })
    .await;
}

#[tokio::test]
async fn a_photo_that_arrives_after_its_request_was_aborted_is_dropped_with_its_permit() {
    bounded(
        "a_photo_that_arrives_after_its_request_was_aborted",
        async {
            let rig = rig(202).await;
            let id = Uuid::new_v4();
            let part = rig.part(id, 0).await;
            let path = part.photo.path.clone();
            rig.sink.abort(id).await;
            rig.sink.accept(part).await.unwrap();
            assert_eq!(rig.admission.available().photos, 4);
            assert!(!path.exists());
            assert!(
                rig.sink.finish(rig.end(id)).await.is_err(),
                "nothing is held for it"
            );
            assert!(rig.control.uploaded.lock().unwrap().is_empty());
        },
    )
    .await;
}

#[tokio::test]
async fn an_abort_drops_the_held_photos_and_their_permits() {
    bounded("an_abort_drops_the_held_photos", async {
        let rig = rig(203).await;
        let id = Uuid::new_v4();
        let (first, second) = (rig.part(id, 0).await, rig.part(id, 1).await);
        let paths = [first.photo.path.clone(), second.photo.path.clone()];
        rig.sink.accept(first).await.unwrap();
        rig.sink.accept(second).await.unwrap();
        assert_eq!(rig.admission.available().photos, 2);
        rig.sink.abort(id).await;
        assert_eq!(rig.admission.available().photos, 4);
        assert!(paths.iter().all(|p| !p.exists()));
    })
    .await;
}

#[tokio::test]
async fn each_files_stages_and_video_choice_reach_python_on_its_own_photo() {
    bounded("each_files_choice_reaches_python", async {
        let rig = rig(202).await;
        let id = Uuid::new_v4();
        for index in 0..3 {
            rig.sink.accept(rig.part(id, index).await).await.unwrap();
        }
        let mut end = rig.end(id);
        end.stages_by_file = std::collections::BTreeMap::from([
            (
                0,
                FileChoice {
                    stages: Some(serde_json::json!({"ocr": false})),
                    video: None,
                },
            ),
            (
                2,
                FileChoice {
                    stages: None,
                    video: Some(serde_json::json!({"preset": "full"})),
                },
            ),
        ]);
        rig.sink.finish(end).await.unwrap();
        let sent = rig.control.uploaded.lock().unwrap()[0].clone();
        let photos = sent["photos"].as_array().unwrap();
        assert_eq!(photos[0]["stages"], serde_json::json!({"ocr": false}));
        assert!(photos[0].get("video").is_none());
        assert!(photos[1].get("stages").is_none() && photos[1].get("video").is_none());
        assert_eq!(photos[2]["video"], serde_json::json!({"preset": "full"}));
        assert!(photos[2].get("stages").is_none());
    })
    .await;
}
