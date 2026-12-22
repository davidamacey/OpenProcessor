//! The stub transport: every route the app calls answers with the example of its model in the
//! generated contract, so a screen and a test run without a server.
//!
//! The examples are read from `contracts/` by `build.rs` (never copied here). Where an answer
//! must follow the request (a check or verify answers each `ref` sent) the example supplies the
//! state. A scenario picks what the server does: [`Scenario::Full`] serves the examples,
//! [`Scenario::Empty`] a library with nothing in it, [`Scenario::Refusing`] a refusal with its
//! served sentence and [`Scenario::Offline`] a server that cannot be reached; the four states of a
//! screen (full, empty, failed, offline) are reachable with them.

use std::collections::VecDeque;

use serde_json::{Value, json};

use crate::client::{ByteStream, Request, Response, Route, TransportError};
use crate::wire::{BackupCheckRequest, SyncStreamRequest, VerifyRequest};
use crate::wire_covers::PhoneCoverRequest;
use crate::wire_detail::TrashRequest;
use crate::wire_shared::{KIND_SHARED_ALBUM, KIND_SHARED_ALBUM_MEMBER};

const EXAMPLES: &str = include_str!(concat!(env!("OUT_DIR"), "/stub_examples.json"));

/// A 1x1 PNG, the stub's picture for every thumbnail and preview.
const PICTURE: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4,
    0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xf0,
    0x1f, 0x00, 0x05, 0x00, 0x01, 0xff, 0x89, 0x99, 0x3d, 0x1d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
    0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

/// What the stubbed server does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scenario {
    /// A library with photos, an album and a member: the contract's examples.
    Full,
    /// A library with nothing in it: the feed completes at once.
    Empty,
    /// Every call is refused with the served sentence of `photo_withheld`.
    Refusing,
    /// Every call fails to connect.
    Offline,
}

/// The stub.
#[derive(Debug)]
pub struct StubTransport {
    scenario: Scenario,
    examples: Value,
}

impl StubTransport {
    /// A stub in `scenario`.
    ///
    /// # Panics
    ///
    /// Never: the examples file is made and checked by `build.rs`.
    #[must_use]
    pub fn new(scenario: Scenario) -> Self {
        let examples = serde_json::from_str(EXAMPLES).expect("build.rs wrote JSON");
        Self { scenario, examples }
    }

    /// The scenario.
    #[must_use]
    pub fn scenario(&self) -> Scenario {
        self.scenario
    }

    fn example(&self, name: &str) -> Value {
        self.examples[name].clone()
    }

    fn json(status: u16, body: &Value) -> Response {
        Response {
            status,
            body: body.to_string().into_bytes(),
            retry_after: None,
        }
    }

    fn refusal(&self) -> Response {
        let config = self.example("PhoneConfig");
        let message = config["refusals"]["photo_withheld"]
            .as_str()
            .unwrap_or_default();
        Self::json(
            410,
            &json!({"detail": {"error": "photo_withheld", "message": message}}),
        )
    }

    /// The sign-in status. Neither `AuthStatus` (chapter 13's) nor `ProjectSummary` has an example
    /// in this line's contract, so these two answers are written here from the fields the app
    /// reads; the full scenario offers two methods (one not offered, with its served reason) and the
    /// empty one is a server whose owner has not been set up.
    fn auth_status(&self) -> Value {
        if self.scenario == Scenario::Empty {
            return json!({
                "setup_required": true,
                "setup_message": "This server has no owner yet. Run the setup command on the server.",
                "methods": [],
            });
        }
        json!({
            "setup_required": false,
            "setup_message": null,
            "methods": [
                {"method": "password", "label": "Email and password", "offered": true, "reason": null},
                {"method": "passkey", "label": "Passkey", "offered": false,
                 "reason": "Passkeys need the server's address set over HTTPS."},
            ],
        })
    }

    /// The project list: a library to back up into, and the two kinds the app must not offer (a
    /// labelling workspace and a library the person may only read).
    fn projects(&self) -> Value {
        let project = |slug: &str, name: &str, kind: &str, writable: bool| {
            json!({
                "slug": slug, "display_name": name, "kind": kind, "writable": writable,
                "selectable": true, "status": "active",
            })
        };
        let projects = if self.scenario == Scenario::Empty {
            Vec::new()
        } else {
            vec![
                project("family-photos", "Family photos", "library", true),
                project("street-signs", "Street signs", "workspace", true),
                project("shared-trips", "Shared trips", "library", false),
            ]
        };
        json!({"projects": projects, "next_cursor": null})
    }

    /// The memories that want a draft: the example's page, and none in the empty library.
    fn title_requests(&self) -> Value {
        if self.scenario == Scenario::Empty {
            return json!({"items": [], "next_cursor": null});
        }
        self.example("TitleRequests")
    }

    /// The kinds a stream request asks for, in the order asked.
    fn asked_kinds(request: &Request<'_>) -> Vec<String> {
        request
            .body
            .as_deref()
            .and_then(|body| serde_json::from_slice::<SyncStreamRequest>(body).ok())
            .map_or_else(Vec::new, |asked| asked.kinds)
    }

    /// The last line of a stream: the example's horizon with one checkpoint per kind asked for, in
    /// the order asked, as the server writes it (the example names the kinds of the day it was made).
    fn complete_line(&self, request: &Request<'_>) -> Value {
        let mut line = self.example("CompleteLine");
        let asked = Self::asked_kinds(request);
        let horizon = line["data"]["horizon"].as_str().unwrap_or("0").to_owned();
        if !asked.is_empty() {
            let acks: Vec<String> = asked
                .iter()
                .map(|kind| format!("{kind}:{horizon}:0:0"))
                .collect();
            line["ack"] = json!(acks[0]);
            line["data"]["acks"] = json!(acks);
        }
        line
    }

    /// Answer a buffered call.
    ///
    /// # Errors
    ///
    /// [`TransportError`] in the offline scenario.
    pub fn send(&self, request: &Request<'_>) -> Result<Response, TransportError> {
        match self.scenario {
            Scenario::Offline => return Err(TransportError("the stub server is offline".into())),
            Scenario::Refusing => return Ok(self.refusal()),
            Scenario::Full | Scenario::Empty => {}
        }
        let body = request.body.as_deref().unwrap_or_default();
        let no_content = Response {
            status: 204,
            body: Vec::new(),
            retry_after: None,
        };
        Ok(match request.route {
            Route::SyncAck | Route::SyncReset | Route::EndOwnKey => no_content,
            Route::Config => Self::json(200, &self.example("PhoneConfig")),
            Route::PutDevice | Route::ForgetDevice { .. } => {
                Self::json(200, &self.example("PhoneDevice"))
            }
            Route::ImportBatch => Self::json(200, &self.example("ImportBatchResult")),
            Route::BackupCheck => {
                let asked: BackupCheckRequest = parse(body)?;
                let state = self.example("CheckResult")["state"].clone();
                let items: Vec<Value> = asked
                    .items
                    .iter()
                    .map(|item| json!({"ref": item.item_ref, "state": state}))
                    .collect();
                Self::json(200, &json!({"items": items}))
            }
            Route::BackupVerify => {
                let asked: VerifyRequest = parse(body)?;
                let result = self.example("VerifyOutcome")["result"].clone();
                let items: Vec<Value> = asked
                    .items
                    .iter()
                    .map(|item| json!({"ref": item.item_ref, "result": result}))
                    .collect();
                Self::json(200, &json!({"items": items}))
            }
            Route::PhotoDetail(image_id) => {
                let mut detail = self.example("PhotoDetail");
                detail["image_id"] = json!(image_id);
                Self::json(200, &detail)
            }
            Route::Annotate => Self::json(200, &self.example("LibraryOpResponse")),
            Route::Trash | Route::Restore => {
                let asked: TrashRequest = parse(body)?;
                let count = asked.selection.image_ids.as_ref().map_or(0, Vec::len);
                let field = if request.route == Route::Trash {
                    "trashed"
                } else {
                    "restored"
                };
                let mut answer = self.example("LibraryOpResponse");
                answer["n_photos"] = json!(count);
                answer["changes"] = json!({ field: count });
                answer["dry_run"] = json!(false);
                Self::json(200, &answer)
            }
            Route::Original(_)
            | Route::Member(..)
            | Route::Thumbnail(_)
            | Route::Preview(_)
            | Route::SharedThumbnail(..)
            | Route::SharedPreview(..) => Response {
                status: 200,
                body: PICTURE.to_vec(),
                retry_after: None,
            },
            // Not in the contract's examples (chapter 13 owns `ApiKeyCreated`): the stub's own key.
            Route::DeviceToken | Route::PairingToken => {
                Self::json(200, &json!({"secret": "op_stub_0000_stub"}))
            }
            Route::PairingPreview => Self::json(200, &self.example("DevicePairingPreview")),
            Route::PairingClaim => Response {
                status: 204,
                body: Vec::new(),
                retry_after: None,
            },
            Route::SyncStream => Self::json(200, &json!({})),
            Route::AuthStatus => Self::json(200, &self.auth_status()),
            Route::ListProjects(_) => Self::json(200, &self.projects()),
            Route::Hints => Self::json(200, &self.example("HintBatchAnswer")),
            Route::PhotoCovers => {
                let asked: PhoneCoverRequest = parse(body)?;
                let items: Vec<Value> = asked
                    .image_ids
                    .iter()
                    .map(|id| json!({"image_id": id, "redact": [], "redact_pending": false}))
                    .collect();
                Self::json(200, &json!({"items": items}))
            }
            Route::TitleRequests { .. } => Self::json(200, &self.title_requests()),
            Route::TitleDrafts => Self::json(200, &self.example("TitleDraftAnswer")),
        })
    }

    /// Open the feed.
    ///
    /// # Errors
    ///
    /// [`TransportError`] in the offline scenario.
    pub fn open(
        &self,
        request: &Request<'_>,
    ) -> Result<(u16, Option<u64>, ByteStream), TransportError> {
        let response = match self.scenario {
            Scenario::Offline => return Err(TransportError("the stub server is offline".into())),
            Scenario::Refusing => self.refusal(),
            Scenario::Full | Scenario::Empty
                if matches!(request.route, Route::Original(_) | Route::Member(..)) =>
            {
                return Ok((
                    200,
                    None,
                    ByteStream::Stub(VecDeque::from([PICTURE.to_vec()])),
                ));
            }
            Scenario::Full | Scenario::Empty => {
                let mut lines: Vec<Value> = Vec::new();
                if self.scenario == Scenario::Full {
                    let asked = Self::asked_kinds(request);
                    for (name, kind) in [
                        ("PhotoV2Line", None),
                        ("AlbumLine", None),
                        ("AlbumMemberLine", None),
                        ("SharedAlbumSetLine", Some(KIND_SHARED_ALBUM)),
                        ("SharedAlbumLine", Some(KIND_SHARED_ALBUM)),
                        ("SharedAlbumMemberLine", Some(KIND_SHARED_ALBUM_MEMBER)),
                    ] {
                        if kind.is_none_or(|kind| asked.iter().any(|a| a == kind)) {
                            lines.push(self.example(name));
                        }
                    }
                }
                lines.push(self.complete_line(request));
                let chunks: VecDeque<Vec<u8>> = lines
                    .iter()
                    .map(|line| format!("{line}\n").into_bytes())
                    .collect();
                return Ok((200, None, ByteStream::Stub(chunks)));
            }
        };
        Ok((
            response.status,
            None,
            ByteStream::Stub(VecDeque::from([response.body])),
        ))
    }
}

fn parse<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, TransportError> {
    serde_json::from_slice(body)
        .map_err(|e| TransportError(format!("the stub got a bad body: {e}")))
}
