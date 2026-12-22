//! The calls made before a library is chosen or after a device is forgotten: the sign-in methods
//! the server offers, the libraries the credential may open, and forgetting a device
//! (`INTERFACE.md` sections 9 and 9a).
//!
//! The first two answers belong to routes of other chapters (`ProjectsResponse` is chapter 6's,
//! `AuthStatus` chapter 13's), so these are readers of the fields the app shows, not mirrors of
//! the models: a field a newer server adds is ignored, a field this reader needs and the server
//! omits is a [`ClientError::Protocol`].

use serde::Deserialize;

use super::{ApiClient, CancelToken, ClientError, Route};
use crate::wire::PhoneDevice;

/// Pages read before a server that keeps naming a next page is given up on (200 libraries each).
const MAX_PAGES: usize = 20;

/// One way to sign in and whether this server offers it now.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct AuthMethod {
    /// The served name (`Passkey`).
    pub label: String,
    /// The method's word (`password`, `passkey`, `oidc`); shown, never branched on.
    #[serde(default)]
    pub method: String,
    /// Whether the server offers it now.
    pub offered: bool,
    /// The served words for a method that is not offered.
    #[serde(default)]
    pub reason: Option<String>,
}

/// What `GET /curation/auth/status` says before anyone is known.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct AuthStatus {
    /// The install owner has not been set up yet.
    pub setup_required: bool,
    /// When `setup_required`: the served sentence naming what to run on the server.
    #[serde(default)]
    pub setup_message: Option<String>,
    /// The ways to sign in.
    pub methods: Vec<AuthMethod>,
}

/// A library the person may back up into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Library {
    /// The project's slug.
    pub slug: String,
    /// The project's display name.
    pub display_name: String,
}

#[derive(Deserialize)]
struct Project {
    slug: String,
    display_name: String,
    kind: String,
    writable: bool,
    selectable: bool,
}

#[derive(Deserialize)]
struct ProjectsPage {
    projects: Vec<Project>,
    #[serde(default)]
    next_cursor: Option<String>,
}

/// A slug or id that can sit in a path segment without changing the route.
fn safe_segment(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value != ".."
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

impl ApiClient {
    /// `GET /curation/auth/status`: whether the server is set up and which sign-in methods it
    /// offers.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn auth_status(&self, cancel: &CancelToken) -> Result<AuthStatus, ClientError> {
        let none: Option<&()> = None;
        self.call(Route::AuthStatus, none, cancel).await
    }

    /// `GET /curation/projects?selectable=true&limit=200`, every page: the libraries a phone can
    /// back up into are the projects of kind `library` the person may write and open.
    ///
    /// # Errors
    ///
    /// [`ClientError`]; a cursor that repeats or more than 20 pages is a
    /// [`ClientError::Protocol`].
    pub async fn list_libraries(&self, cancel: &CancelToken) -> Result<Vec<Library>, ClientError> {
        let none: Option<&()> = None;
        let mut found = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let page: ProjectsPage = self
                .call(Route::ListProjects(cursor.as_deref()), none, cancel)
                .await?;
            found.extend(
                page.projects
                    .into_iter()
                    .filter(|p| p.kind == "library" && p.writable && p.selectable)
                    .map(|p| Library {
                        slug: p.slug,
                        display_name: p.display_name,
                    }),
            );
            match page.next_cursor {
                None => return Ok(found),
                Some(next) if cursor.as_deref() == Some(next.as_str()) => {
                    return Err(ClientError::Protocol(
                        "the server answered the same page cursor twice".into(),
                    ));
                }
                Some(next) => cursor = Some(next),
            }
        }
        Err(ClientError::Protocol(format!(
            "the server listed more than {MAX_PAGES} pages of libraries"
        )))
    }

    /// `DELETE /curation/auth/device/key`: the key this client signs with ends itself, for a sign-out
    /// with no device row to forget. A key that ended already is a 401 [`ClientError::Refused`].
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn revoke_own_key(&self, cancel: &CancelToken) -> Result<(), ClientError> {
        let none: Option<&()> = None;
        self.call_empty(Route::EndOwnKey, none, cancel).await
    }

    /// `DELETE {L}/phone/devices/{device_id}` in `library`: the server drops the device's row and
    /// checkpoints and revokes its key. With `keep_key` (`?keep_key=true`, honoured only for the
    /// device's own key) the key stays, so the phone can register in another library. Answers the
    /// row that was removed.
    ///
    /// # Errors
    ///
    /// [`ClientError`]; a `library` or `device_id` that is not a plain slug or id is a
    /// [`ClientError::Protocol`] and nothing is sent.
    pub async fn forget_device(
        &self,
        library: &str,
        device_id: &str,
        keep_key: bool,
        cancel: &CancelToken,
    ) -> Result<PhoneDevice, ClientError> {
        if !safe_segment(library) || !safe_segment(device_id) {
            return Err(ClientError::Protocol(
                "the library or device id is not a plain name".into(),
            ));
        }
        let none: Option<&()> = None;
        self.bound_to(library, device_id)
            .call(Route::ForgetDevice { keep_key }, none, cancel)
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::Value;

    /// The fields this reader needs of `ProjectSummary` exist, as required, in the generated
    /// contract of this line, so a rename on the server fails here and not on a phone.
    #[test]
    fn the_project_fields_the_reader_needs_are_in_the_contract() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../contracts/openapi/curation.json");
        let contract: Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let schemas = &contract["components"]["schemas"];
        let required = |model: &str, field: &str| {
            schemas[model]["required"]
                .as_array()
                .unwrap()
                .iter()
                .any(|f| f == field)
        };
        for field in ["slug", "display_name", "kind", "writable", "selectable"] {
            assert!(required("ProjectSummary", field), "ProjectSummary.{field}");
        }
        assert!(required("ProjectsResponse", "projects"));
        assert!(schemas["ProjectsResponse"]["properties"]["next_cursor"].is_object());
        let kinds = schemas["ProjectSummary"]["properties"]["kind"]["enum"]
            .as_array()
            .unwrap();
        assert!(kinds.iter().any(|k| k == "library"));
    }
}
