//! The request path as the access log may show it: the one segment that is a secret is replaced.
//!
//! A setup or reset link (`/setup/<token>` for the page, `/curation/auth/setup/<token>[/...]` for the
//! API) and an email's unsubscribe link (`/curation/notifications/unsubscribe/<token>`) carry a
//! single-use credential in the path. OWASP: sensitive data such as access tokens must not be written
//! to logs, and a secret in a URL is the case the Logging Cheat Sheet and the Session Management
//! Cheat Sheet name (<https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html>,
//! "Data to exclude"). The Python API (`src/core/logging.py`, `MaskSetupToken`) and the static front's
//! nginx log (`frontend/nginx.conf`) mask the same segments with the same marker.

use std::borrow::Cow;

/// What replaces a secret segment.
pub const MASK: &str = "***";

/// A segment that, when it is the previous one, makes the next segment a secret.
const SECRET_AFTER: [&str; 2] = ["setup", "unsubscribe"];

/// `path` with every secret segment replaced by [`MASK`]; borrowed when there is none.
#[must_use]
pub fn masked(path: &str) -> Cow<'_, str> {
    let mut previous = "";
    let mut found = false;
    for segment in path.split('/') {
        if SECRET_AFTER.contains(&previous) && !segment.is_empty() {
            found = true;
            break;
        }
        previous = segment;
    }
    if !found {
        return Cow::Borrowed(path);
    }
    let mut previous = "";
    let rebuilt: Vec<&str> = path
        .split('/')
        .map(|segment| {
            let secret = SECRET_AFTER.contains(&previous) && !segment.is_empty();
            previous = segment;
            if secret { MASK } else { segment }
        })
        .collect();
    Cow::Owned(rebuilt.join("/"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: &str = "k3Jx9_aBcD-eFgHiJkLmNoPqRsTuVwXyZ0123456789";

    #[test]
    fn the_token_of_a_setup_page_is_masked() {
        assert_eq!(masked(&format!("/setup/{TOKEN}")), "/setup/***");
    }

    #[test]
    fn the_token_of_a_setup_api_route_is_masked_and_its_tail_kept() {
        for tail in ["", "/password", "/passkey/options", "/passkey/verify"] {
            assert_eq!(
                masked(&format!("/curation/auth/setup/{TOKEN}{tail}")),
                format!("/curation/auth/setup/***{tail}")
            );
        }
    }

    #[test]
    fn the_token_of_an_unsubscribe_link_is_masked() {
        assert_eq!(
            masked(&format!("/curation/notifications/unsubscribe/{TOKEN}")),
            "/curation/notifications/unsubscribe/***"
        );
    }

    #[test]
    fn other_paths_are_returned_as_they_are_without_a_copy() {
        for path in ["/", "/setup", "/setup/", "/curation/auth/status", "/live"] {
            assert!(
                matches!(masked(path), Cow::Borrowed(p) if p == path),
                "{path}"
            );
        }
    }
}
