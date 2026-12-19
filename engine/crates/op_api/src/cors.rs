//! CORS with the rule and the answers of Starlette's `CORSMiddleware` as `src/core/cors.py`
//! configures it: a page on the configured public origin (`OP_PUBLIC_URL`), on `localhost`,
//! `127.0.0.1` or `[::1]` over http or https at one of the product's own ports (`OP_LOOPBACK_PORTS`, default 4603 and
//! 5184) or on an origin of `OP_EXTRA_ORIGINS` may call the API with credentials. A page on a
//! private-network address or on any other loopback port may not: with credentials it would make
//! every device on the LAN a cross-site request path for the session cookie. The list is read
//! exactly as `AccountSettings.allowed_origins` reads it ([`AllowedOrigins`]), and
//! `contracts/json/cors_cases.json` holds the two to the same answers.
//!
//! Two places apply it, never both to one answer:
//!
//! - The routes Rust owns get [`on_owned_routes`]: it answers their preflight requests and adds
//!   the simple-response headers to their answers.
//! - An answer the front builds itself (the 503 for an upstream that is down or a shed request,
//!   the 502, the 400, the 500 of a panic) gets [`on_front_answers`]: Starlette's middleware
//!   wraps every answer of the Python app, errors included, and a browser that cannot read the
//!   status and `Retry-After` of such an answer cannot back off as the frontend does.
//!
//! An answer forwarded from the Python API is left alone, and so is a preflight request for one of
//! its routes: the Python API answers it, and two `Access-Control-Allow-Origin` headers make a
//! browser refuse the response.
//!
//! tower-http's `CorsLayer` is not used: it treats every `OPTIONS` request as a preflight, where
//! Starlette (and so FastAPI's 405 for a plain `OPTIONS /live`) does so only with an `Origin` and
//! an `Access-Control-Request-Method`, and its answers differ in the details a browser console
//! shows (the method list, `Vary`, the 400 text).

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::Response;
use http::header::{
    ACCESS_CONTROL_ALLOW_CREDENTIALS, ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS,
    ACCESS_CONTROL_ALLOW_ORIGIN, ACCESS_CONTROL_EXPOSE_HEADERS, ACCESS_CONTROL_MAX_AGE,
    ACCESS_CONTROL_REQUEST_HEADERS, ACCESS_CONTROL_REQUEST_METHOD, CONTENT_TYPE, HeaderValue,
    ORIGIN, VARY,
};
use http::{HeaderMap, Method, StatusCode};
use op_config::Env;
use reqwest::Url;

use crate::errors::FrontAnswer;

/// The public origin of the product (`https://photos.example.test:5184`).
pub const PUBLIC_URL: &str = "OP_PUBLIC_URL";
/// The ports the product publishes on loopback, comma separated.
pub const LOOPBACK_PORTS: &str = "OP_LOOPBACK_PORTS";
/// Other origins allowed (a developer's Vite server), comma separated.
pub const EXTRA_ORIGINS: &str = "OP_EXTRA_ORIGINS";

const DEFAULT_LOOPBACK_PORTS: [u16; 2] = [4603, 5184];
const LOOPBACK_HOSTS: [&str; 3] = ["localhost", "127.0.0.1", "[::1]"];
const LOOPBACK_SCHEMES: [&str; 2] = ["http", "https"];

/// Why an origin setting is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OriginError {
    /// The environment variable.
    pub key: &'static str,
    /// What is wrong with its value.
    pub reason: String,
}

impl std::fmt::Display for OriginError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.key, self.reason)
    }
}

impl std::error::Error for OriginError {}

/// The origins a page may call the API from, as Starlette's `allow_origins` list: a request's
/// `Origin` must equal one of them exactly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllowedOrigins(Arc<[String]>);

impl AllowedOrigins {
    /// Read `OP_PUBLIC_URL`, `OP_LOOPBACK_PORTS` and `OP_EXTRA_ORIGINS` as
    /// `AccountSettings.allowed_origins` of `src/config/accounts.py` does: the public origin, the
    /// loopback names on each port, the extra origins.
    ///
    /// # Errors
    ///
    /// [`OriginError`] for a value that is not an origin (a scheme of `http` or `https` and a host,
    /// no user, path, query or fragment) or a port that is not a number from 1 to 65535.
    pub fn from_env(env: &Env) -> Result<Self, OriginError> {
        let text = |key: &'static str| -> Result<String, OriginError> {
            env.get(key, String::new()).map_err(|e| OriginError {
                key,
                reason: e.to_string(),
            })
        };
        let mut origins: Vec<String> = Vec::new();
        let public = text(PUBLIC_URL)?;
        if !public.trim().is_empty() {
            origins.push(origin_of(&public, PUBLIC_URL)?);
        }
        let ports = loopback_ports(&text(LOOPBACK_PORTS)?)?;
        for port in ports {
            for host in LOOPBACK_HOSTS {
                for scheme in LOOPBACK_SCHEMES {
                    origins.push(format!("{scheme}://{host}:{port}"));
                }
            }
        }
        for item in list(&text(EXTRA_ORIGINS)?) {
            origins.push(origin_of(item, EXTRA_ORIGINS)?);
        }
        let mut seen = std::collections::HashSet::new();
        origins.retain(|origin| seen.insert(origin.clone()));
        Ok(Self(origins.into()))
    }

    /// Whether `origin` is one of the allowed origins.
    #[must_use]
    pub fn allows(&self, origin: &HeaderValue) -> bool {
        origin
            .to_str()
            .is_ok_and(|text| self.0.iter().any(|allowed| allowed == text))
    }
}

fn list(text: &str) -> impl Iterator<Item = &str> {
    text.split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
}

fn loopback_ports(text: &str) -> Result<Vec<u16>, OriginError> {
    let mut ports: Vec<u16> = Vec::new();
    for item in list(text) {
        let port = item
            .bytes()
            .all(|b| b.is_ascii_digit())
            .then(|| item.parse::<u16>().ok())
            .flatten()
            .filter(|port| *port >= 1)
            .ok_or_else(|| OriginError {
                key: LOOPBACK_PORTS,
                reason: format!("{item:?} must be ports from 1 to 65535, comma separated"),
            })?;
        if !ports.contains(&port) {
            ports.push(port);
        }
    }
    if ports.is_empty() {
        ports.extend(DEFAULT_LOOPBACK_PORTS);
    }
    Ok(ports)
}

/// The origin (`scheme://host[:port]`, lower case, default port left out) of an address that is an
/// origin and nothing more (`origin_of` of `src/config/accounts.py`).
fn origin_of(value: &str, key: &'static str) -> Result<String, OriginError> {
    let refuse = |reason: &str| OriginError {
        key,
        reason: format!("{value:?} {reason}"),
    };
    let url = Url::parse(value.trim())
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https") && url.host_str().is_some())
        .ok_or_else(|| refuse("must be an http:// or https:// address with a host"))?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.path() != "/"
        || url.query().is_some_and(|q| !q.is_empty())
        || url.fragment().is_some_and(|f| !f.is_empty())
    {
        return Err(refuse(
            "must be an origin only: no user, path, query or fragment",
        ));
    }
    let host = url.host_str().unwrap_or_default();
    let port = url.port().map_or_default(|p| format!(":{p}"));
    Ok(format!("{}://{host}{port}", url.scheme()))
}

/// What `allow_methods=['*']` stands for in Starlette 1.7 (`ALL_METHODS`).
const ALL_METHODS: [&str; 8] = [
    "DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT", "QUERY",
];

/// Seconds a browser may keep a preflight answer (Starlette's default).
const PREFLIGHT_MAX_AGE: &str = "600";

/// `Vary` of a preflight answer, as Starlette writes it.
const PREFLIGHT_VARY: &str = "Origin, Access-Control-Request-Method, Access-Control-Request-Headers, Access-Control-Request-Private-Network";

/// `expose_headers` of `src/core/cors.py`, as Starlette joins them.
const EXPOSED: &str = "X-Request-ID, X-Process-Time";

/// CORS for the routes Rust owns: a preflight request (`OPTIONS` with `Origin` and
/// `Access-Control-Request-Method`) is answered here, any other request goes on and its answer
/// gets the simple-response headers (`Vary: Origin` also without an `Origin`, as Starlette does).
pub async fn on_owned_routes(
    State(origins): State<AllowedOrigins>,
    request: Request,
    next: Next,
) -> Response {
    let origin = request.headers().get(ORIGIN).cloned();
    if let Some(origin) = &origin
        && request.method() == Method::OPTIONS
        && request
            .headers()
            .contains_key(ACCESS_CONTROL_REQUEST_METHOD)
    {
        let mut answer = preflight(&origins, origin, request.headers());
        answer.extensions_mut().insert(Applied);
        return answer;
    }
    let mut response = next.run(request).await;
    add_simple_headers(&mut response, origin.as_ref(), &origins);
    response
}

fn preflight(origins: &AllowedOrigins, origin: &HeaderValue, request: &HeaderMap) -> Response {
    let mut failures: Vec<&str> = Vec::new();
    let mut builder = Response::builder()
        .header(VARY, PREFLIGHT_VARY)
        .header(ACCESS_CONTROL_ALLOW_METHODS, ALL_METHODS.join(", "))
        .header(ACCESS_CONTROL_MAX_AGE, PREFLIGHT_MAX_AGE)
        .header(ACCESS_CONTROL_ALLOW_CREDENTIALS, "true");
    if origins.allows(origin) {
        builder = builder.header(ACCESS_CONTROL_ALLOW_ORIGIN, origin);
    } else {
        failures.push("origin");
    }
    let method_ok = request
        .get(ACCESS_CONTROL_REQUEST_METHOD)
        .and_then(|m| m.to_str().ok())
        .is_some_and(|m| ALL_METHODS.contains(&m));
    if !method_ok {
        failures.push("method");
    }
    if let Some(requested) = request.get(ACCESS_CONTROL_REQUEST_HEADERS) {
        builder = builder.header(ACCESS_CONTROL_ALLOW_HEADERS, requested);
    }
    if request.contains_key("access-control-request-private-network") {
        failures.push("private-network");
    }
    let (status, text) = if failures.is_empty() {
        (StatusCode::OK, "OK".to_owned())
    } else {
        (
            StatusCode::BAD_REQUEST,
            format!("Disallowed CORS {}", failures.join(", ")),
        )
    };
    builder
        .status(status)
        .header(CONTENT_TYPE, "text/plain; charset=utf-8")
        .body(Body::from(text))
        .unwrap_or_default()
}

/// Give an answer the front built itself the headers Starlette's `CORSMiddleware` gives a simple
/// response of the Python app. An answer from the Python API, and one that already carries CORS
/// headers from [`on_owned_routes`], is returned as it is.
pub async fn on_front_answers(
    State(origins): State<AllowedOrigins>,
    request: Request,
    next: Next,
) -> Response {
    let origin = request.headers().get(ORIGIN).cloned();
    let mut response = next.run(request).await;
    let built_here = response.extensions().get::<FrontAnswer>().is_some();
    if built_here && response.extensions().get::<Applied>().is_none() {
        add_simple_headers(&mut response, origin.as_ref(), &origins);
    }
    response
}

/// Marks an answer that has had its CORS headers, so the second layer does not add them again.
#[derive(Clone, Copy)]
struct Applied;

/// What Starlette adds to every response: `Vary: Origin`, and with an `Origin` also credentials
/// and the exposed headers, and the origin itself when it is allowed.
fn add_simple_headers(
    response: &mut Response,
    origin: Option<&HeaderValue>,
    origins: &AllowedOrigins,
) {
    response.extensions_mut().insert(Applied);
    let headers = response.headers_mut();
    if let Some(origin) = origin {
        headers.insert(
            ACCESS_CONTROL_ALLOW_CREDENTIALS,
            HeaderValue::from_static("true"),
        );
        headers.insert(
            ACCESS_CONTROL_EXPOSE_HEADERS,
            HeaderValue::from_static(EXPOSED),
        );
        if origins.allows(origin) {
            headers.insert(ACCESS_CONTROL_ALLOW_ORIGIN, origin.clone());
        }
    }
    append_vary_origin(headers);
}

fn append_vary_origin(headers: &mut HeaderMap) {
    let mut joined: Vec<u8> = Vec::new();
    for value in headers.get_all(VARY) {
        joined.extend_from_slice(value.as_bytes());
        joined.extend_from_slice(b", ");
    }
    joined.extend_from_slice(b"Origin");
    if let Ok(value) = HeaderValue::from_bytes(&joined) {
        headers.insert(VARY, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn origins(pairs: &[(&str, &str)]) -> Result<AllowedOrigins, OriginError> {
        AllowedOrigins::from_env(&Env::from_pairs(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned())),
        ))
    }

    fn allows(set: &AllowedOrigins, origin: &str) -> bool {
        set.allows(&HeaderValue::from_str(origin).unwrap())
    }

    #[test]
    fn nothing_set_allows_the_loopback_names_on_the_products_two_ports_only() {
        let set = origins(&[]).unwrap();
        for port in [4603, 5184] {
            for host in ["localhost", "127.0.0.1", "[::1]"] {
                for scheme in ["http", "https"] {
                    assert!(
                        allows(&set, &format!("{scheme}://{host}:{port}")),
                        "{scheme}://{host}:{port}"
                    );
                }
            }
        }
        for refused in [
            "http://localhost",
            "https://localhost",
            "http://localhost:9999",
            "https://localhost:9999",
            "https://192.168.1.20:5184",
            "http://192.168.1.20:5184",
            "http://10.0.0.5",
            "http://host.docker.internal",
        ] {
            assert!(!allows(&set, refused), "{refused}");
        }
    }

    #[test]
    fn the_public_url_is_one_origin_in_python_s_normal_form() {
        for (given, origin) in [
            (
                "https://photos.example.test:5184",
                "https://photos.example.test:5184",
            ),
            (
                "https://Photos.Example.test:443/",
                "https://photos.example.test",
            ),
            (
                "http://photos.example.test:80",
                "http://photos.example.test",
            ),
            ("https://[2001:db8::1]:8443", "https://[2001:db8::1]:8443"),
        ] {
            let set = origins(&[(PUBLIC_URL, given)]).unwrap();
            assert!(allows(&set, origin), "{given} -> {origin}");
            assert!(
                !allows(&set, &format!("{origin}/")),
                "{origin}/ is not an Origin"
            );
        }
    }

    #[test]
    fn a_public_url_that_is_not_an_origin_is_refused_by_name() {
        for bad in [
            "photos.example.test:5184",
            "ftp://photos.example.test",
            "https://user@photos.example.test",
            "https://photos.example.test/app",
            "https://photos.example.test?x=1",
            "https://photos.example.test#top",
            "https://",
        ] {
            let error = origins(&[(PUBLIC_URL, bad)]).unwrap_err();
            assert_eq!(error.key, PUBLIC_URL, "{bad}");
        }
    }

    #[test]
    fn ports_replace_the_defaults_repeat_harmlessly_and_must_be_ports() {
        let set = origins(&[(LOOPBACK_PORTS, "8080, 8080 ,9000")]).unwrap();
        assert!(allows(&set, "http://localhost:8080") && allows(&set, "http://localhost:9000"));
        assert!(!allows(&set, "http://localhost:4603"));
        for bad in ["0", "65536", "http", "80;81", "-1", "8080,x"] {
            let error = origins(&[(LOOPBACK_PORTS, bad)]).unwrap_err();
            assert_eq!(error.key, LOOPBACK_PORTS, "{bad}");
        }
    }

    #[test]
    fn extra_origins_are_added_and_an_unreadable_one_is_refused() {
        let set = origins(&[(
            EXTRA_ORIGINS,
            "http://localhost:5173, https://dev.example.test",
        )])
        .unwrap();
        assert!(allows(&set, "http://localhost:5173") && allows(&set, "https://dev.example.test"));
        assert_eq!(
            origins(&[(EXTRA_ORIGINS, "nope")]).unwrap_err().key,
            EXTRA_ORIGINS
        );
    }

    #[test]
    fn a_header_that_is_not_text_is_never_allowed() {
        let set = origins(&[]).unwrap();
        assert!(!set.allows(&HeaderValue::from_bytes(b"http://localhost:\xe9").unwrap()));
    }
}
