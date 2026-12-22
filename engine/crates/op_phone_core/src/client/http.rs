//! The network transport: one `reqwest` client with the phone's timeouts and rustls.
//!
//! TLS is rustls with the `ring` provider (no OpenSSL on a phone, and `aws-lc` is refused by
//! `engine/deny.toml`); the provider is installed once per process and the trust roots are the
//! platform's (reqwest's `rustls-no-provider` feature uses the platform verifier). Docs read:
//! <https://docs.rs/reqwest/0.13.5/reqwest/struct.ClientBuilder.html> (`connect_timeout`,
//! `read_timeout`, a per-request `timeout`).

use std::sync::Once;

use super::pin::{CHANGED_SENTENCE, ServerPin, is_pin_mismatch, pinned_config};
use super::{
    ByteStream, CALL_TIMEOUT, CONNECT_TIMEOUT, IDLE_TIMEOUT, MAX_ANSWER_BYTES, Request, Response,
    TransportError, delay_seconds,
};

static PROVIDER: Once = Once::new();

/// Install the process-wide TLS provider (a second install, by another crate, is fine).
pub fn install_tls_provider() {
    PROVIDER.call_once(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

/// A client of one server address.
#[derive(Debug, Clone)]
pub struct HttpTransport {
    client: reqwest::Client,
    server: String,
}

impl HttpTransport {
    /// A transport for the server at `server_url` (`https://photos.example.org`).
    ///
    /// # Errors
    ///
    /// [`TransportError`] when the client cannot be built.
    pub fn new(server_url: &str) -> Result<Self, TransportError> {
        Self::build(server_url, None)
    }

    /// A transport for the https server at `server_url` that trusts exactly the key `pin` names (the
    /// base64 SHA-256 the connect code carries), whatever authority signed its certificate.
    ///
    /// # Errors
    ///
    /// [`TransportError`] when the pin is not a base64 SHA-256, the address is not https, or the
    /// client cannot be built.
    pub fn pinned(server_url: &str, pin: &str) -> Result<Self, TransportError> {
        Self::build(server_url, Some(ServerPin::parse(pin)?))
    }

    fn build(server_url: &str, pin: Option<ServerPin>) -> Result<Self, TransportError> {
        install_tls_provider();
        let address = reqwest::Url::parse(server_url)
            .map_err(|e| TransportError(format!("the server address is not valid: {e}")))?;
        if !matches!(address.scheme(), "http" | "https") || address.host().is_none() {
            return Err(TransportError(
                "the server address must start with http:// or https://".into(),
            ));
        }
        let mut builder = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(IDLE_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("op-phone-core/", env!("CARGO_PKG_VERSION")));
        if let Some(pin) = pin {
            if address.scheme() != "https" {
                return Err(TransportError(
                    "a certificate pin needs an https server address".into(),
                ));
            }
            builder = builder.tls_backend_preconfigured(pinned_config(pin)?);
        }
        let client = builder.build().map_err(|e| TransportError(e.to_string()))?;
        Ok(Self {
            client,
            server: server_url.trim_end_matches('/').to_owned(),
        })
    }

    /// The client, for the upload code to share its connection pool and timeouts.
    #[must_use]
    pub fn client(&self) -> &reqwest::Client {
        &self.client
    }

    /// The server address without a trailing slash.
    #[must_use]
    pub fn server(&self) -> &str {
        &self.server
    }

    fn builder(
        &self,
        request: &Request<'_>,
        path: &str,
        secret: Option<&str>,
    ) -> Result<reqwest::RequestBuilder, TransportError> {
        let method = reqwest::Method::from_bytes(request.route.method().as_bytes())
            .map_err(|e| TransportError(e.to_string()))?;
        let mut url = reqwest::Url::parse(&format!("{}{path}", self.server))
            .map_err(|e| TransportError(e.to_string()))?;
        let query = request.route.query();
        if !query.is_empty() {
            url.query_pairs_mut().extend_pairs(query);
        }
        let mut builder = self.client.request(method, url);
        if let Some(secret) = secret {
            builder = builder.bearer_auth(secret);
        }
        if let Some(from) = request.range_from {
            builder = builder.header(reqwest::header::RANGE, format!("bytes={from}-"));
        }
        if let Some(body) = &request.body {
            builder = builder
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body.clone());
        }
        Ok(builder)
    }

    /// The URL and the headers a call of `request` carries (the credential included), built by the
    /// one request builder every call uses, for a player that makes the call itself.
    ///
    /// # Errors
    ///
    /// [`TransportError`] when the URL cannot be made.
    pub fn describe(
        &self,
        request: &Request<'_>,
        path: &str,
        secret: Option<&str>,
    ) -> Result<(String, Vec<(String, String)>), TransportError> {
        let built = self
            .builder(request, path, secret)?
            .build()
            .map_err(|e| TransportError(e.without_url().to_string()))?;
        let headers = built
            .headers()
            .iter()
            .filter_map(|(name, value)| {
                Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
            })
            .collect();
        Ok((built.url().to_string(), headers))
    }

    /// A buffered call, read up to [`MAX_ANSWER_BYTES`].
    ///
    /// # Errors
    ///
    /// [`TransportError`] when the connection failed, timed out or the answer is too large.
    pub async fn send(
        &self,
        request: &Request<'_>,
        path: &str,
        secret: Option<&str>,
    ) -> Result<Response, TransportError> {
        let mut response = self
            .builder(request, path, secret)?
            .timeout(CALL_TIMEOUT)
            .send()
            .await
            .map_err(|e| failed(&e))?;
        let status = response.status().as_u16();
        let retry_after = retry_after(&response);
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(|e| failed(&e))? {
            body.extend_from_slice(&chunk);
            if body.len() > MAX_ANSWER_BYTES {
                return Err(TransportError("the answer is too large".into()));
            }
        }
        Ok(Response {
            status,
            body,
            retry_after,
        })
    }

    /// A call whose body streams: the status, the `Retry-After` and the body.
    ///
    /// # Errors
    ///
    /// [`TransportError`] when the connection failed or timed out before the headers.
    pub async fn open(
        &self,
        request: &Request<'_>,
        path: &str,
        secret: Option<&str>,
    ) -> Result<(u16, Option<u64>, ByteStream), TransportError> {
        let response = self
            .builder(request, path, secret)?
            .send()
            .await
            .map_err(|e| failed(&e))?;
        Ok((
            response.status().as_u16(),
            retry_after(&response),
            ByteStream::Http(response),
        ))
    }
}

/// The sentence the apps show for a call that got no whole answer: reqwest's own words ("error sending request") are
/// for a developer.
pub(super) fn failed(error: &reqwest::Error) -> TransportError {
    let sentence = if is_pin_mismatch(error) {
        CHANGED_SENTENCE
    } else if error.is_timeout() {
        "The server did not answer in time."
    } else if error.is_connect() {
        "The server could not be reached."
    } else {
        "The connection to the server was lost."
    };
    TransportError(sentence.into())
}

fn retry_after(response: &reqwest::Response) -> Option<u64> {
    delay_seconds(
        response
            .headers()
            .get(reqwest::header::RETRY_AFTER)?
            .to_str()
            .ok()?,
    )
}
