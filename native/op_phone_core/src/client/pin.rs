//! Trusting one server by the key of its certificate, for an install that signs its certificate with
//! its own authority.
//!
//! The web page's connect code carries the base64 SHA-256 of the public key of the certificate the
//! web app serves (the `SubjectPublicKeyInfo`, the pin format of RFC 7469 and of `OkHttp`'s
//! `CertificatePinner`). A phone that scanned it trusts exactly that key for that server, so nothing
//! is installed on the phone. A server with another key is refused, with a sentence that says what to
//! do. The certificate must also be inside its validity dates. The hostname and the chain are not
//! checked: the key is the whole trust, which is what a scanned pin means.
//!
//! rustls documents this hook as `ServerCertVerifier` under `dangerous()`; the handshake signature is
//! still verified with the provider's algorithms, so a server must hold the pinned private key.
//! <https://docs.rs/rustls/0.23.46/rustls/client/danger/trait.ServerCertVerifier.html>

use std::fmt;
use std::sync::Arc;

use base64::Engine;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{WebPkiSupportedAlgorithms, ring};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{CertificateError, DigitallySignedStruct, Error, OtherError, SignatureScheme};
use sha2::{Digest, Sha256};
use x509_cert::Certificate;
use x509_cert::der::{Decode, Encode};

use super::TransportError;

/// What the app shows when the server's key is not the pinned one.
pub const CHANGED_SENTENCE: &str = "This server's certificate is not the one this phone was connected to. Scan the connect code on the Phones page again.";

/// The pin: a SHA-256 of a public key.
#[derive(Clone, PartialEq, Eq)]
pub struct ServerPin([u8; 32]);

impl fmt::Debug for ServerPin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ServerPin(..)")
    }
}

impl ServerPin {
    /// Read the base64 of a 32-byte SHA-256.
    ///
    /// # Errors
    ///
    /// [`TransportError`] when the text is not the base64 of 32 bytes.
    pub fn parse(text: &str) -> Result<Self, TransportError> {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(text.trim())
            .ok()
            .and_then(|bytes| <[u8; 32]>::try_from(bytes).ok())
            .ok_or_else(|| {
                TransportError("the certificate pin is not the base64 of a SHA-256".into())
            })?;
        Ok(Self(bytes))
    }
}

/// The error a verifier raises for a key that is not the pin; the transport turns it into
/// [`CHANGED_SENTENCE`].
#[derive(Debug)]
struct PinMismatch;

impl fmt::Display for PinMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the server's key is not the pinned key")
    }
}

impl std::error::Error for PinMismatch {}

#[derive(Debug)]
struct PinnedVerifier {
    pin: ServerPin,
    algorithms: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for PinnedVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        let cert = Certificate::from_der(end_entity.as_ref())
            .map_err(|_| Error::InvalidCertificate(CertificateError::BadEncoding))?;
        let validity = &cert.tbs_certificate.validity;
        let at = now.as_secs();
        if at < validity.not_before.to_unix_duration().as_secs() {
            return Err(Error::InvalidCertificate(CertificateError::NotValidYet));
        }
        if at > validity.not_after.to_unix_duration().as_secs() {
            return Err(Error::InvalidCertificate(CertificateError::Expired));
        }
        let spki = cert
            .tbs_certificate
            .subject_public_key_info
            .to_der()
            .map_err(|_| Error::InvalidCertificate(CertificateError::BadEncoding))?;
        if Sha256::digest(spki).as_slice() == self.pin.0 {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(Error::InvalidCertificate(CertificateError::Other(
                OtherError(Arc::new(PinMismatch)),
            )))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.algorithms)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

/// The TLS configuration of a client that trusts only `pin`.
///
/// # Errors
///
/// [`TransportError`] when the provider has no safe protocol versions (never, with `ring`).
pub fn pinned_config(pin: ServerPin) -> Result<rustls::ClientConfig, TransportError> {
    let provider = Arc::new(ring::default_provider());
    let algorithms = provider.signature_verification_algorithms;
    rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| TransportError(e.to_string()))
        .map(|builder| {
            builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(PinnedVerifier { pin, algorithms }))
                .with_no_client_auth()
        })
}

/// Whether `error`, or anything it wraps, is a key that is not the pinned one.
///
/// A TLS failure reaches the caller inside `io::Error`s (one per layer of the connector), whose
/// `source()` skips the error they hold
/// (<https://doc.rust-lang.org/std/io/struct.Error.html#method.get_ref>), so each `io::Error` of the
/// chain is opened with `get_ref` until the error it holds is not one.
#[must_use]
pub fn is_pin_mismatch(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(err) = current {
        let mut layer = Some(err);
        while let Some(held) = layer {
            if is_pinned_key_error(held) {
                return true;
            }
            layer = held
                .downcast_ref::<std::io::Error>()
                .and_then(std::io::Error::get_ref)
                .map(|inner| inner as &(dyn std::error::Error + 'static));
        }
        current = err.source();
    }
    false
}

fn is_pinned_key_error(err: &(dyn std::error::Error + 'static)) -> bool {
    matches!(
        err.downcast_ref::<Error>(),
        Some(Error::InvalidCertificate(CertificateError::Other(other)))
            if other.0.downcast_ref::<PinMismatch>().is_some()
    )
}
