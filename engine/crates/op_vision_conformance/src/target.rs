//! The engine under test, the identity the kit calls it with and the files it sends.

use op_vision_proto::metadata::QueueClass;

/// The engine under test.
#[derive(Clone)]
pub struct Target {
    /// Its address as a URI, `http://` or `https://`.
    pub address: String,
    /// The value of `op-client`.
    pub client: String,
    /// The client's secret.
    pub secret: String,
    /// The queue class of the kit's calls. None: none is sent.
    pub class: Option<QueueClass>,
    /// The PEM of the authority that signed the engine's certificate, for `https`.
    pub ca_certificate: Option<Vec<u8>>,
}

/// What the kit sends.
#[derive(Debug, Clone, Default)]
pub struct Inputs {
    /// Encoded images. At least one.
    pub images: Vec<Vec<u8>>,
    /// An encoded video clip. Without it the checks that need one are not served.
    pub clip: Option<Vec<u8>>,
    /// A file key and the file's size. The key's first part is the name of a mount of the caller.
    /// Without it check K1 is not served.
    pub key: Option<(String, i64)>,
}

/// Which checks run.
#[derive(Debug, Clone)]
pub struct Options {
    /// Check ids. Empty: every check.
    pub only: Vec<String>,
    /// Whether the engine offers the tensor layer (check L1).
    pub layer_1: bool,
}

/// Why no check could run.
#[derive(Debug, thiserror::Error)]
pub enum SetupError {
    /// No image was given.
    #[error("at least one image is needed")]
    NoImage,
    /// The address is not a URI, or the certificate is not usable.
    #[error("the address {address}: {source}")]
    Address {
        /// The address given.
        address: String,
        /// What is wrong with it.
        source: tonic::transport::Error,
    },
    /// The descriptor set this build wrote does not decode.
    #[error("the descriptor set of the contract does not decode: build the kit again")]
    Descriptors,
    /// The client's name or secret cannot be sent as metadata.
    #[error("the client name and the secret must be visible ASCII")]
    Metadata,
    /// The engine did not answer its capabilities.
    #[error("the engine did not answer Capabilities: {0}")]
    Capabilities(Box<tonic::Status>),
}
