//! The filling while the families are gated (plan section 6.1): the models named in
//! `OP_FRAME_ENGINE_NATIVE_MODELS` go to the in-process runtime, every other call to the model
//! server as today. Both answer the same [`InferCall`] with the same [`OutputTensor`]s, so the
//! branches cannot tell them apart and a speed or parity row can run the same photos through
//! either by changing the list. `Routed` and the server's filling are deleted at the switch.

use std::collections::BTreeSet;
use std::future::Future;

use gpu_frame::{CallError, InferCall, ModelCalls, OutputTensor};

/// A filling that serves models beyond a fixed list: the in-process runtime holds every model
/// loaded into its registry, including one added after the engine started (a promoted model).
pub trait Holds {
    /// Whether `model` is, or was, loaded into this filling.
    fn holds(&self, model: &str) -> bool;
}

/// Calls to `native` for the models in the set and the models it holds, to `server` for the rest.
pub struct Routed<N, S> {
    native: N,
    server: S,
    names: BTreeSet<String>,
}

impl<N: Holds, S> Routed<N, S> {
    /// The models `names` go to `native`; every other model to `server`.
    pub fn new(native: N, server: S, names: impl IntoIterator<Item = String>) -> Self {
        Self {
            native,
            server,
            names: names.into_iter().collect(),
        }
    }

    /// Whether `model` is served in process.
    pub fn is_native(&self, model: &str) -> bool {
        self.names.contains(model) || self.native.holds(model)
    }

    /// The in-process filling.
    pub fn native(&self) -> &N {
        &self.native
    }

    /// The model server's filling.
    pub fn server(&self) -> &S {
        &self.server
    }
}

impl<N: ModelCalls + Holds, S: ModelCalls> ModelCalls for Routed<N, S> {
    fn infer<'a>(
        &'a self,
        call: InferCall<'a>,
    ) -> impl Future<Output = Result<Vec<OutputTensor>, CallError>> + Send + 'a {
        let native = self.is_native(call.model);
        async move {
            if native {
                self.native.infer(call).await
            } else {
                self.server.infer(call).await
            }
        }
    }
}

/// A shared filling: the model server's, held by the engine and by the repository's calls at once.
pub struct Held<T>(pub std::sync::Arc<T>);

impl<T> Clone for Held<T> {
    fn clone(&self) -> Self {
        Self(std::sync::Arc::clone(&self.0))
    }
}

impl<T: Holds> Holds for Held<T> {
    fn holds(&self, model: &str) -> bool {
        self.0.holds(model)
    }
}

impl<T: ModelCalls> ModelCalls for Held<T> {
    fn infer<'a>(
        &'a self,
        call: InferCall<'a>,
    ) -> impl Future<Output = Result<Vec<OutputTensor>, CallError>> + Send + 'a {
        self.0.infer(call)
    }
}
