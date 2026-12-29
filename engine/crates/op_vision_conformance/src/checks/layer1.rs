//! L1: the tensor layer is under the same sign-in, and its repository calls are the operator's.

use std::time::Duration;

use tonic::{Code, Request, Status};

use super::{Found, Verdict, not_served};
use crate::context::{Context, describe, metadata_of};
use crate::tensor::grpc_inference_service_client::GrpcInferenceServiceClient;
use crate::tensor::{ModelInferRequest, RepositoryModelLoadRequest, ServerLiveRequest};

const PATIENCE: Duration = Duration::from_secs(10);
const NO_SUCH_MODEL: &str = "op-conformance-no-such-model";

fn limited<T>(message: T) -> Request<T> {
    let mut request = Request::new(message);
    request.set_timeout(PATIENCE);
    request
}

/// Holds that a call was refused with `code`.
fn denied<T>(
    context: &Context,
    method: &'static str,
    result: Result<T, Status>,
    code: Code,
) -> Result<(), String> {
    let Err(status) = result else {
        return Err(format!("{method}: answered, expected {code:?}"));
    };
    context.keep(method, &status);
    if status.code() == code {
        Ok(())
    } else {
        Err(format!(
            "{method}: expected {code:?}, got {}",
            describe(&status)
        ))
    }
}

pub(super) async fn l1(context: &Context) -> Found {
    if !context.layer_1 {
        return Ok(not_served("skipped by --skip-layer-1"));
    }
    let mut tensor = GrpcInferenceServiceClient::new(context.channel.clone());
    let live = tensor
        .server_live(limited(ServerLiveRequest {}))
        .await
        .map_err(|status| format!("ServerLive without a secret: {}", describe(&status)))?;
    if !live.into_inner().live {
        return Err("ServerLive says the server is not live".to_owned());
    }
    let unsigned = tensor
        .model_infer(limited(ModelInferRequest {
            model_name: NO_SUCH_MODEL.to_owned(),
            ..ModelInferRequest::default()
        }))
        .await;
    denied(
        context,
        "ModelInfer without a secret",
        unsigned,
        Code::Unauthenticated,
    )?;
    let operator = context
        .capabilities
        .caller
        .as_ref()
        .is_some_and(|caller| caller.operator);
    if !operator {
        let mut request = limited(RepositoryModelLoadRequest {
            model_name: NO_SUCH_MODEL.to_owned(),
            ..RepositoryModelLoadRequest::default()
        });
        *request.metadata_mut() = metadata_of(&context.me()).map_err(|error| error.to_string())?;
        let load = tensor.repository_model_load(request).await;
        denied(
            context,
            "a repository call by a non-operator",
            load,
            Code::PermissionDenied,
        )?;
    }
    Ok(Verdict::Passed)
}
