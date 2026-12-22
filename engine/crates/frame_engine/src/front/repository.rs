//! The repository calls of the front (plan 6.4), as methods of [`Front`] the service trait
//! delegates to: each asks the [`ModelRepository`](crate::repository::ModelRepository) the front
//! was built with and answers `UNIMPLEMENTED` when it has none. The semantics are explicit model
//! control (<https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_management.md>).

use std::sync::Arc;

use tonic::Status;

use super::Front;
use crate::pipeline::Pipeline;
use crate::proto::repository_index_response::ModelIndex;
use crate::proto::{
    ModelConfigRequest, ModelConfigResponse, ModelStatisticsRequest, ModelStatisticsResponse,
    RepositoryIndexRequest, RepositoryIndexResponse, RepositoryModelLoadRequest,
    RepositoryModelLoadResponse, RepositoryModelUnloadRequest, RepositoryModelUnloadResponse,
};
use crate::repository::ModelRepository;

impl<P: Pipeline> Front<P> {
    fn repository(&self) -> Result<&Arc<dyn ModelRepository>, Status> {
        self.state
            .repository
            .as_ref()
            .ok_or_else(|| Status::unimplemented("this engine serves no model repository"))
    }

    /// Whether a model of the repository serves calls now (false without a repository).
    pub(super) fn repository_ready(&self, name: &str) -> bool {
        self.state
            .repository
            .as_ref()
            .is_some_and(|r| r.is_ready(name))
    }

    pub(super) async fn repository_model_index(
        &self,
        request: RepositoryIndexRequest,
    ) -> Result<RepositoryIndexResponse, Status> {
        let rows = self.repository()?.index(request.ready).await?;
        Ok(RepositoryIndexResponse {
            models: rows
                .into_iter()
                .map(|e| ModelIndex {
                    name: e.name,
                    version: e.version,
                    state: e.state.to_owned(),
                    reason: e.reason,
                })
                .collect(),
        })
    }

    pub(super) async fn repository_load(
        &self,
        request: RepositoryModelLoadRequest,
    ) -> Result<RepositoryModelLoadResponse, Status> {
        self.repository()?.load(&request.model_name).await?;
        Ok(RepositoryModelLoadResponse {})
    }

    pub(super) async fn repository_unload(
        &self,
        request: RepositoryModelUnloadRequest,
    ) -> Result<RepositoryModelUnloadResponse, Status> {
        self.repository()?.unload(&request.model_name).await?;
        Ok(RepositoryModelUnloadResponse {})
    }

    pub(super) async fn repository_model_config(
        &self,
        request: ModelConfigRequest,
    ) -> Result<ModelConfigResponse, Status> {
        let mut config = self
            .repository()?
            .config(&request.name, &request.version)
            .await?;
        // A shipped model's calls are held to the contract's batch limit, not the file's (an
        // install's file can be older), so the config states the limit the calls get.
        if let Some(shipped) = super::tensor::shipped(&request.name) {
            config.max_batch_size = i32::try_from(shipped.max_batch_size).unwrap_or(i32::MAX);
        }
        Ok(ModelConfigResponse {
            config: Some(config),
        })
    }

    pub(super) async fn repository_model_statistics(
        &self,
        request: ModelStatisticsRequest,
    ) -> Result<ModelStatisticsResponse, Status> {
        let model_stats = self.repository()?.statistics(&request.name).await?;
        Ok(ModelStatisticsResponse { model_stats })
    }
}
