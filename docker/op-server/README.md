# op-server image

The Rust server `op-server` (`engine/crates/op_server`): the front on the API port, which answers the routes Rust owns and forwards the rest to `api-py`.
Built by `docker/op-server/Dockerfile`, one image for every role.
Run by the compose service `api` (`docker-compose.yml`); the dev overlay `deploy/compose/docker-compose.dev.yml` builds it from a checkout.
The Python API (`api-py`) is a different image: the `api` target of the root `Dockerfile`.
