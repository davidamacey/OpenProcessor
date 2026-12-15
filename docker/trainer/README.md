# trainer image

The training worker: dataset preparation, the fit process and the incumbent comparison (queue `gpu_train`).
Built by the `trainer` target of the root `Dockerfile`, which copies the Python files and `requirements.txt` from this folder.
Run by the compose service `curation-trainer` (profile `training`, `docker-compose.yml`).
The tracking server is `curation-mlflow` in the same profile.
