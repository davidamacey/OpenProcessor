# postgres image

PostgreSQL 18 with pgvector and VectorChord, the vector index of every embedding space.
Built by `docker/postgres/Dockerfile` (a standalone file; the root `Dockerfile` is not used).
Run by the compose service `postgres`, and by `backup-verify-db`, which restores a backup into a second server of the same build.
The header of the Dockerfile names the pinned versions and where each comes from.
