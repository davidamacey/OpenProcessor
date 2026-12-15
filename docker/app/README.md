# app (combined container) files

Not an image of its own: the s6-overlay service definitions and shell library of the combined container of the home layout.
They are copied into the `api` target of the root `Dockerfile` (`s6-rc.d/`, `user-bundles.d/`, `lib/`).
The combined container is the `api` service of `deploy/compose/docker-compose.home.yml`.
Start times and members are in `s6-rc.d/`; the compose file holds only what a container has (image, mounts, ports).
