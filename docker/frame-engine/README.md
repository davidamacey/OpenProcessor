# frame-engine image

The Rust frame engine (`engine/`): it decodes each photo once on the GPU and runs every model branch from that frame.
Built by `docker/frame-engine/Dockerfile` (the whole file is one image; the build command is in its header).
Run by the compose service `frame-engine` (`docker-compose.yml`); the dev overlay builds it from a checkout.
`cuda-pins.txt` pins the CUDA packages; `LICENSING.txt` and the CycloneDX file list the vendored libraries.
