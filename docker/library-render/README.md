# library-render image

The worker that renders memory slideshows to MP4 (queue `media_render`).
Built by the `render` target of the root `Dockerfile`; this folder holds only its `requirements.txt`.
Run by the compose service `library-render` (profile `render`, `docker-compose.yml`).
It uses the pinned ffmpeg build and the Beat This model baked into the image.
