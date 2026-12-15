# kernel-builder image

The pinned toolchain that produces the PTX and cubins under `engine/kernels/` (cuda-oxide, LLVM, `ptxas`, NVRTC). It needs no GPU.
Built by `docker/kernel-builder/Dockerfile`; no compose service runs it.
Use it through `docker/kernel-builder/run.sh`, which runs `cargo xtask kernels ...` in the image with no network.
`run.sh --help` lists the commands.
