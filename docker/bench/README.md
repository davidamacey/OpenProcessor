# bench images and stacks

Measurement beds, not part of the product; none is published or part of a compose project of the stack.
`three_stacks/` brings up three stacks side by side (`up.sh`); `vectordb/` holds the vector-database comparison compose files.
`yolocu/` is the Dockerfile of a scratch image for the yolo.cu timing arm, built locally with `docker build -f docker/bench/yolocu/Dockerfile`.
Each header says how to run it; results go to `docs/benchmarks/`.
