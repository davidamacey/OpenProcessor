# op_vision_proto

The contract of the shared image and video engine: `proto/op/vision/v1beta1/vision.proto`, the one
hand-written source, and the Rust types generated from it.

**Vendoring it.** Copy the one proto file into your project and record the commit of this repository
you took it from. Generate your own client from that copy. The package is **beta**: it is the name that
ships, and it is part of every gRPC path. At the freeze it becomes `op.vision.v1` (folder `v1`); you then
copy the file again and change one import path. Until you do, your calls answer `UNIMPLEMENTED`.

**Rust users.** The package has a message named `Box`. `use op_vision_proto::v1beta1::*` shadows the
standard `Box` with it (the generated code uses full paths and is safe), so import names one by one.

Rules, limits and the error model: `docs/design/v080_rust/37_shared_service_phase0_cards.md`.
