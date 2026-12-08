"""Weight converters: an upstream checkpoint becomes FP32 safetensors plus a verified ``model.json``.

``common`` holds the manifest model, the writer and the structural verifier; ``reference`` holds the
numeric comparison against the source framework. Plan: ``docs/design/v080_rust/00_plan.md`` section 6.6.
"""
