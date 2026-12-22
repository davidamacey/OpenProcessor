"""The `engine-build` one-shot: the TensorRT engines are built in the export image on the frame engine's card.

Plan 09 section 4.3 (card T4). The service is run by the model-setup step `engines` and `models engines`; `up` never
starts it.
"""

from __future__ import annotations

from compose._helpers import _services


def test_engine_build_is_the_export_image_on_the_engines_card_with_a_writable_repository() -> None:
    services = _services()
    build, export = services['engine-build'], services['model-export']
    assert build['profiles'] == ['setup']
    assert build['restart'] == 'no'
    assert build['image'] == export['image']
    assert not build.get('ports')
    volumes = [str(v) for v in build['volumes']]
    assert './models:/app/models' in volumes
    for service in ('engine-build', 'model-export-worker'):
        mounts = [str(v) for v in services[service]['volumes']]
        # what the builder keeps between runs: without a mount it goes with the container
        for cache in ('tensorrt_timing', 'prepared', 'engines'):
            want = f'${{OP_MODEL_CACHE_DIR:-./cache}}/{cache}:/app/cache/{cache}'
            assert want in mounts, (service, cache)
    device = build['deploy']['resources']['reservations']['devices'][0]
    assert (
        device['device_ids']
        == services['frame-engine']['deploy']['resources']['reservations']['devices'][0][
            'device_ids'
        ]
    )
