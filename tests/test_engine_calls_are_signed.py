"""Every call a Python process makes to the frame engine or the video engine is signed.

A ``tritonclient`` request method takes ``headers=``, a generated stub method ``metadata=``; both
must be :func:`src.config.engine_client.engine_headers`. The scan reads the source, so a new call
site with no entry fails here with its file and line.

The product's own wrappers have methods of the same names (a pool, the engine control, the model
control service). Each one is listed below by file and receiver: a call on any other receiver is
read as a call on the engine.
"""

from __future__ import annotations

import ast
from pathlib import Path

from src.clients._video_engine_pb import video_engine_v1_pb2 as video_pb


REPO_ROOT = Path(__file__).resolve().parents[1]
SIGNED_TREES = ('src', 'docker', 'scripts', 'tests/gpu', 'tests/live')

#: ``tritonclient``'s request methods (grpc, grpc.aio and http clients).
CLIENT_CALLS = frozenset(
    {
        'infer',
        'async_infer',
        'load_model',
        'unload_model',
        'is_model_ready',
        'is_server_live',
        'is_server_ready',
        'get_model_metadata',
        'get_model_config',
        'get_model_repository_index',
        'get_inference_statistics',
    }
)
#: The rpc names of the generated stubs: the video engine's and ``op.vision.v1``'s.
STUB_CALLS = frozenset(
    {'ModelInfer'}
    | {
        call.name
        for service in video_pb.DESCRIPTOR.services_by_name.values()
        for call in service.methods
    }
)
#: What the keyword's value is written with.
SIGNERS = ('engine_headers(', '_metadata()')

WRAPPERS = frozenset(
    {
        ('docker/trainer/incumbent_compare.py', 'incumbent'),
        ('src/clients/frame_engine.py', 'pool'),
        ('src/routers/health.py', 'ModelControlService()'),
        ('src/routers/models_lifecycle.py', 'frame_engine'),
        ('src/services/config_store/ingest_profile_validation.py', 'control'),
        ('src/services/config_store/profile_validation.py', 'control'),
        ('src/services/curation/ingest_gpu_decode.py', 'service.model_pool'),
        ('src/services/engine_inference.py', 'ModelControlService()'),
        ('src/services/library/video/analyse_job.py', 'ports.engine'),
        ('src/services/models/model_switch.py', 'control'),
        ('src/services/periodic/model_idle_unload.py', 'self._control'),
        ('src/services/training/model_load.py', 'control'),
    }
)
#: ``export/`` is part of the engine build key, so it is not edited to sign: it calls no engine
#: directly, only through these.
EXPORT_WRAPPERS = frozenset(
    {
        ('export/export_tasks.py', 'ModelControlService()'),
        ('export/video_models.py', 'fused_onnx'),
    }
)


def _sources(*trees: str) -> list[tuple[str, ast.Module]]:
    found = []
    for tree in trees:
        for path in sorted((REPO_ROOT / tree).rglob('*.py')):
            relative = path.relative_to(REPO_ROOT).as_posix()
            if '/_video_engine_pb/' not in relative:
                found.append((relative, ast.parse(path.read_text(encoding='utf-8'))))
    return found


def _is_signed(call: ast.Call, keyword: str) -> bool:
    return any(
        given.arg == keyword and any(signer in ast.unparse(given.value) for signer in SIGNERS)
        for given in call.keywords
    )


def _engine_uses(module: ast.Module) -> list[tuple[int, str, str, bool]]:
    """``(line, receiver, method, signed)`` of every use of an engine method name: a call, or a
    client method handed on uncalled (which can carry no keyword)."""
    uses = []
    called = set()
    for node in ast.walk(module):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            method = node.func.attr
            if method in CLIENT_CALLS or method in STUB_CALLS:
                keyword = 'headers' if method in CLIENT_CALLS else 'metadata'
                called.add(id(node.func))
                receiver = ast.unparse(node.func.value)
                uses.append((node.lineno, receiver, method, _is_signed(node, keyword)))
    uses.extend(
        (node.lineno, ast.unparse(node.value), node.attr, False)
        for node in ast.walk(module)
        if isinstance(node, ast.Attribute) and node.attr in CLIENT_CALLS and id(node) not in called
    )
    return uses


def test_every_engine_call_is_signed() -> None:
    unsigned = [
        f'{path}:{line}: {receiver}.{method} is not signed'
        for path, module in _sources(*SIGNED_TREES)
        for line, receiver, method, signed in _engine_uses(module)
        if not signed and (path, receiver) not in WRAPPERS
    ]
    assert not unsigned, '\n'.join(unsigned)


def test_the_export_image_calls_no_engine_directly() -> None:
    direct = []
    for path, module in _sources('export'):
        direct += [
            f'{path}:{line}: {receiver}.{method}'
            for line, receiver, method, _ in _engine_uses(module)
            if (path, receiver) not in EXPORT_WRAPPERS
        ]
        for node in ast.walk(module):
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = [getattr(node, 'module', None) or '', *(a.name for a in node.names)]
                if any(n.startswith('tritonclient') or n.endswith('_pb2_grpc') for n in names):
                    direct.append(f'{path}:{node.lineno}: imports an engine client')
    assert not direct, '\n'.join(direct)


def test_every_listed_wrapper_is_still_there() -> None:
    seen = {
        (path, receiver)
        for path, module in _sources(*SIGNED_TREES, 'export')
        for _, receiver, _method, _signed in _engine_uses(module)
    }
    assert not (WRAPPERS | EXPORT_WRAPPERS) - seen
