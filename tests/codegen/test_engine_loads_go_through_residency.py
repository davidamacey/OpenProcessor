"""No caller asks the engine to load a model except through :mod:`src.clients.model_residency`.

A load made beside it meets a full card with no room made for it and fails for good, while the same model
loads through residency after an idle one is unloaded.
"""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TREES = ('src', 'export', 'scripts/curation')

#: ``(file, called expression)`` of every load that is allowed to exist, with why.
ALLOWED = {
    ('src/clients/model_residency.py', 'client.load_model'),  # residency itself, sync
    ('src/clients/model_residency.py', 'control.load'),  # residency itself, async
    ('src/clients/engine_control.py', 'client.load_model'),  # the RPC that residency calls
    ('export/export_tasks.py', 'ModelControlService().load_model'),  # the same service
    ('export/video_models.py', 'fused_onnx.load_model'),  # reads an ONNX file, no engine
    (
        'src/routers/models_lifecycle.py',
        'frame_engine.load_model',
    ),  # ModelControlService, through residency
    ('src/services/periodic/model_idle_unload.py', 'self._control.load_model'),  # the same service
    (
        'src/services/models/idle_unload.py',
        'frame_engine.load',
    ),  # the claim pass, backed by the same service
    # the video engine's LoadModel registers a detector there; residency has made room for it first
    ('src/services/library/video/analyse_job.py', 'ports.engine.load_model'),
}
_CONTROLS = frozenset(
    {'control', 'frame_engine', 'EngineControl()', 'engine_control.EngineControl()'}
)


def _loads(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        receiver = ast.unparse(node.func.value)
        if node.func.attr == 'load_model' or (node.func.attr == 'load' and receiver in _CONTROLS):
            found.add(f'{receiver}.{node.func.attr}')
    return found


def test_every_engine_load_is_residencys_or_named_here() -> None:
    found = {
        (str(path.relative_to(ROOT)), call)
        for tree in TREES
        for path in sorted((ROOT / tree).rglob('*.py'))
        for call in _loads(path)
    }
    assert found - ALLOWED == set(), 'make the model resident through residency.prepare'
    assert ALLOWED - found == set(), 'an allowed call is gone: delete its line'


def test_every_pe_encoder_the_product_builds_can_make_room_for_its_text_tower() -> None:
    without = {
        str(path.relative_to(ROOT))
        for tree in TREES
        for path in sorted((ROOT / tree).rglob('*.py'))
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == 'PEEncoder'
        and 'make_room' not in {keyword.arg for keyword in node.keywords}
    }
    assert without == set()
