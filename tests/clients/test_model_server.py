"""The one resolver that decides which server holds a model (``src/clients/model_server.py``)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from clients._model_repo import write_model

from src.clients import model_server as ms
from src.config.env import EnvError


ROOT = Path(__file__).resolve().parents[2]
FAMILIES_RS = ROOT / 'engine' / 'crates' / 'frame_engine' / 'src' / 'models' / 'families.rs'


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv('OP_TRITON_MODEL_REPO', str(tmp_path))
    monkeypatch.delenv(ms.NATIVE_FAMILIES_ENV, raising=False)
    ms._family_cache.clear()
    return tmp_path


def test_no_family_named_every_model_is_triton_and_nothing_is_read(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_model(repo, 'yolo26_small_trt', 'yolo26')
    monkeypatch.setattr(ms, '_read_family', lambda *_: pytest.fail('model.json was read'))
    assert ms.server_for('yolo26_small_trt') is ms.ModelServer.TRITON
    assert ms.engine_url_for('yolo26_small_trt') is None


def test_a_model_of_a_named_family_is_the_engines_whatever_its_name(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ms.NATIVE_FAMILIES_ENV, 'yolo,clip')
    write_model(repo, 'cars__det_v3', 'yolo11')
    write_model(repo, 'mobileclip2_s2_text_encoder', 'clip_text')
    write_model(repo, 'pe_image_encoder', 'pe')
    write_model(repo, 'scrfd_10g_bnkps_uint8', 'scrfd')
    assert ms.server_for('cars__det_v3') is ms.ModelServer.ENGINE
    assert ms.server_for('mobileclip2_s2_text_encoder') is ms.ModelServer.ENGINE
    assert ms.server_for('pe_image_encoder') is ms.ModelServer.TRITON
    assert ms.server_for('scrfd_10g_bnkps_uint8') is ms.ModelServer.TRITON


def test_a_model_with_no_manifest_or_an_unserved_architecture_stays_on_triton(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ms.NATIVE_FAMILIES_ENV, 'yolo,pe,clip,plate,faces,ocr')
    write_model(repo, 'plan_only', None)
    write_model(repo, 'odd', 'resnet50')
    assert ms.server_for('plan_only') is ms.ModelServer.TRITON
    assert ms.server_for('odd') is ms.ModelServer.TRITON
    assert ms.server_for('not_in_the_repository') is ms.ModelServer.TRITON


def test_the_latest_version_decides(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ms.NATIVE_FAMILIES_ENV, 'yolo')
    write_model(repo, 'det', 'resnet50', version=1)
    write_model(repo, 'det', 'yolo26', version=2)
    assert ms.server_for('det') is ms.ModelServer.ENGINE


@pytest.mark.parametrize(
    'body', ['not json', '[]', '{}', '{"architecture": ""}', '{"architecture": 3}']
)
def test_a_manifest_that_names_no_architecture_refuses_with_the_reason(
    repo: Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    monkeypatch.setenv(ms.NATIVE_FAMILIES_ENV, 'yolo')
    write_model(repo, 'broken', 'yolo26')
    (repo / 'broken' / '1' / 'model.json').write_text(body, encoding='utf-8')
    with pytest.raises(ms.ModelFamilyError, match='broken'):
        ms.server_for('broken')


def test_an_oversized_manifest_is_refused_unread(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ms.NATIVE_FAMILIES_ENV, 'yolo')
    monkeypatch.setattr(ms, 'MAX_MANIFEST_BYTES', 10)
    write_model(repo, 'big', 'yolo26')
    with pytest.raises(ms.ModelFamilyError, match='larger'):
        ms.server_for('big')


@pytest.mark.parametrize(
    ('raw', 'why'),
    [
        ('yolo,', 'empty entry'),
        ('yolo,boats', "'boats' is not a family"),
        ('yolo,yolo', 'twice'),
        (',', 'empty entry'),
    ],
)
def test_a_bad_family_list_refuses_as_the_engine_does(
    monkeypatch: pytest.MonkeyPatch, raw: str, why: str
) -> None:
    monkeypatch.setenv(ms.NATIVE_FAMILIES_ENV, raw)
    with pytest.raises(EnvError, match=why):
        ms.native_families()


def test_the_family_list_is_read_with_spaces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ms.NATIVE_FAMILIES_ENV, ' yolo , faces ')
    assert ms.native_families() == {'yolo', 'faces'}


def test_a_changed_manifest_is_followed_after_the_ttl(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ms.NATIVE_FAMILIES_ENV, 'yolo')
    clock = [1000.0]
    monkeypatch.setattr(ms.time, 'monotonic', lambda: clock[0])
    write_model(repo, 'det', 'resnet50')
    assert ms.server_for('det') is ms.ModelServer.TRITON
    write_model(repo, 'det', 'yolo26')
    assert ms.server_for('det') is ms.ModelServer.TRITON  # inside the ttl
    clock[0] += ms.FAMILY_TTL_S + 1
    assert ms.server_for('det') is ms.ModelServer.ENGINE


def test_engine_url_for_is_the_engine_only_when_every_model_is_native(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ms.NATIVE_FAMILIES_ENV, 'clip')
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', 'fe-gpu2:8001')
    write_model(repo, 'text_a', 'clip_text')
    write_model(repo, 'text_b', 'mobileclip')
    write_model(repo, 'pe_text', 'pe')
    assert ms.engine_url_for('text_a', 'text_b') == 'fe-gpu2:8001'
    assert ms.engine_url_for('pe_text') is None
    with pytest.raises(ValueError, match='different servers'):
        ms.engine_url_for('text_a', 'pe_text')


def test_the_architecture_table_is_the_engines() -> None:
    """``Family::of_architecture`` in the engine is the rule this mirrors: every architecture it names
    maps to the same family here, and the YOLO prefix is the same."""
    source = FAMILIES_RS.read_text(encoding='utf-8')
    body = source[source.index('pub fn of_architecture') :]
    body = body[: body.index('\n    }\n')]
    assert 'a if a.starts_with("yolo") => Some(Self::Yolo)' in body
    rust = {
        arch: family.lower()
        for arms, family in re.findall(r'((?:"[a-z_0-9]+"\s*\|?\s*)+)=> Some\(Self::(\w+)\)', body)
        for arch in re.findall(r'"([a-z_0-9]+)"', arms)
    }
    assert rust, 'the engine source changed shape: update this test'
    assert rust == {arch: ms.family_of_architecture(arch) for arch in rust}
    assert ms.family_of_architecture('yolo26') == 'yolo'
    assert ms.family_of_architecture('resnet50') is None
    assert set(rust.values()) <= set(ms.FAMILIES)
