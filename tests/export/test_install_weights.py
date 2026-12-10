"""``export/install_weights.py``: every default model is the publisher's file, checked against its pin and
converted on the machine; a second run does nothing; a model that cannot be had leaves the install working.

No network, no GPU, no real converter: the download and the converter are replaced; the pair a fake converter
writes is a tiny real one (``weights.common``), so the install's own checks run on real files.
"""

from __future__ import annotations

import hashlib
import importlib
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'export'))

iw = importlib.import_module('install_weights')
ms = importlib.import_module('model_sources')
sf = importlib.import_module('source_fetch')
common = importlib.import_module('weights.common')
reference = importlib.import_module('weights.reference')

BYTES = b'the publisher checkpoint' * 100
SHA = hashlib.sha256(BYTES).hexdigest()
SOURCE = sf.SourceFile('tiny.pt', ('https://publisher.test/tiny.pt',), SHA)


def _command(paths: dict[str, Path], out: Path, name: str) -> list[str]:
    return ['weights.tiny', 'convert', str(next(iter(paths.values()))), str(out), name]


RECIPE = ms.Recipe(('tiny', 'tiny_uint8'), (SOURCE,), _command)


def _write_pair(out: Path, name: str, source_sha: str, *, verified: bool = True) -> None:
    tensors = {'w': np.arange(6, dtype=np.float32).reshape(2, 3)}
    spec = common.ModelSpec(
        name=name,
        version=1,
        architecture='mlp',
        scale='n',
        input_shape=(1, 3),
        class_names=('a', 'b'),
        num_classes=2,
        tensor_shapes={'w': (2, 3)},
        task='detect',
    )
    common.write_model(
        out,
        tensors,
        spec,
        common.SourceEntry(name='tiny.pt', url='https://publisher.test/tiny.pt', sha256=source_sha),
        common.ConverterEntry(name='tiny', version='1'),
    )
    if verified:
        errors = reference.compare_modules({'m': tensors['w']}, {'m': tensors['w']})
        outputs = reference.compare_final_outputs(
            {'i1': tensors['w'], 'i2': tensors['w']}, {'i1': tensors['w'], 'i2': tensors['w']}
        )
        common.verify_model(out, spec, module_errors=errors, output_errors=outputs)


class Fakes:
    """A fake download and a fake converter that count their calls."""

    def __init__(self, *, verified: bool = True, fail: str | None = None, sha: str = SHA) -> None:
        self.fetched: list[str] = []
        self.converted: list[list[str]] = []
        self.verified, self.fail, self.sha = verified, fail, sha

    def fetch(self, source, folder: Path) -> Path:
        self.fetched.append(source.name)
        if self.fail == 'download':
            raise sf.SourceError(
                f'{source.name}: SHA-256 {"0" * 64} is not the pinned {source.sha256}'
            )
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / source.name
        path.write_bytes(BYTES)
        return path

    def run(self, argv: list[str]) -> tuple[int, str]:
        self.converted.append(argv)
        if self.fail == 'convert':
            return 1, 'FAILED: structure: tensor w has shape (3, 2)'
        out, name = Path(argv[3]), argv[4]
        out.mkdir(parents=True, exist_ok=True)
        _write_pair(out, name, self.sha, verified=self.verified)
        return 0, f'{name}: verified'


def _install(tmp_path: Path, fakes: Fakes, models: list[str], recipe=RECIPE):
    return iw.install_recipe(
        recipe,
        models,
        tmp_path / 'models',
        tmp_path / 'sources',
        run=fakes.run,
        fetch=fakes.fetch,
    )


def test_a_model_is_downloaded_converted_and_placed_under_its_name(tmp_path: Path) -> None:
    fakes = Fakes()
    assert _install(tmp_path, fakes, ['tiny']) == {'tiny': 'installed'}
    folder = tmp_path / 'models' / 'tiny' / '1'
    assert sorted(p.name for p in folder.iterdir()) == ['model.json', 'model.safetensors']
    assert common.require_loadable(folder).name == 'tiny'
    assert common.load_manifest(folder).source.sha256 == SHA
    assert [p.name for p in (tmp_path / 'models').iterdir()] == ['tiny']  # no scratch left behind


def test_a_second_run_downloads_and_converts_nothing(tmp_path: Path) -> None:
    first = Fakes()
    _install(tmp_path, first, ['tiny'])
    second = Fakes()
    assert _install(tmp_path, second, ['tiny']) == {'tiny': 'kept'}
    assert second.fetched == []
    assert second.converted == []


def test_models_that_share_a_conversion_convert_once_and_each_keeps_its_own_name(
    tmp_path: Path,
) -> None:
    fakes = Fakes()
    done = _install(tmp_path, fakes, ['tiny', 'tiny_uint8'])
    assert done == {'tiny': 'installed', 'tiny_uint8': 'installed'}
    assert len(fakes.converted) == 1
    for name in ('tiny', 'tiny_uint8'):
        folder = tmp_path / 'models' / name / '1'
        assert common.require_loadable(folder).name == name


def test_only_the_models_asked_for_are_written(tmp_path: Path) -> None:
    fakes = Fakes()
    _install(tmp_path, fakes, ['tiny_uint8'])
    assert [p.name for p in (tmp_path / 'models').iterdir()] == ['tiny_uint8']


def test_a_pair_converted_from_another_file_is_converted_again(tmp_path: Path) -> None:
    older = tmp_path / 'models' / 'tiny' / '1'  # an older install, converted from another file
    older.mkdir(parents=True)
    _write_pair(older, 'tiny', 'b' * 64)
    fresh = Fakes()
    # the older pair records another source digest, so it is not the pinned model: replaced
    assert _install(tmp_path, fresh, ['tiny']) == {'tiny': 'installed'}
    assert len(fresh.converted) == 1


def test_a_download_that_is_not_the_pinned_file_fails_that_model_and_keeps_nothing(
    tmp_path: Path,
) -> None:
    with pytest.raises(iw.InstallError, match=r'tiny: download failed: .*is not the pinned'):
        _install(tmp_path, Fakes(fail='download'), ['tiny'])
    assert not (tmp_path / 'models' / 'tiny').exists()


def test_a_converter_that_refuses_leaves_no_pair_and_no_scratch(tmp_path: Path) -> None:
    with pytest.raises(iw.InstallError, match=r'tiny: convert failed: FAILED: structure'):
        _install(tmp_path, Fakes(fail='convert'), ['tiny'])
    assert list((tmp_path / 'models').iterdir()) == []


def test_a_pair_that_did_not_pass_verification_is_not_placed(tmp_path: Path) -> None:
    with pytest.raises(iw.InstallError, match='tiny: verify failed'):
        _install(tmp_path, Fakes(verified=False), ['tiny'])
    assert list((tmp_path / 'models').iterdir()) == []


def test_a_pair_that_records_another_source_than_the_one_given_is_refused(tmp_path: Path) -> None:
    with pytest.raises(iw.InstallError, match='records the source'):
        _install(tmp_path, Fakes(sha='c' * 64), ['tiny'])
    assert list((tmp_path / 'models').iterdir()) == []


def test_the_converter_command_is_built_from_the_recipe(tmp_path: Path) -> None:
    fakes = Fakes()
    _install(tmp_path, fakes, ['tiny'])
    argv = fakes.converted[0]
    assert argv[:2] == ['weights.tiny', 'convert']
    assert argv[2] == str(tmp_path / 'sources' / 'tiny.pt')
    assert argv[4] == 'tiny'


# ---------------------------------------------------------------------------------- the whole command


def _main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fakes: Fakes, models: list[str]) -> int:
    monkeypatch.setattr(iw, 'convert_in_subprocess', fakes.run)
    monkeypatch.setattr(sf, 'fetch', fakes.fetch)
    monkeypatch.setattr(ms, 'RECIPES', (RECIPE, *ms.RECIPES))
    return iw.main(
        [*models, '--models-dir', str(tmp_path / 'models'), '--source-dir', str(tmp_path / 'src')]
    )


def test_one_failing_model_does_not_stop_the_others_and_the_exit_is_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    other = ms.Recipe(
        ('other',), (sf.SourceFile('other.pt', ('https://p.test/o',), SHA),), _command
    )
    monkeypatch.setattr(ms, 'RECIPES', (RECIPE, other))
    fakes = Fakes()
    real_run = fakes.run

    def run(argv: list[str]) -> tuple[int, str]:
        return (1, 'FAILED: no') if argv[4] == 'tiny' else real_run(argv)

    monkeypatch.setattr(iw, 'convert_in_subprocess', run)
    monkeypatch.setattr(sf, 'fetch', fakes.fetch)
    code = iw.main(
        ['tiny', 'other', '--models-dir', str(tmp_path / 'm'), '--source-dir', str(tmp_path / 's')]
    )
    out = capsys.readouterr()
    assert code == 1
    assert 'other: installed' in out.out
    assert 'ERROR: tiny: convert failed' in out.err


def test_a_name_no_recipe_converts_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _main(tmp_path, monkeypatch, Fakes(), ['not_a_model']) == 1
    assert 'no recipe converts a model of this name' in capsys.readouterr().err


# ------------------------------------------------------------------------------ the plate detector


def _detector_recipe() -> object:
    recipe = ms.recipe_of('identity_text_detector')
    return ms.Recipe(recipe.models, (), _command, supplied=recipe.supplied)


def test_without_a_supplied_detector_the_model_is_unavailable_with_a_clear_message(
    tmp_path: Path,
) -> None:
    with pytest.raises(iw.UnavailableError, match=r'model unavailable.*identity_text_detector.pt'):
        _install(tmp_path, Fakes(), ['identity_text_detector'], _detector_recipe())
    assert not (tmp_path / 'models').exists() or list((tmp_path / 'models').iterdir()) == []


def test_a_missing_detector_leaves_the_rest_of_the_install_working_and_exits_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ms, 'RECIPES', (RECIPE, ms.recipe_of('identity_text_detector')))
    fakes = Fakes()
    monkeypatch.setattr(iw, 'convert_in_subprocess', fakes.run)
    monkeypatch.setattr(sf, 'fetch', fakes.fetch)
    code = iw.main(
        [
            'tiny',
            'identity_text_detector',
            '--models-dir',
            str(tmp_path / 'm'),
            '--source-dir',
            str(tmp_path / 's'),
        ]
    )
    out = capsys.readouterr()
    assert code == 3
    assert 'tiny: installed' in out.out
    assert 'model unavailable' in out.err
    assert common.require_loadable(tmp_path / 'm' / 'tiny' / '1')


def _supplied(tmp_path: Path, content: bytes = b'my detector') -> Path:
    path = tmp_path / 'sources' / 'identity_text_detector' / 'identity_text_detector.pt'
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    return path


def _class_labels(tmp_path: Path, text: str = 'target\n') -> None:
    labels = tmp_path / 'models' / 'identity_text_detector' / 'labels.txt'
    labels.parent.mkdir(parents=True)
    labels.write_text(text)


def _one_class_run(classes: tuple[str, ...]) -> Callable[[list[str]], tuple[int, str]]:
    def run(argv: list[str]) -> tuple[int, str]:
        out, name = Path(argv[3]), argv[4]
        out.mkdir(parents=True)
        sha = hashlib.sha256(Path(argv[2]).read_bytes()).hexdigest()
        _write_pair(out, name, sha)
        manifest = common.load_manifest(out)
        common.store_manifest(
            out, manifest.model_copy(update={'class_names': list(classes), 'num_classes': 2})
        )
        return 0, ''

    return run


def test_a_supplied_detector_of_the_wrong_class_is_refused_and_not_placed(tmp_path: Path) -> None:
    _supplied(tmp_path)
    _class_labels(tmp_path)
    with pytest.raises(iw.InstallError, match='identity_text_detector: verify failed'):
        iw.install_recipe(
            _detector_recipe(),
            ['identity_text_detector'],
            tmp_path / 'models',
            tmp_path / 'sources',
            run=_one_class_run(('car', 'truck')),
            fetch=Fakes().fetch,
        )
    assert not (tmp_path / 'models' / 'identity_text_detector' / '1').exists()


def test_a_supplied_detector_that_matches_the_engine_config_is_installed_then_kept(
    tmp_path: Path,
) -> None:
    _supplied(tmp_path)
    _class_labels(tmp_path, 'a\nb\n')  # the fixture pair has two classes
    run = _one_class_run(('a', 'b'))
    args = (
        _detector_recipe(),
        ['identity_text_detector'],
        tmp_path / 'models',
        tmp_path / 'sources',
    )
    assert iw.install_recipe(*args, run=run, fetch=Fakes().fetch) == {
        'identity_text_detector': 'installed'
    }
    again = Fakes()
    assert iw.install_recipe(*args, run=again.run, fetch=again.fetch) == {
        'identity_text_detector': 'kept'
    }
    assert again.converted == []


def test_an_installed_detector_is_kept_when_the_supplied_file_is_gone(tmp_path: Path) -> None:
    source = _supplied(tmp_path)
    _class_labels(tmp_path, 'a\nb\n')
    args = (
        _detector_recipe(),
        ['identity_text_detector'],
        tmp_path / 'models',
        tmp_path / 'sources',
    )
    iw.install_recipe(*args, run=_one_class_run(('a', 'b')), fetch=Fakes().fetch)
    source.unlink()
    assert iw.install_recipe(*args, run=Fakes().run, fetch=Fakes().fetch) == {
        'identity_text_detector': 'kept'
    }


# ----------------------------------------------------------------------------------- the real table


def _group_models() -> list[str]:
    script = (
        f'source {ROOT}/scripts/lib/model_groups.sh; '
        'for g in "${MODEL_SETUP_ALL_GROUPS[@]}"; do model_setup_group_models "$g"; done'
    )
    done = subprocess.run(
        ['bash', '-c', script], capture_output=True, text=True, check=True, timeout=30
    )
    return done.stdout.split()


def test_every_model_the_installer_groups_name_has_a_recipe() -> None:
    models = _group_models()
    assert models
    for model in models:
        assert ms.recipe_of(model) is not None, model


def test_no_recipe_reads_a_file_the_project_publishes() -> None:
    for recipe in ms.RECIPES:
        for source in recipe.sources:
            for url in source.urls:
                assert url.startswith('https://'), url
                assert 'OpenProcessor' not in url, url
            assert re.fullmatch(r'[0-9a-f]{64}', source.sha256), source.name


def test_one_file_name_is_one_file_in_every_recipe() -> None:
    seen: dict[str, str] = {}
    for recipe in ms.RECIPES:
        for source in recipe.sources:
            assert seen.setdefault(source.name, source.sha256) == source.sha256, source.name


def test_every_recipe_builds_a_converter_command_for_its_first_model(tmp_path: Path) -> None:
    for recipe in ms.RECIPES:
        paths = {s.name: tmp_path / s.name for s in recipe.sources} or {
            recipe.supplied[0]: tmp_path / recipe.supplied[0]
        }
        argv = recipe.command(paths, tmp_path / 'out', recipe.models[0])
        assert re.fullmatch(r'weights\.[a-z_0-9]+', argv[0]), argv
        assert argv[1] == 'convert'
        assert argv[argv.index('--name') + 1] == recipe.models[0]
        assert argv[argv.index('--out') + 1] == str(tmp_path / 'out')
        assert str(next(iter(paths.values()))) in argv


def test_the_mobileclip_source_is_apples_own_checkpoint_not_the_openclip_repackaging() -> None:
    source = ms.recipe_of('mobileclip2_s2_image_encoder').sources[0]
    assert source.name == 'mobileclip2_s2.pt'
    assert 'huggingface.co/apple/MobileCLIP2-S2/resolve/' in source.urls[0]
    assert 'OpenCLIP' not in source.urls[0]


def test_the_plate_detector_is_the_only_recipe_without_a_public_source() -> None:
    assert [r.models for r in ms.RECIPES if not r.sources] == [('identity_text_detector',)]


def test_sources_only_downloads_the_publishers_files_and_converts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The video export reads the publishers' YOLO and SCRFD files from the source folder itself."""
    fakes = Fakes()
    monkeypatch.setattr(iw, 'convert_in_subprocess', fakes.run)
    monkeypatch.setattr(sf, 'fetch', fakes.fetch)
    monkeypatch.setattr(ms, 'RECIPES', (RECIPE, *ms.RECIPES))
    code = iw.main(
        [
            'tiny',
            '--sources-only',
            '--models-dir',
            str(tmp_path / 'm'),
            '--source-dir',
            str(tmp_path / 's'),
        ]
    )
    assert code == 0
    assert fakes.fetched == ['tiny.pt']
    assert fakes.converted == []
    assert 'tiny: fetched' in capsys.readouterr().out
    assert not (tmp_path / 'm').exists()


def test_sources_only_with_all_fetches_every_public_file_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched: list[str] = []

    def fetch(source, folder: Path) -> Path:
        fetched.append(source.name)
        return folder / source.name

    monkeypatch.setattr(sf, 'fetch', fetch)
    code = iw.main(['--all', '--sources-only', '--source-dir', str(tmp_path)])
    assert code == 0
    public = {s.name for r in ms.RECIPES for s in r.sources}
    assert set(fetched) == public
    assert len(fetched) == len(set(fetched)), 'a file two recipes share is fetched once'
    assert 'mobileclip2_s2.pt' in fetched
    assert 'identity_text_detector.pt' not in fetched


def test_a_model_list_or_all_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        iw.main(['--models-dir', 'x'])
    assert 'name a model or use --all' in capsys.readouterr().err
