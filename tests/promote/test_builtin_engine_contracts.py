"""Every shipped Triton engine has a ready registry row with a contract that matches its config.

The rows are seeded by `db-migrate` from `src/services/training/builtin_engines.py`; the shipped
`config.pbtxt` is the source of dtype, dimensions, batch size and outputs, so a drift between the
two fails here.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

import pytest
from fixtures.job_rows import deployment_session, sql

from src.config.crop_encoder import CROP_ENCODERS
from src.config.settings import TritonModelConfig
from src.db.repos import embedding_spaces as spaces_repo
from src.domain.display_names import model_display_name
from src.schemas.models import (
    EncoderInputSpec,
    EngineInputContract,
    EngineOutputContract,
    SizeRange,
)
from src.services.embedding_spaces.catalog import availability, load_catalog
from src.services.training import builtin_engines as builtin


MODELS = Path(__file__).resolve().parents[2] / 'models'
DTYPES = {'UINT8': 'uint8', 'FP32': 'fp32', 'FP16': 'fp16', 'INT32': 'int32', 'INT64': 'int64'}


#: Shipped configs the registry carries no row for. The face landmarker pair runs on the frame engine's own
#: executor, a feature that degrades and never gates readiness (``scripts/lib/model_groups.sh``); the PE variants
#: are opt-in builds that no install group, preload or catalog row names (``tests/installer/test_pe_variants_opt_in.py``).
NOT_REGISTERED = frozenset(
    {
        'facemesh_v2',
        'blendshape_v2',
        'pe_crop_encoder_168',
        'pe_crop_encoder_112',
        'pe_b16_crop_encoder',
        'pe_b16_text_encoder',
        'pe_s16_crop_encoder',
        'pe_t16_crop_encoder',
    }
)


def shipped_engines() -> list[str]:
    """Models whose config.pbtxt names a platform (TensorRT or ONNX), less the ones the registry does not carry;
    the python-backend models run no engine of their own."""
    return sorted(
        d.name
        for d in MODELS.iterdir()
        if d.name not in NOT_REGISTERED
        and (d / 'config.pbtxt').is_file()
        and re.search(r'^platform:', (d / 'config.pbtxt').read_text(), re.MULTILINE)
    )


def tensors(name: str) -> tuple[list[tuple[str, list[int]]], list[tuple[str, list[int]]]]:
    """(dtype, dims) of every input and output of a config.pbtxt, comments removed."""
    text = re.sub(r'#.*', '', (MODELS / name / 'config.pbtxt').read_text())
    _, _, rest = text.partition('input')
    inputs_text, _, outputs_text = rest.partition('output')
    pattern = re.compile(r'data_type:\s*TYPE_(\w+)\s*dims:\s*\[([^\]]*)\]')

    def parse(chunk: str) -> list[tuple[str, list[int]]]:
        return [
            (DTYPES[m.group(1)], [int(d) for d in m.group(2).split(',') if d.strip()])
            for m in pattern.finditer(chunk)
        ]

    return parse(inputs_text), parse(
        outputs_text.split('dynamic_batching')[0].split('instance_group')[0]
    )


def test_every_model_left_out_of_the_registry_is_still_shipped() -> None:
    assert all((MODELS / name / 'config.pbtxt').is_file() for name in NOT_REGISTERED)


def test_the_seed_covers_exactly_the_shipped_engines() -> None:
    assert sorted(s.name for s in builtin.SHIPPED) == shipped_engines()


@pytest.mark.parametrize('shipped', builtin.SHIPPED, ids=lambda s: s.name)
def test_a_contract_agrees_with_the_shipped_config(shipped: builtin.Shipped) -> None:
    inputs, outputs = tensors(shipped.name)
    [(dtype, dims)] = inputs
    contract = shipped.input_contract
    if isinstance(contract, EngineInputContract):
        assert contract.dtype == dtype
        assert len(dims) == 3  # C, H, W without the batch dimension
        assert dims[0] == 3
        for declared, wanted in zip(dims[1:], contract.size, strict=True):
            if isinstance(wanted, SizeRange):
                assert declared == -1
            else:
                assert declared == wanted
    else:
        assert (dtype, dims[0] if dims else None) == (
            contract.dtype,
            contract.length if contract.length is not None else -1,
        )
    assert [
        (d, s)
        for d, s in zip(shipped.output_contract.dtypes, shipped.output_contract.shapes, strict=True)
    ] == outputs
    assert builtin.read_pbtxt(MODELS, shipped.name).max_batch >= 1


@pytest.mark.db
def test_every_shipped_engine_has_a_ready_row_with_a_valid_contract(pg) -> None:
    with deployment_session(pg.engine('app')) as session:
        inserted = builtin.seed_builtin_engines(session)
    assert sorted(inserted) == shipped_engines()

    rows = sql(
        pg,
        'SELECT e.triton_model_name, e.status, e.input_contract, e.output_contract, e.max_batch, '
        'm.origin, m.project_id FROM model_engines e JOIN models m ON m.id = e.model_id '
        "WHERE m.origin = 'builtin' ORDER BY 1",
    )
    assert [r[0] for r in rows] == shipped_engines()
    for _name, status, input_contract, output_contract, max_batch, origin, project in rows:
        assert (status, origin, project) == ('ready', 'builtin', None)
        assert max_batch >= 1
        EngineOutputContract.model_validate(output_contract)
        if input_contract.get('kind') == 'tokens':
            builtin.TokenInputContract.model_validate(input_contract)
        else:
            EngineInputContract.model_validate(input_contract)


@pytest.mark.db
def test_seeding_twice_inserts_nothing_and_keeps_a_measured_figure(pg) -> None:
    with deployment_session(pg.engine('app')) as session:
        builtin.seed_builtin_engines(session)
    sql(
        pg,
        "UPDATE model_engines SET device_mib_measured = 4321 WHERE triton_model_name = 'pe_image_encoder'",
    )
    with deployment_session(pg.engine('app')) as session:
        assert builtin.seed_builtin_engines(session) == []
    assert sql(
        pg,
        "SELECT device_mib_measured FROM model_engines WHERE triton_model_name = 'pe_image_encoder'",
    ) == [(4321,)]


@pytest.mark.db
def test_the_catalogued_encoders_are_available_with_the_seeded_engines(pg) -> None:
    """One crop engine exists per deployment, built at ``PE_CROP_SIZE``; its seeded contract is
    that size, so only the catalog row of that size is available. The row of the other size is
    refused, which keeps a project of that space from being given vectors of this engine."""
    with deployment_session(pg.engine('app')) as session:
        builtin.seed_builtin_engines(session)
    with deployment_session(pg.engine('app')) as session:
        ready = spaces_repo.ready_engine_contracts(session)
    served_crop_row = CROP_ENCODERS[TritonModelConfig.PE_CROP_SIZE][0]
    other_crop_rows = {key for key, _ in CROP_ENCODERS.values()} - {served_crop_row}
    for entry in load_catalog():
        if entry.status == 'retired':  # a retired version's contract is no longer served
            continue
        wanted = EncoderInputSpec.model_validate(entry.input_spec).image
        assert entry.triton_image_model is not None
        engine = EngineInputContract.model_validate(ready[entry.triton_image_model])
        state = availability(cast('Any', entry), ready)
        if entry.model_key in other_crop_rows:
            assert wanted != engine, (
                f'{entry.model_key} is of another size than the seeded {entry.triton_image_model}'
                f' ({engine.size}); the seeded contract must be the configured size only'
            )
            assert not state.available, entry.model_key
            assert state.reason == (
                f'The installed engine for {model_display_name(entry.triton_image_model)} was built '
                'for a different image input than this model expects. Rebuild the engine to use it.'
            ), entry.model_key
        else:
            assert wanted == engine, (
                f'{entry.model_key}: catalog image contract {wanted} differs from the seeded '
                f'{entry.triton_image_model} contract {engine}'
            )
            assert state.available is True, entry.model_key


@pytest.mark.db
def test_a_model_not_yet_in_the_repository_is_seeded_on_a_later_run(pg, tmp_path) -> None:
    """A control-plane-only install has no config yet: migrate passes, the next run seeds it."""
    sql(pg, "DELETE FROM model_engines WHERE build_stamp = 'shipped'")  # the module shares one db
    sql(pg, "DELETE FROM models WHERE origin = 'builtin'")
    repo = tmp_path / 'models'
    for name in shipped_engines()[1:]:
        (repo / name).mkdir(parents=True)
        for f in ('config.pbtxt', 'labels.txt'):
            if (MODELS / name / f).is_file():
                (repo / name / f).write_text((MODELS / name / f).read_text())
    with deployment_session(pg.engine('app')) as session:
        assert sorted(builtin.seed_builtin_engines(session, repo)) == shipped_engines()[1:]
    first = shipped_engines()[0]
    (repo / first).mkdir()
    (repo / first / 'config.pbtxt').write_text((MODELS / first / 'config.pbtxt').read_text())
    with deployment_session(pg.engine('app')) as session:
        assert builtin.seed_builtin_engines(session, repo) == [first]
