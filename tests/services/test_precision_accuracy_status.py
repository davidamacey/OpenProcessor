"""The accuracy row of ``GET .../models/status`` is read from the engine's accuracy series."""

from __future__ import annotations

import httpx
import pytest

from scripts.codegen._precision_rows import METRICS
from src.services.models import precision_accuracy as acc


def _series(
    model: str,
    metric: str,
    ratio: float,
    *,
    warning: int = 0,
    delta: float = 0.0,
    dataset: str = 'COCO-Text',
    card: str = 'NVIDIA RTX A6000',
) -> str:
    labels = (
        f'model="{model}",executor="rust",precision="fp16",metric="{metric}",'
        f'card="{card}",dataset="{dataset}"'
    )
    return (
        f'op_frame_engine_model_accuracy_ratio{{{labels}}} {ratio}\n'
        f'op_frame_engine_model_accuracy_delta_points{{{labels}}} {delta}\n'
        f'op_frame_engine_model_accuracy_warning{{{labels}}} {warning}\n'
        f'op_frame_engine_model_accuracy_info{{{labels},measured_on="2026-12-11"}} 1\n'
    )


def test_a_passing_measurement_is_shown_without_a_warning() -> None:
    rows = acc.parse_accuracy(_series('det', 'det_line_hmean', 0.9996, delta=-0.02))
    assert rows['det']['measured'] is True
    assert rows['det']['warning'] is False
    assert rows['det']['metric'] == 'det_line_hmean'
    assert rows['det']['dataset'] == 'COCO-Text'


def test_a_warning_names_the_loss_the_metric_and_the_set() -> None:
    rows = acc.parse_accuracy(_series('det', 'det_line_hmean', 0.97, warning=1, delta=-3.1))
    assert rows['det']['warning'] is True
    assert rows['det']['text'] == 'Accuracy warning: FP16 -3.1 pts line hmean vs FP32 on COCO-Text'


def test_the_worst_metric_of_a_model_is_the_one_shown() -> None:
    text = _series('det', 'det_line_hmean', 1.0) + _series(
        'det', 'det_word_hmean', 0.96, warning=1, delta=-4.0
    )
    assert acc.parse_accuracy(text)['det']['metric'] == 'det_word_hmean'


@pytest.mark.parametrize(
    ('card', 'dataset'),
    [('NVIDIA GeForce RTX 3080 Ti', 'COCO-Text'), ('NVIDIA RTX A6000', 'textocr400')],
    ids=['another-card', 'another-set'],
)
def test_one_metric_measured_twice_keeps_both_series_and_shows_the_warning(
    card: str, dataset: str
) -> None:
    # the passing series comes second: keyed without the card and the set it would replace the warning
    text = _series('det', 'det_line_hmean', 0.97, warning=1, delta=-3.1) + _series(
        'det', 'det_line_hmean', 0.999, card=card, dataset=dataset
    )
    row = acc.parse_accuracy(text)['det']
    assert row['warning'] is True
    assert row['ratio'] == 0.97
    assert row['dataset'] == 'COCO-Text'


def test_no_measurement_reads_not_measured_never_a_pass_or_a_warning() -> None:
    row = acc.parse_accuracy(_series('face', 'none', -1.0, dataset='', card=''))['face']
    assert row['measured'] is False
    assert row['warning'] is False
    assert row['text'] == 'Accuracy at FP16 not measured on this card'


def test_an_empty_exposition_has_no_rows() -> None:
    assert acc.parse_accuracy('# nothing\n') == {}


@pytest.mark.asyncio
async def test_unreadable_metrics_give_none_not_a_false_not_measured() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError('down', request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as client:
        assert await acc.read_accuracy(client) is None


@pytest.mark.asyncio
async def test_readable_metrics_are_parsed() -> None:
    body = _series('det', 'det_line_hmean', 0.9996)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text=body))
    ) as client:
        rows = await acc.read_accuracy(client)
    assert rows is not None
    assert rows['det']['measured']


def test_every_metric_the_evidence_may_hold_is_worded_for_the_page() -> None:
    assert set(METRICS) <= set(acc.METRIC_WORDS)
