"""The card the frame engine serves from, on a host with several: the host calls it 2, every container calls its
own card 0. Both screens name the card the engine reports, never a ``gpu_devices`` row picked by a number."""

from __future__ import annotations

import http.server
import threading
from typing import TYPE_CHECKING

import pytest
from clients._engine_server import Engine, Running
from fixtures.job_rows import sql

from src.services import system_capabilities
from src.services.models import model_catalog


if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = pytest.mark.db

_GIB = 1024**3
_EXPOSITION = (
    '# HELP op_frame_engine_card_memory_bytes Installed memory of the card.\n'
    '# TYPE op_frame_engine_card_memory_bytes gauge\n'
    'op_frame_engine_card_memory_bytes{uuid="GPU-c",name="Card two",compute_capability="8.6"} '
    f'{48 * _GIB}\n'
    '# TYPE op_frame_engine_ledger_bytes gauge\n'
    f'op_frame_engine_ledger_bytes{{kind="weights"}} {2 * _GIB}\n'
)


@pytest.fixture
def engine_on_host_card_two(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    class Metrics(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(_EXPOSITION.encode())

        def log_message(self, format: str, *args: object) -> None:
            """Quiet."""

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Metrics)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    front = Running(Engine({}))
    monkeypatch.setenv('FRAME_ENGINE_GPU_ID', '2')
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', front.url)
    monkeypatch.setenv('OP_FRAME_ENGINE_METRICS_PORT', str(server.server_address[1]))
    yield
    front.stop()
    server.shutdown()
    server.server_close()


def _worker_reports(pg, *, uuid: str, host: str, name: str, index: int = 0) -> None:
    sql(
        pg,
        'INSERT INTO gpu_devices (gpu_uuid, host, nvml_index, name, compute_capability, '
        'memory_total_mib, hw_jpeg_decoder, driver_version, cuda_version) '
        "VALUES (%s, %s, %s, %s, '8.6', 12288, false, '580', '13.0')",
        uuid,
        host,
        index,
        name,
    )


@pytest.fixture
def other_cards(pg, job_env) -> None:
    """Two workers on other cards: one sees its card as 0, one sees three and calls another card 2."""
    sql(pg, 'DELETE FROM gpu_reservations')
    sql(pg, 'DELETE FROM gpu_devices')
    _worker_reports(pg, uuid='GPU-a', host='media-worker', name='Card zero')
    _worker_reports(pg, uuid='GPU-b', host='trainer', name='Card one', index=2)


@pytest.mark.asyncio
async def test_the_models_screen_names_the_engines_own_card(
    other_cards: None, engine_on_host_card_two: None
) -> None:
    card = (await model_catalog.catalog()).card
    assert (card.name, card.total_mib, card.engine_mib) == ('Card two', 48 * 1024, 2 * 1024)


@pytest.mark.asyncio
async def test_the_capabilities_name_the_engines_own_card(
    other_cards: None, engine_on_host_card_two: None
) -> None:
    gpu = (await system_capabilities.system_capabilities()).gpu
    assert gpu is not None
    assert (gpu.name, gpu.memory_mib, gpu.compute_capability) == ('Card two', 48 * 1024, '8.6')
