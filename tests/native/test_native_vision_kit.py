"""The conformance kit and the door against the shipped engine binary, with no card.

Other apps build against the contract's fake engine; this holds the real engine to the same kit, so
that they find no difference on the day they switch. The engine is ``op-frame-engine --pipeline stub
--stub-decode``: its door, bounds, refusals and mapping are the shipped ones, its answers are made
from the pixels and say nothing about a model.
"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import grpc
import httpx
import pytest
from fixtures.certificates import self_signed_certificate
from openprocessor_vision import VisionClient, pb
from openprocessor_vision.errors import reason_of
from PIL import Image

from .engines import ROOT, build_binary, free_ports


if TYPE_CHECKING:
    from collections.abc import Callable

    from .conftest import StartEngine
    from .engines import RustEngine

pytestmark = pytest.mark.native
async_test = pytest.mark.asyncio(loop_scope='function')


@dataclass(frozen=True)
class App:
    """One entry of the clients file and how the app calls."""

    name: str
    max_class: str
    #: The ``op-queue-class`` it sends; ``None`` sends none, which the engine takes for ``bulk``.
    queue_class: str | None = None
    mounts: tuple[str, ...] = ()


APP = App('app', 'interactive', 'interactive', ('landing/open',))
#: None of them is an operator. A backfill-only client is refused unless it says it is one.
APPS = (APP, App('bulk-app', 'bulk'), App('backfill-app', 'backfill', 'backfill'))

#: The methods the engine does not serve yet, by their task. One that joins or leaves is an edit here.
NOT_SERVED = {
    'TASK_ORIENTED': 'its branch is not merged (card svc-oriented turns it on)',
    'TASK_SEGMENT': 'its kernel and branch are not built',
    'TASK_SEGMENT_PROMPT': 'it needs a second service',
    'TASK_PLATES': 'second step: it changes the round order of every photo',
    'TASK_ANALYZE_VIDEO': 'second step: it needs a rotation reader, scratch files and card memory',
}
#: The kit's checks that look at nothing but one of those methods. The other four have no check of
#: their own: ``test_a_method_the_engine_does_not_serve_refuses`` holds them.
SKIPPED_CHECKS = dict.fromkeys(
    ('V1', 'V2', 'V3', 'V4', 'V5', 'P1', 'M1', 'M2', 'M3'), 'AnalyzeVideo is not served'
)
#: And those a client without a mount gives the kit no file for.
MOUNT_CHECKS = dict.fromkeys(('K1', 'K2'), 'the client has no mount')


def _video_refused(stub: Any) -> None:
    start = pb.VideoStart(upload=pb.ClipUpload(size_bytes=1, sha256='0' * 64))
    list(stub.AnalyzeVideo(iter([pb.AnalyzeVideoRequest(start=start)]), timeout=10))


#: A call of each method of ``NOT_SERVED``.
CALLS: dict[str, Callable[[Any], None]] = {
    'TASK_ORIENTED': lambda stub: stub.Oriented(pb.OrientedRequest(), timeout=10),
    'TASK_SEGMENT': lambda stub: stub.Segment(pb.SegmentRequest(), timeout=10),
    'TASK_SEGMENT_PROMPT': lambda stub: stub.SegmentPrompt(pb.SegmentPromptRequest(), timeout=10),
    'TASK_PLATES': lambda stub: stub.Plates(pb.PlatesRequest(), timeout=10),
    'TASK_ANALYZE_VIDEO': _video_refused,
}


@dataclass
class World:
    """The files an engine is started over."""

    photo: Path
    secrets: dict[str, Path]
    env: dict[str, str]
    published: int
    video: int
    certificate: Path


def _private(path: Path, content: str | bytes) -> Path:
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    path.chmod(0o600)
    return path


#: The repository's models by name, each with the small manifest of yolors' fixtures that gives a
#: family model its class names.
_FAMILIES = {
    'yolo26_small_trt': ('tiny_detect', ['person', 'car', 'dog']),
    'yolo26_small_pose': ('tiny_pose26', ['person']),
    'yolo26_small_cls': ('tiny_cls26', ['cat', 'bus', 'tree']),
}
_FIXED = (
    'scrfd_10g_bnkps_uint8',
    'arcface_w600k_r50_uint8',
    'facemesh_v2',
    'blendshape_v2',
    'pe_image_encoder',
    'pe_crop_encoder',
    'pe_text_encoder',
    'paddleocr_det_trt_uint8',
    'paddleocr_rec_trt_uint8',
)
#: The tree ships no classifier: this is the form the exporter writes for one.
_CLASSIFIER = """name: "yolo26_small_cls"
platform: "op_native"
max_batch_size: 8
input [ { name: "images" data_type: TYPE_UINT8 dims: [ 3, 224, 224 ] } ]
output [ { name: "output0" data_type: TYPE_FP32 dims: [ 3 ] } ]
instance_group [ { count: 1 kind: KIND_GPU } ]
"""


def _repository(folder: Path) -> Path:
    """A model repository with every model a served task needs, none of them with weights."""

    def model(name: str, manifest: dict[str, Any]) -> None:
        version = folder / name / '1'
        version.mkdir(parents=True)
        config = version.parent / 'config.pbtxt'
        shipped = ROOT / 'models' / name / 'config.pbtxt'
        if shipped.is_file():
            shutil.copyfile(shipped, config)
        else:
            config.write_text(_CLASSIFIER)
        (version / 'model.json').write_text(json.dumps(manifest))

    fixtures = ROOT / 'engine' / 'crates' / 'yolors' / 'tests' / 'fixtures'
    for name, (fixture, classes) in _FAMILIES.items():
        manifest = json.loads((fixtures / fixture / 'model.json').read_text())
        model(name, manifest | {'class_names': classes, 'num_classes': len(classes)})
    for name in _FIXED:
        model(name, {'name': name})
    return folder


@pytest.fixture
def world(tmp_path: Path) -> World:
    landing = tmp_path / 'landing' / 'open'
    landing.mkdir(parents=True)
    photo = landing / 'photo.jpg'
    picture = Image.new('RGB', (640, 480), (90, 120, 150))
    picture.paste((200, 40, 40), (100, 100, 300, 300))
    picture.save(photo, quality=90)

    secret_files: dict[str, Path] = {}
    entries: list[str] = []
    for app in APPS:
        secret_files[app.name] = _private(
            tmp_path / f'{app.name}.secret', secrets.token_urlsafe(32)
        )
        entries.append(
            f'[[client]]\nname = "{app.name}"\nsecret_file = "{secret_files[app.name]}"\n'
            f'max_class = "{app.max_class}"\nmax_in_flight = 8\n'
            f'mounts = {json.dumps(app.mounts)}\noperator = false\n'
        )
    clients = _private(tmp_path / 'clients.toml', '\n'.join(entries))
    certificate, key = self_signed_certificate()
    published, video = free_ports(2)
    env = {
        'OP_FRAME_ENGINE_CLIENTS_FILE': str(clients),
        'OP_FRAME_ENGINE_MODEL_DIR': str(_repository(tmp_path / 'models')),
        'OP_FRAME_ENGINE_LANDING_ROOT': str(landing.parent),
        'OP_FRAME_ENGINE_PRELOAD': '',
        'OP_FRAME_ENGINE_PUBLISHED_PORT': str(published),
        'OP_FRAME_ENGINE_TLS_CERT_FILE': str(_private(tmp_path / 'tls.crt', certificate)),
        'OP_FRAME_ENGINE_TLS_KEY_FILE': str(_private(tmp_path / 'tls.key', key)),
        # the stub runs no video service: a port it opens here all the same is swept like the rest
        'OP_VIDEO_ENGINE_PORT': str(video),
    }
    return World(photo, secret_files, env, published, video, tmp_path / 'tls.crt')


async def _engine(start: StartEngine, world: World) -> RustEngine:
    # more places than a client has, so that the kit meets the client's limit and not the engine's
    return await start(
        extra_env=world.env, args=('--stub-decode',), max_in_flight=64, request_deadline=30.0
    )


# ----------------------------------------------------------------------------- the kit


@pytest.fixture(scope='session')
def kit() -> Path:
    return build_binary('op_vision_conformance', 'op-vision-conformance')


@async_test
@pytest.mark.parametrize('app', APPS, ids=lambda app: app.name)
async def test_the_engine_passes_the_conformance_kit(
    start: StartEngine, world: World, kit: Path, tmp_path: Path, app: App
) -> None:
    engine = await _engine(start, world)
    report = tmp_path / 'report.json'
    command = [
        str(kit), '--address', f'http://{engine.target}', '--client', app.name,
        '--secret-file', str(world.secrets[app.name]), '--image', str(world.photo),
        '--json', str(report),
    ]  # fmt: skip
    if app.queue_class:
        command += ['--queue-class', app.queue_class]
    if app.mounts:
        command += ['--key', f'{app.mounts[0]}/{world.photo.name}:{world.photo.stat().st_size}']
    done = await asyncio.to_thread(
        subprocess.run, command, capture_output=True, text=True, timeout=240, check=False
    )
    assert report.is_file(), f'the kit did not run: {done.stderr}\n{engine.output()}'
    outcomes = {r['id']: r['outcome']['status'] for r in json.loads(report.read_text())['results']}
    assert 'failed' not in outcomes.values(), done.stdout
    expected = SKIPPED_CHECKS | ({} if app.mounts else MOUNT_CHECKS)
    skipped = {check for check, status in outcomes.items() if status == 'not_served'}
    assert skipped == set(expected), done.stdout
    assert done.returncode == 0, done.stderr


@async_test
async def test_a_method_the_engine_does_not_serve_refuses(start: StartEngine, world: World) -> None:
    engine = await _engine(start, world)

    def ask() -> None:
        with VisionClient(
            engine.target, APP.name, world.secrets[APP.name], queue_class='interactive'
        ) as vision:
            answer = vision.stub.Capabilities(pb.CapabilitiesRequest(), timeout=10)
            unserved = {pb.Task.Name(task.task) for task in answer.tasks if not task.served}
            assert unserved == set(NOT_SERVED)
            assert set(CALLS) == set(NOT_SERVED)
            for task, call in CALLS.items():
                with pytest.raises(grpc.RpcError) as refused:
                    call(vision.stub)
                assert reason_of(refused.value) == 'TASK_NOT_BUILT', task

    await asyncio.to_thread(ask)


# ----------------------------------------------------------------------------- the ports


def _door_table() -> dict[str, str]:
    """Every path a port of the engine may answer and its rule, read from the door's own table."""
    source = ROOT / 'engine' / 'crates' / 'frame_engine' / 'src' / 'front' / 'door' / 'methods.rs'
    declared = re.search(
        r'const METHODS: \[\(&str, Rule\); (\d+)\] = \[(.*?)\n\];', source.read_text(), re.DOTALL
    )
    assert declared is not None, f'no table of methods in {source}'
    table = dict(re.findall(r'"(/[^"]+)",\s*Rule::(\w+)', declared.group(2)))
    assert len(table) == int(declared.group(1))
    return table


def _listening_ports(pid: int) -> set[int]:
    """The TCP ports the process listens on: its sockets (``/proc/<pid>/fd``) that the kernel's
    table shows in state LISTEN (``0A``, proc(5) ``/proc/pid/net``)."""
    sockets = set()
    for entry in Path(f'/proc/{pid}/fd').iterdir():
        try:
            link = str(entry.readlink())
        except FileNotFoundError:
            continue
        if link.startswith('socket:['):
            sockets.add(link.removeprefix('socket:[').removesuffix(']'))
    ports = set()
    for table in ('tcp', 'tcp6'):
        for line in Path(f'/proc/{pid}/net/{table}').read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == '0A' and fields[9] in sockets:
                ports.add(int(fields[1].rsplit(':', 1)[1], 16))
    return ports


def _unsigned(channel: grpc.Channel, path: str) -> grpc.StatusCode:
    """What an empty message on ``path`` with no sign-in gets. The door answers from the head of the
    call, so one unary call asks a streaming method too."""
    try:
        channel.unary_unary(path)(b'', timeout=5)
    except grpc.RpcError as refused:
        return refused.code()
    return grpc.StatusCode.OK


#: The status an unsigned call gets by the door's rule for its path; every other rule asks who calls.
_UNSIGNED = {'Open': grpc.StatusCode.OK, 'Unlisted': grpc.StatusCode.UNIMPLEMENTED}


@async_test
async def test_no_port_answers_without_a_sign_in(start: StartEngine, world: World) -> None:
    table = _door_table()
    live = [path for path, rule in table.items() if rule == 'Open']
    assert live == ['/inference.GRPCInferenceService/ServerLive']
    table['/grpc.health.v1.Health/Check'] = 'Unlisted'
    engine = await _engine(start, world)
    inner = int(engine.target.rsplit(':', 1)[1])
    metrics = urlsplit(engine.metrics_url).port
    trusted = grpc.ssl_channel_credentials(world.certificate.read_bytes())

    def sweep() -> None:
        listening = _listening_ports(engine.proc.pid)
        wrong = []
        # every port that is open, known to this test or not
        for port in sorted(listening):
            address = f'127.0.0.1:{port}'
            with (
                grpc.secure_channel(address, trusted)
                if port == world.published
                else grpc.insecure_channel(address)
            ) as channel:
                for path, rule in table.items():
                    code = _unsigned(channel, path)
                    want = _UNSIGNED.get(rule, grpc.StatusCode.UNAUTHENTICATED)
                    held = code != grpc.StatusCode.OK if port == metrics else code == want
                    if not held:
                        wrong.append(f'{port} {path}: {code.name}')
        assert not wrong, '\n'.join(wrong)
        assert listening == {inner, world.published, metrics}, (
            f'video port {world.video}, published port {world.published}'
        )
        # a secret must not cross the published port in the clear
        with grpc.insecure_channel(f'127.0.0.1:{world.published}') as channel:
            assert _unsigned(channel, live[0]) != grpc.StatusCode.OK
        # the metrics are open by design: they hold no secret
        scraped = httpx.get(engine.metrics_url, timeout=5.0)
        assert scraped.status_code == 200
        for secret_file in world.secrets.values():
            assert secret_file.read_text() not in scraped.text

    await asyncio.to_thread(sweep)
