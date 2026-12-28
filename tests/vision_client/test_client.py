"""What the client puts on a call, what it reads and what it refuses to do."""

from __future__ import annotations

import datetime as dt
import ipaddress
import logging
import re
import socket
import traceback
from pathlib import Path
from typing import Any

import grpc
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from openprocessor_vision import AsyncVisionClient, SecretFileError, VisionClient, pb

from ._engine import SECRET, Engine, recording_engine, secret_file


README = Path(__file__).resolve().parents[2] / 'clients' / 'python' / 'README.md'


def _entries(client: str = 'my-app', queue_class: str = 'bulk') -> dict[str, str]:
    return {'authorization': f'Bearer {SECRET}', 'op-client': client, 'op-queue-class': queue_class}


def _signed_with(seen: dict[str, str | bytes], want: dict[str, str]) -> None:
    assert {key: seen.get(key) for key in want} == want


def test_every_call_is_signed_and_has_a_deadline(engine: Engine, secret: Path) -> None:
    with VisionClient(engine.address, 'my-app', secret) as vision:
        reply = vision.stub.Detect(pb.DetectRequest())
        assert [d.class_name for d in reply.result.detections] == ['car']
        done = list(vision.stub.AnalyzeVideo(iter([pb.AnalyzeVideoRequest(end=pb.VideoEnd())])))
        assert done[-1].done.frames_answered_count == 1
    assert len(engine.calls) == 2
    for metadata, seconds_left in engine.calls:
        _signed_with(metadata, _entries())
        assert 25 < seconds_left <= 31


@pytest.mark.asyncio
async def test_every_asyncio_call_is_signed_and_has_a_deadline(
    engine: Engine, secret: Path
) -> None:
    async with AsyncVisionClient(
        engine.address, 'my-app', secret, queue_class='interactive'
    ) as vision:
        reply = await vision.stub.Detect(pb.DetectRequest())
        assert reply.result.detections[0].class_name == 'car'

        async def clip():
            yield pb.AnalyzeVideoRequest(end=pb.VideoEnd())

        events = [event async for event in vision.stub.AnalyzeVideo(clip())]
        assert events[-1].done.frames_answered_count == 1
    assert len(engine.calls) == 2
    for metadata, seconds_left in engine.calls:
        _signed_with(metadata, _entries(queue_class='interactive'))
        assert 25 < seconds_left <= 31


@pytest.mark.asyncio
async def test_a_callers_timeout_and_metadata_are_kept(engine: Engine, secret: Path) -> None:
    extra = (('x-trace', 'abc'), ('op-client', 'someone-else'))
    with VisionClient(engine.address, 'my-app', secret) as vision:
        vision.stub.Detect(pb.DetectRequest(), timeout=7, metadata=extra)
    async with AsyncVisionClient(engine.address, 'my-app', secret) as vision:
        await vision.stub.Detect(pb.DetectRequest(), timeout=7, metadata=grpc.aio.Metadata(*extra))
    assert len(engine.calls) == 2
    for metadata, seconds_left in engine.calls:
        _signed_with(metadata, _entries() | {'x-trace': 'abc'})
        assert 5 < seconds_left <= 8


def test_messages_up_to_16_mib_pass_both_ways(engine: Engine, secret: Path) -> None:
    six_mib = 6 * 1024 * 1024
    engine.reply = pb.DetectResponse(client_ref='r' * six_mib)
    image = pb.ImageSource(content=b'\0' * six_mib)
    with VisionClient(engine.address, 'my-app', secret) as vision:
        assert len(vision.stub.Detect(pb.DetectRequest(image=image)).client_ref) == six_mib
        over = pb.ImageSource(content=b'\0' * (16 * 1024 * 1024))
        with pytest.raises(grpc.RpcError) as refused:
            vision.stub.Detect(pb.DetectRequest(image=over))
    assert refused.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert len(engine.calls) == 1


def test_a_rotated_secret_behind_a_symlink_is_used_at_the_next_call(
    engine: Engine, tmp_path: Path
) -> None:
    # a Kubernetes secret volume: the file is a link into a folder that is swapped whole
    for version, secret in (('v1', SECRET), ('v2', f'{SECRET}-rotated')):
        (tmp_path / version).mkdir()
        secret_file(tmp_path / version, secret)
    (tmp_path / 'data').symlink_to('v1')
    link = tmp_path / 'secret'
    link.symlink_to('data/secret')
    with VisionClient(engine.address, 'my-app', link) as vision:
        vision.stub.Detect(pb.DetectRequest())
        (tmp_path / 'data').unlink()
        (tmp_path / 'data').symlink_to('v2')
        vision.stub.Detect(pb.DetectRequest())
    sent = [metadata['authorization'] for metadata, _ in engine.calls]
    assert sent == [f'Bearer {SECRET}', f'Bearer {SECRET}-rotated']


@pytest.mark.parametrize(
    'content',
    [
        None,
        b'',
        b' \n',
        b'two-lines-of-secret\nsecond-line-of-secret\n',
        b'bytes-that-are-not-ascii-\xff\xfe-secret',
        b'x' * 5000,
    ],
    ids=['missing', 'empty', 'blank', 'two-lines', 'not-ascii', 'too-large'],
)
def test_an_unusable_secret_file_is_named_and_never_quoted(
    tmp_path: Path, content: bytes | None
) -> None:
    path = tmp_path / 'engine-secret'
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SecretFileError) as refused:
        VisionClient('localhost:1', 'my-app', path)
    text = ''.join(traceback.format_exception(refused.value))
    assert str(path) in str(refused.value)
    assert not re.search(r'of-secret|ascii-|xxxxx', str(refused.value))
    assert not re.search(r'second-line|\\xff\\xfe|xxxxx', text)
    # no chained error that still holds the bytes
    assert refused.value.__context__ is None


def test_a_secret_that_breaks_later_fails_the_call(engine: Engine, secret: Path) -> None:
    with VisionClient(engine.address, 'my-app', secret) as vision:
        secret.unlink()
        with pytest.raises(SecretFileError):
            vision.stub.Detect(pb.DetectRequest())
    assert engine.calls == []


def test_the_secret_is_in_no_repr_and_no_log(
    engine: Engine, secret: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    engine.refusal = (grpc.StatusCode.UNAUTHENTICATED, ())
    with VisionClient(engine.address, 'my-app', secret) as vision:
        with pytest.raises(grpc.RpcError) as refused:
            vision.stub.Detect(pb.DetectRequest())
        said = f'{vision!r} {vision.__dict__!r} {refused.value!r} {refused.value} {caplog.text}'
    assert SECRET not in said
    assert "'my-app'" in repr(vision)


@pytest.mark.parametrize(
    'address',
    ['openprocessor-engine:8001', 'localhost:4620', '127.0.0.1:4620', '127.9.9.9:1', '[::1]:4620'],
)
def test_a_plain_channel_is_opened_to_this_host_and_to_compose_names(
    secret: Path, address: str
) -> None:
    with VisionClient(address, 'my-app', secret) as vision:
        assert repr(address) in repr(vision)


@pytest.mark.parametrize(
    'address',
    [
        'engine.example.com:4620',
        '192.168.1.20:4620',
        '10.0.0.5:4620',
        '0.0.0.0:4620',
        '[2001:db8::1]:4620',
        '134744072:4620',
        '0x08080808:4620',
        'engine.example.com.:4620',
    ],
)
def test_a_plain_channel_to_anything_else_is_refused(secret: Path, address: str) -> None:
    with pytest.raises(ValueError, match='ca_file'):
        VisionClient(address, 'my-app', secret)


@pytest.mark.parametrize(
    'address',
    [
        'localhost',
        'dns:///engine.example.com:4620',
        'unix:/run/engine.sock',
        'ipv4:8.8.8.8:4620',
        'user@localhost:4620',
        'localhost:4620,engine.example.com:4620',
        'localhost:0',
        'localhost:70000',
    ],
)
def test_an_address_is_a_host_and_a_port(secret: Path, address: str) -> None:
    with pytest.raises(ValueError, match='HOST:PORT'):
        VisionClient(address, 'my-app', secret)


@pytest.mark.parametrize('name', ['', 'My-App', 'a b', 'x' * 65])
def test_a_name_the_engine_cannot_hold_is_refused(secret: Path, name: str) -> None:
    with pytest.raises(ValueError, match='client name'):
        VisionClient('localhost:1', name, secret)


def test_a_queue_class_the_contract_does_not_have_is_refused(secret: Path) -> None:
    for queue_class in ('live', 'interactive', 'bulk', 'backfill'):
        VisionClient('localhost:1', 'my-app', secret, queue_class=queue_class).close()
    other: dict[str, Any] = {'queue_class': 'ingest'}
    with pytest.raises(ValueError, match='queue class'):
        VisionClient('localhost:1', 'my-app', secret, **other)


def test_a_plain_call_never_goes_through_an_http_proxy(
    engine: Engine, secret: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with socket.socket() as proxy:
        proxy.bind(('127.0.0.1', 0))
        proxy.listen()
        for name in ('no_proxy', 'NO_PROXY', 'no_grpc_proxy', 'grpc_proxy', 'https_proxy'):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv('http_proxy', f'http://127.0.0.1:{proxy.getsockname()[1]}')
        with VisionClient(engine.address, 'my-app', secret) as vision:
            vision.stub.Detect(pb.DetectRequest(), timeout=10)
        proxy.setblocking(False)
        with pytest.raises(BlockingIOError):
            proxy.accept()


def _certificate() -> tuple[bytes, bytes]:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'engine')])
    now = dt.datetime.now(dt.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    private = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return certificate.public_bytes(serialization.Encoding.PEM), private


@pytest.mark.asyncio
async def test_ca_file_turns_tls_on(tmp_path: Path, secret: Path) -> None:
    certificate, private = _certificate()
    ca_file = tmp_path / 'ca.pem'
    ca_file.write_bytes(certificate)
    engine = recording_engine().start(grpc.ssl_server_credentials([(private, certificate)]))
    try:
        with VisionClient(engine.address, 'my-app', secret, ca_file=ca_file) as vision:
            vision.stub.Detect(pb.DetectRequest(), timeout=10)
        async with AsyncVisionClient(engine.address, 'my-app', secret, ca_file=ca_file) as vision:
            await vision.stub.Detect(pb.DetectRequest(), timeout=10)
    finally:
        engine.stop()
    assert len(engine.calls) == 2


def test_an_empty_certificate_file_is_refused(tmp_path: Path, secret: Path) -> None:
    ca_file = tmp_path / 'ca.pem'
    ca_file.write_bytes(b'\n')
    with pytest.raises(ValueError, match='empty'):
        VisionClient('engine.example.com:4620', 'my-app', secret, ca_file=ca_file)


def test_the_first_call_of_the_readme_runs(
    engine: Engine, secret: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    snippet = README.read_text(encoding='utf-8').split('## First call')[1]
    code = snippet.split('```python\n')[1].split('```')[0]
    assert code.count('openprocessor-engine:8001') == 1
    assert code.count('/run/secrets/my_app') == 1
    code = code.replace('openprocessor-engine:8001', engine.address)
    code = code.replace('/run/secrets/my_app', str(secret))
    (tmp_path / 'photo.jpg').write_bytes(b'a photo')
    monkeypatch.chdir(tmp_path)
    exec(compile(code, 'README.md', 'exec'), {})
    assert capsys.readouterr().out.startswith('car 0.5')
    _signed_with(engine.calls[0][0], _entries())
