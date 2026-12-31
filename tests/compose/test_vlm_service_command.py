"""Pin the vlm service: opt-in profile, pinned image and the catalog-driven command."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from compose._helpers import REPO_ROOT, _services


if TYPE_CHECKING:
    from pathlib import Path


def test_vlm_service_is_opt_in_with_a_pinned_image() -> None:
    """G-10: the in-compose VLM must not start on a bare `docker compose
    up` (profiles: [vlm]) and must not float on `:latest` (an untested
    vLLM bump can silently change chat-template/tool-call-parser
    behavior)."""
    services = _services()
    assert 'vlm' in services, 'expected an optional `vlm` service in docker-compose.yml'
    vlm = services['vlm']
    assert 'vlm' in (vlm.get('profiles') or []), 'vlm service must carry profiles: [vlm]'
    image = str(vlm.get('image', ''))
    assert ':latest' not in image, f'vlm service image must be pinned, not :latest: {image!r}'


def test_vlm_image_pinned_by_digest() -> None:
    image = str(_services()['vlm']['image'])
    assert '@sha256:' in image, image


COMPOSE = REPO_ROOT / 'docker-compose.yml'
SERVER = 'python3 -m vllm.entrypoints.openai.api_server'

#: The argv the vlm service ran before it became catalog-driven, with
#: --max-model-len raised from 8192 to 16384 (an 8-image combined batch plus its
#: 6144 output tokens does not fit in 8192 -- found live).
ORIGINAL_VLM_ARGV = [
    '--model=google/gemma-4-E4B-it',
    '--revision=4ecc2ba63bcac23ba4a767fc87025b1450f84c9c',
    '--served-model-name=gemma-4-e4b',
    '--dtype=bfloat16',
    '--max-model-len=16384',
    '--gpu-memory-utilization=0.4',
    '--limit-mm-per-prompt={"image":8,"audio":0}',
    '--chat-template=/vllm-workspace/examples/tool_chat_template_gemma4.jinja',
    '--reasoning-parser=gemma4',
    '--enable-prefix-caching',
]

# The innermost braced reference: its operand holds no `$`, so nested references resolve from the inside out.
_VAR = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)(?:(:?[-+])([^${}]*))?\}')


def _interpolate(text: str, env: dict[str, str]) -> str:
    """Docker Compose's ``${VAR}``, ``${VAR:-d}`` (unset OR empty -> d), ``${VAR-d}`` (only unset -> d),
    ``${VAR:+r}`` (set and not empty -> r), ``${VAR+r}`` (set -> r), nested ones included
    (https://docs.docker.com/reference/compose-file/interpolation/)."""

    def sub(match: re.Match[str]) -> str:
        name, op, operand = match.group(1), match.group(2), match.group(3) or ''
        value = env.get(name)
        present = bool(value) if op and op.startswith(':') else value is not None
        if op and op.endswith('+'):
            return operand if present else ''
        if op:
            return (value or '') if present else operand
        return value or ''

    count = 1
    while count:
        text, count = _VAR.subn(sub, text)
    return text


def _vlm_service() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE.read_text())['services']['vlm']


def _container_env(overrides: dict[str, str]) -> dict[str, str]:
    """The environment the vlm container sees, from its ``environment:``
    list with ``overrides`` playing the role of the shell / ``.env``."""
    env: dict[str, str] = {}
    for item in _vlm_service()['environment']:
        key, _, value = item.partition('=')
        env[key] = _interpolate(value, overrides)
    return env


def _evaluate(overrides: dict[str, str] | None = None) -> list[str]:
    service = _vlm_service()
    assert service['entrypoint'] == ['/bin/sh', '-c']
    (script,) = service['command']
    assert SERVER in script
    # compose turns `$$` into a literal `$`; the container's sh then expands it
    script = script.replace('$$', '$')
    script = script.replace(f'exec {SERVER}', "printf '%s\\n'")
    result = subprocess.run(
        ['/bin/sh', '-c', script],
        check=True,
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin', **_container_env(overrides or {})},
    )
    return result.stdout.splitlines()


def test_the_defaults_are_exactly_the_original_vlm_command() -> None:
    assert _evaluate() == ORIGINAL_VLM_ARGV


def test_the_service_execs_the_server_so_it_receives_signals() -> None:
    (script,) = _vlm_service()['command']
    assert script.lstrip().startswith(f'exec {SERVER}')


@pytest.mark.parametrize(
    ('override', 'flag'),
    [
        ({'VLM_REASONING_PARSER': ''}, '--reasoning-parser'),
        ({'VLM_CHAT_TEMPLATE': ''}, '--chat-template'),
    ],
)
def test_a_set_but_empty_value_drops_that_flag(override: dict[str, str], flag: str) -> None:
    argv = _evaluate(override)
    assert not [a for a in argv if a.startswith(flag)]
    assert len(argv) == len(ORIGINAL_VLM_ARGV) - 1


def test_an_unset_value_keeps_the_gemma_defaults_but_an_empty_one_is_not_a_default() -> None:
    """``${VAR-default}`` (not ``:-``): the CLI writes an empty value for a
    catalog model that needs no parser, and that must not fall back."""
    assert '--reasoning-parser=gemma4' in _evaluate()
    assert '--reasoning-parser=gemma4' not in _evaluate({'VLM_REASONING_PARSER': ''})


def test_a_catalog_models_own_values_replace_the_defaults() -> None:
    argv = _evaluate(
        {
            'VLM_MODEL': 'Qwen/Qwen3-VL-4B-Instruct',
            'VLM_REVISION': 'ebb281ec70b05090aa6165b016eac8ec08e71b17',
            'VLM_SERVED_MODEL_NAME': 'local-vlm',
            'VLM_MAX_MODEL_LEN': '16384',
            'VLM_GPU_MEMORY_UTILIZATION': '0.55',
            'VLM_LIMIT_MM_IMAGES': '4',
            'VLM_REASONING_PARSER': '',
            'VLM_CHAT_TEMPLATE': '',
        }
    )
    assert argv == [
        '--model=Qwen/Qwen3-VL-4B-Instruct',
        '--revision=ebb281ec70b05090aa6165b016eac8ec08e71b17',
        '--served-model-name=local-vlm',
        '--dtype=bfloat16',
        '--max-model-len=16384',
        '--gpu-memory-utilization=0.55',
        '--limit-mm-per-prompt={"image":4,"audio":0}',
        '--enable-prefix-caching',
    ]


def test_the_served_model_is_always_a_pinned_commit() -> None:
    """vLLM's ``--revision`` is a branch, a tag or a commit id
    (https://docs.vllm.ai/en/stable/configuration/engine_args.html); the tokenizer follows it. The
    command always passes one, and the default is the catalog default's 40-hex commit."""
    (script,) = _vlm_service()['command']
    assert '--revision="$${VLM_REVISION}"' in script
    (rev,) = [a for a in _evaluate() if a.startswith('--revision=')]
    assert re.fullmatch(r'--revision=[0-9a-f]{40}', rev)


def test_extra_args_are_appended_and_split_on_whitespace() -> None:
    argv = _evaluate({'VLM_EXTRA_ARGS': '--quantization fp8 --enforce-eager'})
    assert argv[-3:] == ['--quantization', 'fp8', '--enforce-eager']
    assert argv[: len(ORIGINAL_VLM_ARGV)] == ORIGINAL_VLM_ARGV


def test_a_value_with_spaces_or_shell_syntax_stays_one_argument() -> None:
    argv = _evaluate({'VLM_MODEL': 'org/model with space; echo pwned'})
    assert argv[0] == '--model=org/model with space; echo pwned'
    assert 'pwned' not in ''.join(argv[1:])


def test_the_catalog_default_matches_the_compose_default() -> None:
    from src.services.labeling.vlm_catalog import catalog_entry

    default = catalog_entry('gemma-4-e4b')
    assert default is not None
    env = _container_env({})
    assert env['VLM_MODEL'] == default.hf_repo
    assert env['VLM_REVISION'] == default.revision
    assert env['VLM_MAX_MODEL_LEN'] == str(default.max_model_len)
    assert env['VLM_LIMIT_MM_IMAGES'] == str(default.max_images)
    assert env['VLM_REASONING_PARSER'] == default.reasoning_parser
    assert env['VLM_CHAT_TEMPLATE'] == default.chat_template


def test_the_api_and_workers_get_the_local_endpoint_and_the_read_only_secrets_mount() -> None:
    services = yaml.safe_load(COMPOSE.read_text())['services']
    for name in ('api-py', 'curation-detection-worker'):
        env = ' '.join(services[name]['environment'])
        assert 'OP_LOCAL_VLM_ENDPOINT=${OP_LOCAL_VLM_ENDPOINT:-}' in env, name
        assert 'OP_LOCAL_VLM_GPU_TOTAL_MIB=${VLM_GPU_TOTAL_MIB:-}' in env, name
    for name in (
        'api-py',
        'curation-detection-worker',
        'curation-auto-label-worker',
        'curation-assist-loop-worker',
    ):
        assert (
            '${OP_SECRETS_DIR:-./secrets}/vlm:/run/secrets/op_vlm:ro' in services[name]['volumes']
        ), name


@pytest.mark.skipif(shutil.which('docker') is None, reason='no docker CLI')
def test_docker_compose_renders_the_same_command(tmp_path: Path) -> None:
    # An empty env file replaces the checkout's own .env, so a developer's VLM_*
    # settings cannot change what the shipped defaults render to.
    empty_env = tmp_path / 'empty.env'
    empty_env.write_text('')
    result = subprocess.run(
        [
            'docker',
            'compose',
            '--env-file',
            str(empty_env),
            '-f',
            str(COMPOSE),
            '--profile',
            'vlm',
            'config',
            '--format',
            'json',
        ],
        check=False,
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': str(REPO_ROOT)},
    )
    if 'docker: unknown command' in result.stderr or 'is not a docker command' in result.stderr:
        pytest.skip('docker compose plugin unavailable')
    assert result.returncode == 0, result.stderr
    rendered = json.loads(result.stdout)['services']['vlm']
    assert rendered['entrypoint'] == ['/bin/sh', '-c']
    (script,) = rendered['command']
    # `docker compose config` keeps `$$` as written; the source file is the
    # authority, so the rendered script must equal it after interpolation
    (source,) = _vlm_service()['command']
    assert script.replace('$$', '$') == source.replace('$$', '$') or script == source
    assert rendered['environment']['VLM_REASONING_PARSER'] == 'gemma4'
