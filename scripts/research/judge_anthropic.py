"""The hosted sheet judge on the Claude API, through the official SDK.

One request a sheet: the PNG before the text, the verdict's JSON schema as a structured output
(https://platform.claude.com/docs/en/build-with-claude/structured-outputs), adaptive thinking at low effort, and
``oversized_image: error``, so a sheet the model would shrink is refused by the API and never judged at a lower
resolution (https://platform.claude.com/docs/en/build-with-claude/vision-coordinates). A schema cannot say which
cells a sheet has, so the caller still checks the verdict.

Only public test data may be sent. ``assert_may_send`` refuses face and plate sheets before any call.
"""

from __future__ import annotations

import base64
import time
from typing import TYPE_CHECKING, Any, Final

import anthropic
from dotenv import dotenv_values

from scripts.research.judge_protocol import ANSWERS, CONFIDENCE, RawReply, assert_may_send


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.research.judge_protocol import JudgeRequest

DEFAULT_MODEL: Final = 'claude-haiku-5-5'
MAX_TOKENS: Final = 8000
KEY_NAME: Final = 'ANTHROPIC_API_KEY'
_NO_CREDENTIAL = (
    'no usable Claude API credential: run `ant auth login`, or set ANTHROPIC_API_KEY (or name a file that '
    'holds it with --env-file)'
)


class JudgeCredentialError(RuntimeError):
    """The API cannot be called: no credential, or one it refuses."""


def make_client(env_file: Path | None = None) -> anthropic.Anthropic:
    """The SDK client, with the key of ``env_file`` when it names one, else the SDK's own lookup
    (environment, then an `ant auth login` profile). Only that one variable of the file is used."""
    key = dotenv_values(env_file, interpolate=False).get(KEY_NAME) if env_file else None
    try:
        client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
    except anthropic.CredentialsError as exc:
        raise JudgeCredentialError(_NO_CREDENTIAL) from exc
    if client.api_key is None and client.auth_token is None and client.credentials is None:
        raise JudgeCredentialError(_NO_CREDENTIAL)
    return client


def _object(**properties: Any) -> dict[str, Any]:
    return {
        'type': 'object',
        'properties': properties,
        'required': list(properties),
        'additionalProperties': False,
    }


_CELLS: Final = {'type': 'array', 'items': {'type': 'integer'}}
#: The reply each layout of the research judge asks for (``judge_protocol.render_prompt``).
LAYOUT_SCHEMAS: Final[dict[str, dict[str, Any]]] = {
    'cluster': _object(
        same={'type': 'boolean'},
        odd_cells=_CELLS,
        name={'type': 'string'},
        confidence={'type': 'string', 'enum': list(CONFIDENCE)},
    ),
    'pair': _object(
        rows={
            'type': 'array',
            'items': _object(
                row={'type': 'integer'}, answer={'type': 'string', 'enum': list(ANSWERS)}
            ),
        }
    ),
    'search': _object(matching_cells=_CELLS),
}


def ask(
    client: anthropic.Anthropic, png: bytes, prompt: str, schema: dict[str, Any], *, model: str
) -> RawReply:
    """The model's reply to one sheet. Any end but ``end_turn`` leaves ``error`` set: the text is then not
    a complete answer, whatever it holds."""
    started = time.monotonic()
    try:
        message = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            thinking={'type': 'adaptive'},
            output_config={
                'effort': 'low',
                'format': {'type': 'json_schema', 'schema': schema},
            },
            messages=[
                {
                    'role': 'user',
                    'content': [
                        {
                            'type': 'image',
                            'source': {
                                'type': 'base64',
                                'media_type': 'image/png',
                                'data': base64.standard_b64encode(png).decode('ascii'),
                            },
                            'transformations': {'oversized_image': 'error'},
                        },
                        {'type': 'text', 'text': prompt},
                    ],
                }
            ],
        )
    except (anthropic.CredentialsError, anthropic.AuthenticationError) as exc:
        raise JudgeCredentialError(_NO_CREDENTIAL) from exc
    stop = message.stop_reason
    return RawReply(
        text=''.join(block.text for block in message.content if block.type == 'text'),
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
        latency_ms=(time.monotonic() - started) * 1000,
        request_id=message._request_id,
        truncated=stop == 'max_tokens',
        error=None if stop == 'end_turn' else f'the reply ended with stop_reason {stop}',
    )


class AnthropicBackend:
    """The research judge's hosted backend."""

    hosted = True
    name = 'anthropic'

    def __init__(self, client: anthropic.Anthropic, *, model: str = DEFAULT_MODEL) -> None:
        self.model = model
        self._client = client

    def judge(self, request: JudgeRequest) -> RawReply:
        assert_may_send(request.manifest['kind'], hosted=True)
        schema = LAYOUT_SCHEMAS[request.manifest['layout']]
        return ask(self._client, request.png, request.prompt, schema, model=self.model)
