"""Row ``gpu_video``: the decoder and encoder recent video jobs recorded, and the GPU media engines under load.

Each job that ran ``gpu_media.record`` (``src/services/library/video/gpu_media.py``) carries ``decoder``,
``encoder`` (``hardware`` or ``cpu``) and, for a ``cpu``, ``decoder_fallback`` / ``encoder_fallback``
(``no_nvdec``, ``codec_not_decodable``, ``nvdec_failed``, ``no_nvenc``, ``nvenc_open_failed``) in its result or
progress. Bar: NVDEC/NVENC for every supported codec (a ``codec_not_decodable`` fallback is accepted; the
other reasons and an unrecorded reason fail).

``--reanalyse-videos ID [ID...]`` with ``--project`` starts one ``POST .../library/videos/analyse`` of those
image ids while ``nvidia-smi dmon -s u`` samples the ``enc`` and ``dec`` columns of ``--gpus`` (default 0,2:
GPU 1 is never used; https://docs.nvidia.com/deploy/nvidia-smi/index.html, ``dmon``).
"""

from __future__ import annotations

import subprocess
import uuid
from typing import TYPE_CHECKING, Any, Final

from scripts.bench.live_checks import verdict as v


if TYPE_CHECKING:
    from scripts.bench.live_checks.ctx import Ctx

_JOBS: Final = (
    'SELECT id::text, kind, status, result, progress FROM jobs '
    "WHERE kind LIKE 'library_video%%' OR kind = 'library_render' "
    'ORDER BY created_at DESC LIMIT %s'
)
DMON_SAMPLES: Final = 20
DMON_TIMEOUT_S: Final = 60


def recent_jobs(ctx: Ctx) -> list[dict[str, Any]]:
    with ctx.connect() as conn:
        return [
            {'id': i, 'kind': k, 'status': s, 'result': r, 'progress': p}
            for i, k, s, r, p in conn.execute(_JOBS, (ctx.args.jobs,))
        ]


def sample_engines(gpus: str, samples: int = DMON_SAMPLES) -> subprocess.Popen[str]:
    """``nvidia-smi dmon`` for ``samples`` one-second samples of the named GPUs, read later."""
    command = ['nvidia-smi', 'dmon', '-s', 'u', '-i', v.check_gpus(gpus), '-c', str(samples)]
    return subprocess.Popen(  # nosec B603  fixed argv, checked GPU list, no shell
        command, stdout=subprocess.PIPE, text=True
    )


def reanalyse_under_sampling(ctx: Ctx) -> dict[str, Any]:
    a = ctx.args
    body = {'selection': {'image_ids': list(a.reanalyse_videos)}}
    path = ctx.api.project_path(a.project, '/library/videos/analyse')
    sampler = sample_engines(a.gpus)
    reply = ctx.api.send(
        'POST', path, json=body, headers={'Idempotency-Key': f'live-check-{uuid.uuid4().hex}'}
    )
    out, _ = sampler.communicate(timeout=DMON_TIMEOUT_S)
    return {
        'analyse_status': reply.status,
        'peak_utilisation_percent': v.peak_utilisation(v.parse_dmon(out)),
    }


def run(ctx: Ctx) -> v.Row:
    tally = v.gpu_tally(recent_jobs(ctx))
    verdict, summary = v.gpu_verdict(tally)
    data: dict[str, Any] = dict(tally)
    if ctx.args.reanalyse_videos and ctx.args.project:
        data['reanalyse'] = reanalyse_under_sampling(ctx)
        if data['reanalyse']['analyse_status'] != 202:
            verdict, summary = 'fail', f're-analyse answered {data["reanalyse"]["analyse_status"]}'
    return v.Row(
        'gpu_video',
        verdict,
        'NVDEC/NVENC used for every supported codec; every CPU fallback has a recorded reason',
        summary,
        data,
    )
