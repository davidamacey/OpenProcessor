"""Run RV4: speech to text on the host (chapter 14). Research script, ships no product code.

Question: is a speech model on this host accurate and fast enough to caption and search the speech of a photo
library's videos? Arms: faster-whisper 1.2.1 (CTranslate2) with large-v3-turbo and distil-large-v3, each with and
without the bundled Silero voice filter (`vad_filter`).

Three steps, each a subcommand (the venv holds faster-whisper, whisper-normalizer, jiwer and webvtt-py; the pure
helpers below use the standard library only, so the repo tests import them without those packages):

    prepare  extract 16 kHz mono sound with the product ffmpeg, write the references and the item list
    run      transcribe one arm (model x voice filter) on the GPU, write one JSON per arm
    score    word error rate (Whisper English normaliser, jiwer), music-only words, language, speed

Docs read for the pins: faster-whisper README (CUDA 12 + cuDNN 9, `vad_filter`, distil usage) and the model cards
of openai/whisper-large-v3-turbo and distil-whisper/distil-large-v3 (both MIT); whisper-normalizer 1.0.1 on PyPI.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Final


REPO_ROOT: Final = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))  # the repo's own interval helper; python -I leaves the path bare

from scripts.research.judge_stats import wilson_interval


GROUPS: Final = ('librispeech', 'film', 'speech_mix', 'commons', 'music')
MODELS: Final = ('large-v3-turbo', 'distil-large-v3')
BARS: Final = {
    'wer_librispeech': 0.10,
    'wer_film': 0.20,
    'rtf_min': 30.0,
    'music_words_max': 0,
    'gpu_gib_max': 6.0,
}
SAMPLE_RATE: Final = 16000
FFMPEG_TIMEOUT_S: Final = 1800
WINDOW_S: Final = 120.0
N_BOOT: Final = 10000
SEED: Final = 14

# Commons clips chosen as non-speech sound (music ensembles, processions, carnival carts, concerts, fireworks):
# the title and category say so, and the unfiltered large-v3-turbo transcript holds only stock phrases ("Thank you",
# "We'll be right back") or nothing, never coherent speech. Chosen by reading, not by listening; see the note.
MUSIC_IDS: Final[tuple[str, ...]] = (
    'cv_10489208', 'cv_10489267', 'cv_2569957', 'cv_3966616', 'cv_4061981', 'cv_664250', 'cv_694486',
    'cv_700111', 'cv_3106738', 'cv_3106759', 'cv_2910880', 'cv_789339', 'cv_41698997', 'cv_2068254',
    'cv_8900130', 'cv_3947141', 'cv_50307530', 'cv_1275072', 'cv_2952801', 'cv_3951399',
)  # fmt: skip


# --- pure helpers (stdlib only, unit-tested) -------------------------------------------------------------------

_TAG = re.compile(r'<[^>]*>|\{\\[^}]*\}')
_SOUND_CUE = re.compile(r'\[[^\]]*\]|\([^)]*\)')
_NOTES = re.compile(r'[♪♫#]+')


def clean_cue_text(text: str) -> str:
    """A caption cue as spoken words: markup, sound cues in brackets, music notes and speaker dashes removed."""
    text = _TAG.sub(' ', text)
    text = _SOUND_CUE.sub(' ', text)
    text = _NOTES.sub(' ', text)
    lines = [re.sub(r'^\s*-\s+', '', ln) for ln in text.splitlines()]
    return ' '.join(' '.join(lines).split())


def count_words(text: str) -> int:
    return len(text.split())


def real_time_factor(audio_s: float, wall_s: float) -> float:
    """Seconds of sound transcribed per second of wall time (the card's 'times real time')."""
    if wall_s <= 0:
        raise ValueError('wall time must be positive')
    return audio_s / wall_s


def gpu_minutes_per_video_hour(rtf: float) -> float:
    """GPU minutes needed for one hour of video sound at this speed."""
    return 60.0 / rtf


def pooled_ratio(errors: list[int], words: list[int]) -> float:
    total = sum(words)
    return sum(errors) / total if total else 0.0


def bootstrap_pooled_ratio(
    errors: list[int], words: list[int], *, seed: int = SEED, n_boot: int = N_BOOT
) -> tuple[float, float] | None:
    """95% percentile interval of sum(errors)/sum(words), resampling whole clips (paired bootstrap)."""
    n = len(errors)
    if n < 2 or len(words) != n:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        denom = sum(words[i] for i in idx)
        stats.append(sum(errors[i] for i in idx) / denom if denom else 0.0)
    stats.sort()
    return stats[int(0.025 * n_boot)], stats[min(n_boot - 1, int(0.975 * n_boot))]


def window_index(t_s: float, window_s: float = WINDOW_S) -> int:
    return int(t_s // window_s)


def group_by_window(
    spans: list[tuple[float, float, str]], window_s: float = WINDOW_S
) -> dict[int, str]:
    """Text of each time window; a span belongs to the window holding its middle."""
    out: dict[int, list[str]] = {}
    for start, end, text in sorted(spans):
        out.setdefault(window_index((start + end) / 2, window_s), []).append(text)
    return {k: ' '.join(v) for k, v in out.items()}


# --- prepare ---------------------------------------------------------------------------------------------------


def run_ffmpeg(ffmpeg: str, args: list[str]) -> None:
    done = subprocess.run(  # nosec B603  fixed argv, no shell
        [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', *args],
        capture_output=True, text=True, timeout=FFMPEG_TIMEOUT_S, check=False,
    )  # fmt: skip
    if done.returncode != 0:
        raise RuntimeError(f'ffmpeg failed: {done.stderr[-300:]}')


def to_wav(ffmpeg: str, src: Path, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_name(f'partial_{dst.name}')
    run_ffmpeg(ffmpeg, ['-i', str(src), '-map', '0:a:0', '-vn', '-ac', '1', '-ar', str(SAMPLE_RATE),
                        '-c:a', 'pcm_s16le', '-f', 'wav', str(partial)])  # fmt: skip
    partial.replace(dst)


def srt_spans(path: Path) -> list[tuple[float, float, str]]:
    """Cues of a caption file as (start_s, end_s, spoken text), read with webvtt-py (documented time fields)."""
    import webvtt

    reader = webvtt.from_srt(str(path))
    spans = []
    for cue in reader.captions:
        text = clean_cue_text(cue.text)
        if text:
            spans.append(
                (cue.start_in_milliseconds / 1000.0, cue.end_in_milliseconds / 1000.0, text)
            )
    return spans


def set_items(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """LibriSpeech clips, the speech-over-picture mixes and the Commons clips with a sound track."""
    files = {f['id']: f for f in manifest['files']}
    items: list[dict[str, Any]] = [
        {'id': f['id'], 'group': 'librispeech', 'src': f['path'], 'ref': f['transcript']}
        for f in manifest['files']
        if f['kind'] == 'audio' and f['source_id'] == 'librispeech'
    ]
    for f in manifest['files']:
        if f['id'].startswith('d_speech_'):
            utterance = files['ls_' + Path(f['path']).stem.split('__ls_')[1]]
            items.append({'id': f['id'], 'group': 'speech_mix', 'src': f['path'],
                          'ref': utterance['transcript']})  # fmt: skip
    for f in manifest['files']:
        if f['kind'] == 'source' and f['source_id'] == 'commons' and f['facts'].get('audio_codec'):
            base = {'id': f['id'], 'src': f['path'], 'title': f.get('title', '')}
            items.append({**base, 'group': 'commons'})
            if f['id'] in MUSIC_IDS:  # a music clip is also part of the Commons language pool
                items.append({**base, 'group': 'music'})
    return items


def film_items(root: Path, work: Path, ffmpeg: str) -> list[dict[str, Any]]:
    """Whole films with their English captions: a sidecar file, or the embedded English stream."""
    films = {
        'tos': (root / 'films/tears_of_steel_720p.mov', root / 'films/TOS-en.srt'),
        'sintel': (root / 'films/Sintel.2010.1080p.mkv', None),
    }
    ref_dir = work / 'refs'
    ref_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for name, (video, sidecar) in films.items():
        captions = sidecar or ref_dir / f'{name}_en.srt'
        if sidecar is None and not captions.is_file():
            run_ffmpeg(ffmpeg, ['-i', str(video), '-map', '0:s:m:language:eng', '-c:s', 'srt',
                                str(captions)])  # fmt: skip
        spans = srt_spans(captions)
        (ref_dir / f'{name}.json').write_text(json.dumps(spans))
        items.append({'id': f'film_{name}', 'group': 'film', 'src': str(video.relative_to(root)),
                      'ref': ' '.join(t for _, _, t in spans), 'ref_spans': f'refs/{name}.json'})  # fmt: skip
    return items


def prepare(args: argparse.Namespace) -> None:
    root, work = Path(args.data_root), Path(args.work)
    manifest = json.loads((REPO_ROOT / 'scripts/datasets/manifests/video_set_v.json').read_text())
    items = [*set_items(manifest), *film_items(root, work, args.ffmpeg)]
    for it in items:
        it['wav'] = f'audio/{it["id"]}.wav'
        to_wav(args.ffmpeg, root / it['src'], work / it['wav'])
    (work / 'items.json').write_text(json.dumps(items, indent=1))
    print(f'prepared {len(items)} items', {g: sum(i['group'] == g for i in items) for g in GROUPS})


# --- run -------------------------------------------------------------------------------------------------------


class GpuMemory:
    """Peak GPU memory of this process, sampled once a second by nvidia-smi on a bounded background thread."""

    def __init__(self) -> None:
        import os

        self.pid = os.getpid()
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self) -> None:
        done = subprocess.run(  # nosec B603 B607  fixed argv, no shell
            ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=20, check=False,
        )  # fmt: skip
        for line in done.stdout.splitlines():
            pid, mem = (p.strip() for p in line.split(','))
            if pid == str(self.pid):
                self.peak_mib = max(self.peak_mib, int(mem))

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            self._sample()

    def __enter__(self) -> GpuMemory:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._sample()
        self._stop.set()
        self._thread.join(timeout=30)


def transcribe_item(
    model: Any, wav: Path, *, vad: bool, english_only: bool, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {'beam_size': 5, 'vad_filter': vad, **(extra or {})}
    if (
        english_only
    ):  # distil-large-v3 is English-only; the README example forces it and turns off context carry
        kwargs.update(language='en', condition_on_previous_text=False)
    t0 = time.perf_counter()
    segments, info = model.transcribe(str(wav), **kwargs)
    segs = [(s.start, s.end, s.text.strip()) for s in segments]
    wall = time.perf_counter() - t0
    return {
        'wall_s': wall, 'duration_s': info.duration, 'duration_after_vad_s': info.duration_after_vad,
        'language': info.language, 'language_probability': info.language_probability,
        'segments': segs, 'text': ' '.join(s[2] for s in segs),
    }  # fmt: skip


def run_arm(args: argparse.Namespace) -> None:
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    work = Path(args.work)
    items = [i for i in json.loads((work / 'items.json').read_text()) if i['group'] in args.groups]
    extra: dict[str, Any] = {}
    tag = f'{args.model}__vad-{"on" if args.vad else "off"}__b{args.batch}'
    if args.batch:
        extra['batch_size'] = args.batch
    if args.vad_threshold is not None:
        extra['vad_parameters'] = {'threshold': args.vad_threshold}
        tag += f'__thr{args.vad_threshold}'
    if args.no_context:
        extra['condition_on_previous_text'] = False
        tag += '__noctx'
    out_path = work / 'runs' / f'{tag}.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = WhisperModel(args.model, device='cuda', compute_type='float16')
    english_only = args.model.startswith('distil-')
    runner: Any = model
    if args.batch:
        runner = BatchedInferencePipeline(model=model)
    warm = next(i for i in items if i['group'] == 'librispeech')
    transcribe_item(
        runner, work / warm['wav'], vad=args.vad, english_only=english_only, extra=extra
    )
    results: list[dict[str, Any]] = []
    with GpuMemory() as mem:
        for it in items:
            res = transcribe_item(
                runner,
                work / it['wav'],
                vad=args.vad,
                english_only=english_only,
                extra=extra,
            )
            results.append({'id': it['id'], 'group': it['group'], **res})
            print(
                f'{it["id"]} {res["duration_s"]:.1f}s in {res["wall_s"]:.2f}s lang={res["language"]}',
                flush=True,
            )
    load = Path('/proc/loadavg').read_text().split()[:3]
    payload = {'model': args.model, 'vad': args.vad, 'batch': args.batch, 'tag': tag, 'gpu_peak_mib': mem.peak_mib,
               'loadavg': load, 'results': results}  # fmt: skip
    out_path.write_text(json.dumps(payload))
    print('wrote', out_path, 'gpu_peak_mib', mem.peak_mib)


# --- score -----------------------------------------------------------------------------------------------------


def score_wer(refs: list[str], hyps: list[str]) -> dict[str, Any]:
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer

    norm = EnglishTextNormalizer()
    errors, words = [], []
    sdi = [0, 0, 0]
    for ref, hyp in zip(refs, hyps, strict=True):
        r, h = norm(ref).strip(), norm(hyp).strip()
        if not r:
            continue
        out = jiwer.process_words(r, h if h else '')
        errors.append(out.substitutions + out.deletions + out.insertions)
        sdi = [sdi[0] + out.substitutions, sdi[1] + out.deletions, sdi[2] + out.insertions]
        words.append(out.hits + out.substitutions + out.deletions)
    return {'wer': pooled_ratio(errors, words), 'ci95': bootstrap_pooled_ratio(errors, words),
            'n_clips': len(errors), 'ref_words': sum(words), 'sub_del_ins': sdi, 'errors': errors, 'words': words}  # fmt: skip


def film_windows(
    work: Path, item: dict[str, Any], res: dict[str, Any]
) -> tuple[list[str], list[str]]:
    ref_spans = [tuple(s) for s in json.loads((work / item['ref_spans']).read_text())]
    refs = group_by_window(ref_spans)
    hyps = group_by_window([tuple(s) for s in res['segments']])
    keys = sorted(refs)
    return [refs[k] for k in keys], [hyps.get(k, '') for k in keys]


def score_arm(work: Path, run: dict[str, Any], items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_group: dict[str, list[dict[str, Any]]] = {}
    for r in run['results']:
        by_group.setdefault(r['group'], []).append(r)
    out: dict[str, Any] = {'tag': run['tag'], 'model': run['model'], 'vad': run['vad'], 'batch': run['batch'],
                           'gpu_peak_mib': run['gpu_peak_mib'], 'loadavg': run['loadavg']}  # fmt: skip
    for g in ('librispeech', 'speech_mix'):
        if g in by_group:
            s = score_wer(
                [items[r['id']]['ref'] for r in by_group[g]], [r['text'] for r in by_group[g]]
            )
            out[g] = {k: v for k, v in s.items() if k not in ('errors', 'words')}
            en = sum(r['language'] == 'en' for r in by_group[g])
            out[g]['language_en'] = {
                'k': en,
                'n': len(by_group[g]),
                'wilson95': wilson_interval(en, len(by_group[g])),
            }
    if 'film' in by_group:
        per_film, win_e, win_w = {}, [], []
        for r in by_group['film']:
            item = items[r['id']]
            s = score_wer([item['ref']], [r['text']])
            per_film[r['id']] = {
                'wer': s['wer'],
                'ref_words': s['ref_words'],
                'sub_del_ins': s['sub_del_ins'],
                'language': r['language'],
            }
            w = score_wer(*film_windows(work, item, r))
            win_e += w['errors']
            win_w += w['words']
        total = score_wer(
            [items[r['id']]['ref'] for r in by_group['film']], [r['text'] for r in by_group['film']]
        )
        out['film'] = {'wer': total['wer'], 'ref_words': total['ref_words'], 'per_film': per_film,
                       'window_ci95': bootstrap_pooled_ratio(win_e, win_w), 'n_windows': len(win_e)}  # fmt: skip
    if 'music' in by_group:
        rows = by_group['music']
        out['music'] = {'n_clips': len(rows), 'total_words': sum(count_words(r['text']) for r in rows),
                        'clips_with_words': [(r['id'], r['text'][:80]) for r in rows if count_words(r['text'])]}  # fmt: skip
    if 'commons' in by_group:
        rows = by_group['commons']
        speech = [r for r in rows if r['duration_after_vad_s'] >= 3.0]
        langs: dict[str, int] = {}
        for r in speech:
            langs[r['language']] = langs.get(r['language'], 0) + 1
        out['commons'] = {'n_clips': len(rows), 'n_with_speech': len(speech), 'languages': langs,
                          'low_confidence': [(r['id'], r['language'], round(r['language_probability'], 2)) for r in speech if r['language_probability'] < 0.8]}  # fmt: skip
    audio = sum(r['duration_s'] for r in run['results'])
    wall = sum(r['wall_s'] for r in run['results'])
    films = [r for r in run['results'] if r['group'] == 'film']
    rtf_all = real_time_factor(audio, wall)
    out['speed'] = {'audio_s': audio, 'wall_s': wall, 'rtf_all': rtf_all,
                    'gpu_min_per_video_hour_all': gpu_minutes_per_video_hour(rtf_all)}  # fmt: skip
    if films:
        rtf_films = real_time_factor(
            sum(r['duration_s'] for r in films), sum(r['wall_s'] for r in films)
        )
        out['speed'] |= {'rtf_films': rtf_films, 'gpu_min_per_video_hour_films': gpu_minutes_per_video_hour(rtf_films)}  # fmt: skip
    return out


def score(args: argparse.Namespace) -> None:
    work = Path(args.work)
    plain = {i['id']: i for i in json.loads((work / 'items.json').read_text())}
    scored = []
    for path in sorted((work / 'runs').glob('*.json')):
        run = json.loads(path.read_text())
        run.setdefault('tag', path.stem)
        scored.append(score_arm(work, run, plain))
    (work / 'results.json').write_text(json.dumps(scored, indent=1))
    print(json.dumps(scored, indent=1))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    prep = sub.add_parser('prepare', help='extract 16 kHz mono sound and the references')
    prep.add_argument('--data-root', required=True, help='the set V folder')
    prep.add_argument('--work', required=True, help='run folder (audio, refs, runs)')
    prep.add_argument('--ffmpeg', required=True, help='the product ffmpeg binary')
    prep.set_defaults(fn=prepare)
    run = sub.add_parser('run', help='transcribe one arm on the GPU')
    run.add_argument('--work', required=True)
    run.add_argument('--model', choices=MODELS, required=True)
    run.add_argument('--vad', action=argparse.BooleanOptionalAction, default=True)
    run.add_argument(
        '--batch', type=int, default=0, help='BatchedInferencePipeline batch size, 0 = sequential'
    )
    run.add_argument(
        '--vad-threshold',
        type=float,
        default=None,
        help='Silero speech threshold (library default 0.5)',
    )
    run.add_argument('--no-context', action='store_true', help='condition_on_previous_text=False')
    run.add_argument('--groups', nargs='+', default=list(GROUPS), choices=GROUPS)
    run.set_defaults(fn=run_arm)
    sc = sub.add_parser('score', help='score every run file of the work folder')
    sc.add_argument('--work', required=True)
    sc.set_defaults(fn=score)
    args = p.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
