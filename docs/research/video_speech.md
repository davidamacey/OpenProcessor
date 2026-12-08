> Superseded by the OpenTranscribe connection, chapter 14: OpenProcessor runs no speech model. The script and its tests were removed; they remain in git history at commit 8aa7636fa.

# Run RV4: speech to text on the host, adopt or not

Measured 2026-12-01 at commit `04cd63408` plus the follow-up that removed one diagnostic (the script at that merge is the
one that scored; it is no longer in the tree). Hardware: one RTX A6000 (GPU 2 of the development host, driver 620.70.10), CPU decode of the voice
filter, host load average between 3 and 13 during the runs (not under an exclusive host lock, see Speed). Public data
only: video set V (`scripts/datasets/manifests/video_set_v.json`).

Decision: not adopted as a default. Two of the five bars are missed (word error rate on the films 0.38 against 0.20,
and 4 words on 3 of 20 music-only clips against 0); the card closes with today's behaviour kept. If the owner wants it
as an opt-in anyway, the numbers and the shape are in the Decision section.

## Question

Is a speech model on this host accurate and fast enough to make captions and searchable speech for a photo library's
videos, and if so which model, in which image, at what cost? (Chapter 14 decision D8 and owner question 2.)

## Bars (written first, never moved)

| Bar | Value | Measure |
|---|---|---|
| Word error rate, LibriSpeech clips | at most 0.10 | 30 clips, 1,166 reference words; Whisper English normaliser on both sides |
| Word error rate, films' English dialogue | at most 0.20 | two whole films (see Data), same normaliser, pooled over both films |
| Speed | at least 30 times real time | one A6000 |
| Music-only clips | 0 words | 20 clips |
| GPU memory | at most 6 GB | |

## Setup and data

| Item | Value |
|---|---|
| Runtime | faster-whisper 1.2.1 (MIT) on CTranslate2 4.9.1, float16, beam 5, GPU 2 only (`CUDA_VISIBLE_DEVICES=2`), one at a time under a shared lock |
| Voice filter | the Silero filter bundled in faster-whisper (`vad_filter`, MIT), library defaults (threshold 0.5) unless a row says otherwise |
| Models | `large-v3-turbo` (CTranslate2 conversion `mobiuslabsgmbh/faster-whisper-large-v3-turbo` of `openai/whisper-large-v3-turbo`, MIT) and `distil-large-v3` (`Systran/faster-distil-whisper-large-v3` of `distil-whisper/distil-large-v3`, MIT, English only: run with `language="en"` and `condition_on_previous_text=False`, as the faster-whisper README does) |
| Sound | extracted by the product ffmpeg (`ffmpeg version 8.1.3-Jellyfin`) to 16 kHz mono 16-bit WAV |
| Scoring | `whisper-normalizer` 1.0.1 `EnglishTextNormalizer` on both sides, `jiwer` 4.0.0 `process_words`; pooled WER = errors / reference words over clips; 95 percent interval by bootstrap over clips, 10,000 resamples, seed 14 |
| LibriSpeech | 30 test-clean clips (CC BY 4.0), 423.8 s, truth = the transcripts in the manifest |
| Speech over picture | the 30 derived clips that carry those same utterances as AAC sound in an MP4; checks the product's own extraction path and gives the language truth (English) |
| Films | Tears of Steel (734 s, English captions `TOS-en.srt`, 361 reference words) and Sintel (888 s, the embedded English subtitle stream extracted by ffmpeg, 117 reference words); reference = the cue text with markup, bracketed sound cues, music notes and speaker dashes removed (`clean_cue_text`); cues read with webvtt-py 0.8.0 |
| Commons clips | the 123 Commons clips with a sound track (public domain or Creative Commons, per the manifest) |
| Music-only | 20 of those clips (ids in the Music-only section) |
| Wall time | model load excluded, one warm-up file, then every clip timed from `transcribe` call to the last segment |

Deviations from the usual research-run setup, forced by disk (the development host's code disk had under 4 GB free): the venv, extracted
sound, transcripts and run output live in a research folder on the NAS bench area (called `$RV4_WORK` below), not in a
venv under the run's tmp folder; the Hugging Face model cache is the default one on the root disk. Nothing large was
written to the code disk. Each arm was run once (the rules ask for three repetitions of a timing), so the speeds are
indicative.

## Results

### Models by voice filter (one run each, all 205 items per arm)

| Model | Voice filter | LibriSpeech WER (95 percent) | Speech-over-picture WER | Films WER | Tears of Steel (S/D/I of 361) | Sintel (S/D/I of 117) | Music-only words (clips with words) | Speed, films | Speed, all items | GPU memory |
|---|---|---|---|---|---|---|---|---|---|---|
| large-v3-turbo | on | **0.017** (0.009 to 0.027) | 0.018 | **0.381** | 0.357 (32/83/14) | 0.453 (3/50/0) | **4 (3 of 20)** | 169x | 70x | 2.5 GiB |
| large-v3-turbo | off | 0.015 (0.007 to 0.025) | 0.018 | 1.387 | 0.875 (35/9/272) | 2.966 (3/1/343) | 116 (20 of 20) | 37x | 35x | 2.5 GiB |
| distil-large-v3 | on | 0.021 (0.011 to 0.031) | 0.021 | 0.377 | 0.349 (28/91/7) | 0.462 (2/52/0) | 4 (3 of 20) | 194x | 87x | 2.4 GiB |
| distil-large-v3 | off | 0.021 (0.012 to 0.032) | 0.023 | 1.318 | 0.626 (42/14/170) | 3.453 (10/1/393) | 504 (20 of 20) | 58x | 36x | 2.4 GiB |

GPU memory is the per-process figure of `nvidia-smi --query-compute-apps`, peak of a one-second sampler.
Film interval: resampling 120-second windows of the two films gives 0.30 to 0.58 for large-v3-turbo with the filter
(11 windows; indicative, the windows are not independent clips).

### Other settings of large-v3-turbo with the filter (same data)

| Setting | LibriSpeech WER | Films WER | Music-only words (clips) | Speed, films | GPU memory |
|---|---|---|---|---|---|
| defaults (the row above) | 0.017 | 0.381 | 4 (3) | 169x | 2.5 GiB |
| `condition_on_previous_text=False` | 0.017 | 0.370 | 4 (3) | 187x | 2.5 GiB |
| filter threshold 0.3 | 0.019 | 0.393 | 16 (8) | 157x | 2.5 GiB |
| filter threshold 0.7 | 0.015 | 0.404 | 2 (1) | 124x | 2.5 GiB |
| `BatchedInferencePipeline`, batch 16 | 0.017 | 0.381 | 5 (3) | 270x | 2.9 GiB |

No setting reaches either missed bar, and the two settings that touch the filter move the two bars in opposite
directions.

### What the numbers say

- **Clean speech is solved.** LibriSpeech WER is 0.017 (bar 0.10) for both models; the speech-over-picture clips, which
  went through AAC and the product's extraction, score the same. Language detection found English on 30 of 30
  LibriSpeech clips and 30 of 30 speech-over-picture clips (Wilson 95 percent interval 0.886 to 1.0 each).
- **Without the voice filter the model writes text for non-speech.** On the 20 music-only clips large-v3-turbo wrote
  116 words (20 of 20 clips), mostly stock phrases ("We'll be right back.", "Thank you.", "Gracias por ver el video."),
  distil-large-v3 504 words with loops; on the two films the unfiltered runs repeat lines over silences and score a
  WER above 1.0 (insertions 272 and 343). The filter is not optional.
- **With the filter the two films still miss the bar (0.38 against 0.20), for a reason that is the filter itself.**
  The errors are mostly deletions (Tears of Steel 83 of 361 words, Sintel 50 of 117). The unfiltered run does hear the
  battle-scene lines of Tears of Steel (about 428 s to 570 s: "We're out of time!", "Captain, we have to abort!", "The
  world's changed, Celia...") that the filtered run drops: the voice filter marked 119 s of the 734 s as speech.
  Lowering the filter threshold to 0.3 recovers some of that (deletions 83 to 23) but turns it into substitutions (94)
  and makes music-only clips worse (16 words). Sintel's opening lines ("This blade has a dark past. It has shed much
  innocent blood.") and its shouted name calls are also lost. Where music and effects are loud the voice filter
  removes the speech together with the music, which is the trade for stopping the hallucinations. The reference captions are not complete
  either: the spoken countdown at the start of Tears of Steel is not in its subtitle file, which adds 14 insertions at most.
- **Music-only: 4 words in 3 of 20 clips with the filter** ("Gracias.", "PLEASE", "Thank you."), against a bar of 0. A
  stricter filter (0.7) leaves 2 words in 1 clip but costs film accuracy (0.404, Sintel 0.573).
- **Speed and memory are not the problem.** 169 times real time on the films and 70 times over all items for the
  filtered turbo model with no tuning; 2.5 GiB of GPU memory.

### Language detection on Commons clips with speech

Pool: the 123 Commons clips with a sound track; "with speech" is at least 3 s kept by the voice filter (49 clips for
large-v3-turbo; distil-large-v3 is English only and always answers English, so only large-v3-turbo is read here).
There is no language truth for these clips, so the check is plausibility: the detected language's text is coherent in
that language when read.

- 35 of the 49 have a language probability of at least 0.9. All 35 read as coherent speech in the language found: Dutch
  21 (newsreels), English 10, Russian 2, Spanish 1, Ukrainian 1.
- The other 14 (probability under 0.9) are a mix. Some are real speech with an unsure language (a German dance
  rehearsal, an Arabic street scene, a Ukrainian poem read as Russian). The rest are artefacts on noise or on very
  short speech: English 5 (mostly "Thank you."), Korean 3 (stock closing lines such as "다음 영상에서 만나요" and a
  subtitle credit), French, Polish and Chinese 1 each. A rule "write captions only where the language probability is at
  least 0.9" would keep the 35 and drop the artefacts but also some real speech; it was not measured as a rule against
  truth and is a follow-up if the owner wants captions.
- Without the voice filter the detected language is unusable: all 123 clips get a language, 14 different ones, among
  them Turkish and Japanese for clips with no speech to speak of.

Whisper's language list is 99 languages; captions in languages other than the speech's own stay out of this chapter
(chapter 14 section 16).

### Music-only clips

20 Commons clips chosen as non-speech sound by reading, not by listening: the title and category say music ensemble,
procession band, carnival cart, folk dance, concert or fireworks, and the unfiltered large-v3-turbo transcript held
only stock phrases or nothing, never coherent speech. Ids: cv_10489208, cv_10489267, cv_2569957, cv_3966616,
cv_4061981, cv_664250, cv_694486, cv_700111, cv_3106738, cv_3106759, cv_2910880, cv_789339, cv_41698997, cv_2068254,
cv_8900130, cv_3947141, cv_50307530, cv_1275072, cv_2952801, cv_3951399 (775 s in all). This is a limit of the
measure: nobody listened to the clips, so a clip with real speech that every arm misses would count as music-only, and
a hallucination that sounds like a real remark would have been excluded; the three clips that keep words with the
filter on are cv_2569957 (a funeral music recording, "Gracias."), cv_4061981 ("PLEASE") and cv_700111 ("Thank you.").

## Decision

Not adopted as a default (bars 2 and 4 missed, so the question closes with today's behaviour kept: captions come from
embedded subtitle streams and sidecar `.srt` / `.vtt` files only).

If the owner answers question 2 with an opt-in, this is what L-ASR would build, from the measured arm
(large-v3-turbo, voice filter on, defaults):

| Item | Value |
|---|---|
| Model | `large-v3-turbo` (MIT weights, CTranslate2 conversion, 1.6 GB on disk, 2.5 GiB of GPU memory) |
| Runtime | faster-whisper 1.2.1 with ctranslate2 4.9.1 (a cp313 manylinux wheel exists); it needs CUDA 12 cuBLAS and cuDNN 9 (wheels `nvidia-cublas-cu12` 12.9.3.13 and `nvidia-cudnn-cu12` 9.28.1.4, about 1.9 GB installed) as the faster-whisper README says; the voice filter runs on `onnxruntime` |
| Pin traps found | `av` must be at most 18.1.1: faster-whisper 1.2.1 declares only `av>=11`, but PyAV 19.0.2 fails at `decode_audio` with `open() got an unexpected keyword argument 'metadata_errors'`. faster-whisper declares the CPU `onnxruntime` while the repo pins `onnxruntime-gpu==1.30.0`: install it with `--no-deps` against the repo's pin rather than letting a second onnxruntime in |
| Requirements group and image | a `speech` group in chapter S's `requirements-ml.txt`, installed into the image of the worker that runs the job (task `library_video_speech` is on queue `media_transcode`, consumed by the media worker that also holds ffmpeg and `gpu_affinity='none'`), so the media image gains about 2 GB; the alternative is a queue of its own on the `openprocessor-ml` image with ffmpeg added |
| Queue | `media_transcode` as chapter 14 section 9 already names for `library_video_speech` |
| Cost | filtered large-v3-turbo ran at 169 times real time on the films and 70 times over all items, so 0.36 to 0.86 GPU minutes per hour of video sound sequentially; 0.22 to 0.53 with `BatchedInferencePipeline` (batch 16, 2.9 GiB). Indicative only, one run each, host not quiet |
| Guard rules that would come with it | the voice filter always on; write cues only where the detected-language probability is at least 0.9 (follow-up to measure); a video whose speech share is small gets no track; the track is marked as machine-made |

What an opt-in would honestly promise: good captions for clear speech and voice-over (WER 0.017), no captions where
loud music or effects cover the speech, and an occasional one-word artefact on a music clip (3 of 20 here).

What would change the decision: a second filter arm that recovers the loud-scene speech without writing text for
music (for example separating speech from music before transcription, or a different voice filter), measured on the
same films and music clips. That is a separate run, not part of this card.

## Docs and pages read

- faster-whisper README, [github.com/SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper): CUDA 12 with cuDNN 9
  for CTranslate2 4.x, the pip install of cuBLAS and cuDNN, `vad_filter` and `vad_parameters`, the distil usage.
- Model cards: [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT, 99
  languages, 4 decoder layers), [distil-whisper/distil-large-v3](https://huggingface.co/distil-whisper/distil-large-v3)
  (MIT, English), the conversions
  [mobiuslabsgmbh/faster-whisper-large-v3-turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo)
  and [Systran/faster-distil-whisper-large-v3](https://huggingface.co/Systran/faster-distil-whisper-large-v3) (both MIT).
- [whisper-normalizer on PyPI](https://pypi.org/project/whisper-normalizer/) 1.0.1 (MIT, `EnglishTextNormalizer`);
  [Silero VAD](https://github.com/snakers4/silero-vad) (MIT).
- All weights used are MIT; nothing needed the licence stop.

Newer releases noticed: ctranslate2 4.9.1 and faster-whisper 1.2.1 are the latest on PyPI at the run;
`nvidia-cudnn-cu12` 9.28.1.4 is newest (the run used it); PyAV 19.0.2 is newest and breaks faster-whisper 1.2.1.

## Reproduce

```bash
# The script and its tests are not in the tree any more (OpenProcessor runs no speech model, see the note at the top);
# restore them from the merge that carried the scored version:
#   git show 8aa7636fa:scripts/research/video/speech_eval.py > "$RV4_WORK/speech_eval.py"
# research venv outside the repo (disk): python3.12 -m venv "$RV4_WORK/venv", then
# pip install faster-whisper==1.2.1 ctranslate2==4.9.1 av==18.1.1 whisper-normalizer==1.0.1 jiwer==4.0.0 \
#   webvtt-py==0.8.0 nvidia-cublas-cu12==12.9.3.13 nvidia-cudnn-cu12==9.28.1.4
# LD_LIBRARY_PATH must hold the venv's nvidia/cublas/lib, nvidia/cudnn/lib and nvidia/cuda_nvrtc/lib
S=$RV4_WORK/speech_eval.py
$RV4_WORK/venv/bin/python -I $S prepare --data-root "$VIDEO_SET_V_ROOT" --work $RV4_WORK/work --ffmpeg <product ffmpeg>
# each arm on GPU 2 only, under the shared GPU lock and nice:
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 flock -w 3600 <gpu lock> nice -n 10 \
  $RV4_WORK/venv/bin/python -I $S run --work $RV4_WORK/work --model large-v3-turbo --vad        # also --no-vad,
  # --model distil-large-v3, --batch 16, --vad-threshold 0.3 / 0.7, --no-context
$RV4_WORK/venv/bin/python -I $S score --work $RV4_WORK/work                                      # results.json
```

Raw per-clip transcripts, segments, timings and `results.json` are kept in `$RV4_WORK/work/runs` and `work/results.json`
on the NAS bench area (not deleted). The unit tests of the pure helpers were `tests/research_scripts/test_speech_eval.py` (same merge).

## Open issues

- The film reference captions are what the filmmakers published; they omit some spoken lines, so the film WER is a
  little pessimistic (at most 14 inserted words in Tears of Steel) and Sintel's reference is only 117 words (two
  films, no tight interval).
- Music-only truth is by reading (see above); a listened-to set would be better.
- One run per arm; speeds are indicative and the host was not quiet.
