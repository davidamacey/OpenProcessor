/**
 * Decides what a video page plays. It asks the browser what it can play (the served probes), asks
 * the server for a plan (`GET .../playback`, which writes nothing), follows the plan (starts the
 * preparation of a remux or a transcode, polls while it is prepared) and, when the picture does
 * not come, reports the failed way and asks again. The server decides the mode, the address and
 * every sentence; this controller only carries the answers (INTERFACE 15.4). Probing follows the
 * W3C Media Capabilities API (`MediaCapabilities.decodingInfo`), with `canPlayType` where it is
 * missing or refuses, and Media Source or native HLS for a transcode.
 */
import type {
  PlaybackPlan,
  PlaybackQuery,
  PlaybackRequest,
  ProbeType,
  VideoDetail,
} from '$contracts/ts/libraryWire';
import { resolveApiUrl } from '$lib/api';
import { getPlayback, postPlayback } from '$lib/api_libraryVideo';

/** The two calls of the playback route; injected in tests. */
export interface PlaybackApi {
  get: (
    imageId: string,
    query: PlaybackQuery,
    signal?: AbortSignal,
  ) => Promise<PlaybackPlan>;
  post: (
    imageId: string,
    body: PlaybackRequest,
    signal?: AbortSignal,
  ) => Promise<PlaybackPlan>;
}

/** What the browser can tell about itself; injected in tests. */
export interface ProbeEnv {
  decodingInfo:
    ((config: MediaDecodingConfiguration) => Promise<{ supported: boolean }>) | undefined;
  canPlayType: (mime: string) => string;
  /** `MediaSource` or `ManagedMediaSource` (hls.js uses either); false when the browser has neither. */
  isTypeSupported: (mime: string) => boolean;
}

/** The player's part of the work: load the same source again at the current time. */
export interface PlayerHandle {
  reload: () => void;
}

export interface PlaybackOptions {
  /** What the controller reads of the file: the served probes and the picture width. */
  video: Pick<VideoDetail, 'probe_types' | 'width'>;
  /** The id the playback routes take: the item's `image_id` (the address of the page). */
  imageId: string;
  api?: PlaybackApi;
  env?: ProbeEnv;
  /** The player once it is mounted (the screen binds it). */
  player?: () => PlayerHandle | undefined;
}

type MediaSourceLike = { isTypeSupported(type: string): boolean };

/** A real browser's answers. */
export function browserProbeEnv(): ProbeEnv {
  const element = document.createElement('video');
  const win = window as unknown as {
    ManagedMediaSource?: MediaSourceLike;
    MediaSource?: MediaSourceLike;
  };
  const source = win.ManagedMediaSource ?? win.MediaSource;
  const capabilities = navigator.mediaCapabilities;
  return {
    decodingInfo: capabilities ? (c) => capabilities.decodingInfo(c) : undefined,
    canPlayType: (mime) => element.canPlayType(mime),
    isTypeSupported: (mime) => source?.isTypeSupported(mime) ?? false,
  };
}

function canPlay(env: ProbeEnv, mime: string): boolean {
  const answer = env.canPlayType(mime);
  return answer === 'probably' || answer === 'maybe';
}

async function answers(env: ProbeEnv, probe: ProbeType): Promise<boolean> {
  if (probe.key === 'transcode') {
    return (
      env.isTypeSupported(probe.mime) ||
      (probe.alt_mime !== null && env.canPlayType(probe.alt_mime) !== '')
    );
  }
  const { video, audio } = probe;
  if (video && env.decodingInfo) {
    try {
      const info = await env.decodingInfo({
        type: probe.decoding_type as MediaDecodingType,
        video: {
          contentType: video.content_type,
          width: video.width,
          height: video.height,
          bitrate: video.bitrate,
          framerate: video.framerate,
          ...(video.transfer_function
            ? { transferFunction: video.transfer_function as TransferFunction }
            : {}),
        },
        ...(audio ? { audio: { contentType: audio.content_type } } : {}),
      });
      return info.supported;
    } catch {
      // The configuration was refused (a TypeError): the coarser question still has an answer.
    }
  }
  return canPlay(env, probe.mime);
}

/** The keys of the served probes this browser says yes to, in the served order. */
export async function probeSupport(
  types: readonly ProbeType[],
  env: ProbeEnv = browserProbeEnv(),
): Promise<string[]> {
  const yes = await Promise.all(types.map((t) => answers(env, t)));
  return types.filter((_, i) => yes[i]).map((t) => t.key);
}

const readFromServer: PlaybackApi = { get: getPlayback, post: postPlayback };

/** The poll interval when a preparing plan serves none (INTERFACE 15.4: 2). */
const POLL_FALLBACK_S = 2;
/** The poll stops after this many times the video's duration, and never after more than the cap. */
const POLL_DURATION_FACTOR = 3;
const POLL_CAP_S = 30 * 60;
/** A transcode that is still preparing is reloaded after a fatal media error at most this often. */
const RELOAD_EVERY_MS = 30_000;

const PREPARED = new Set(['remux', 'transcode']);

function keyOf(mode: string): string {
  return mode === 'direct' ? 'original' : mode;
}

export class PlaybackController {
  plan = $state<PlaybackPlan | null>(null);
  /** `loading` until the first plan; `failed` when a request failed (see `error`). */
  status = $state<'idle' | 'loading' | 'ready' | 'failed'>('idle');
  error = $state<unknown>(null);
  /** Polling gave up; `note` still holds the last served sentence. */
  timedOut = $state(false);

  readonly #video: PlaybackOptions['video'];
  readonly #imageId: string;
  readonly #api: PlaybackApi;
  readonly #env: ProbeEnv | undefined;
  readonly #player: () => PlayerHandle | undefined;
  #supported: string[] = [];
  readonly #failed: string[] = [];
  readonly #posted: string[] = [];
  #ctrl = new AbortController();
  #timer: ReturnType<typeof setTimeout> | null = null;
  #deadline: number | null = null;
  #lastReload = Number.NEGATIVE_INFINITY;
  #destroyed = false;

  constructor(options: PlaybackOptions) {
    this.#video = options.video;
    this.#imageId = options.imageId;
    this.#api = options.api ?? readFromServer;
    this.#env = options.env;
    this.#player = options.player ?? (() => undefined);
  }

  /** The media element the plan mounts. */
  get media(): 'video' | 'hls' {
    return this.plan?.media === 'hls' ? 'hls' : 'video';
  }

  /** The address to play now, or null while nothing can play yet. */
  get src(): string | null {
    const p = this.plan;
    if (!p?.url) return null;
    const playable =
      p.state === 'ready' ||
      (p.mode === 'transcode' && p.state === 'preparing' && (p.ready_s ?? 0) > 0);
    return playable ? resolveApiUrl(p.url) : null;
  }

  /** Seconds the player may reach while a transcode is being prepared. */
  get clampTo(): number | null {
    const p = this.plan;
    return p?.mode === 'transcode' && p.state === 'preparing' ? (p.ready_s ?? 0) : null;
  }

  /** The served sentence for the state of the plan. */
  get note(): string {
    return this.plan?.note ?? '';
  }

  /** The served rule: a failed preparation may be asked again now. */
  get canRetry(): boolean {
    const p = this.plan;
    return !!p && PREPARED.has(p.mode) && p.state === 'failed' && p.can_retry;
  }

  /** Probes the browser and asks for the first plan. */
  async start(): Promise<void> {
    this.status = 'loading';
    this.#supported = await probeSupport(this.#video.probe_types, this.#env);
    if (this.#destroyed) return;
    await this.#ask();
  }

  /** The person pressed Retry: prepare again, repeat the failed request, or check again. */
  retry(): void {
    const p = this.plan;
    if (this.canRetry && p) {
      this.#posted.splice(
        0,
        this.#posted.length,
        ...this.#posted.filter((m) => m !== p.mode),
      );
      this.#deadline = null;
      this.timedOut = false;
      void this.#post(p.mode as PlaybackRequest['mode']);
    } else if (this.status === 'failed') {
      void this.#ask();
    } else if (this.timedOut) {
      this.#deadline = null;
      this.timedOut = false;
      void this.#ask();
    }
  }

  /** The player reported a media error; which code it was does not change what is tried next. */
  onfailed(): void {
    this.#mediaFailed();
  }

  /** The player has the file's metadata: a picture 0 wide where the file has one is a failure. */
  onmetadata(meta: { duration: number; videoWidth: number }): void {
    if (meta.videoWidth === 0 && (this.#video.width ?? 0) > 0) this.#mediaFailed();
  }

  /** Stops every request and timer (leaving the page). */
  destroy(): void {
    this.#destroyed = true;
    this.#renew();
  }

  #renew(): AbortController {
    this.#ctrl.abort();
    if (this.#timer !== null) clearTimeout(this.#timer);
    this.#timer = null;
    return (this.#ctrl = new AbortController());
  }

  #mediaFailed(): void {
    const p = this.plan;
    if (!p || this.src === null || this.#destroyed) return;
    if (p.mode === 'transcode' && p.state === 'preparing') {
      const now = Date.now();
      if (now - this.#lastReload < RELOAD_EVERY_MS) return;
      this.#lastReload = now;
      this.#player()?.reload();
      return;
    }
    const key = keyOf(p.mode);
    if (this.#failed.includes(key)) return;
    this.#failed.push(key);
    void this.#ask();
  }

  async #ask(): Promise<void> {
    const ctrl = this.#renew();
    const query = { supported: this.#supported, failed: [...this.#failed] };
    try {
      const next = await this.#api.get(this.#imageId, query, ctrl.signal);
      if (!ctrl.signal.aborted) this.#apply(next);
    } catch (e) {
      this.#requestFailed(e, ctrl);
    }
  }

  async #post(mode: PlaybackRequest['mode']): Promise<void> {
    const ctrl = this.#renew();
    if (!this.#posted.includes(mode)) this.#posted.push(mode);
    try {
      const next = await this.#api.post(this.#imageId, { mode }, ctrl.signal);
      if (!ctrl.signal.aborted) this.#apply(next);
    } catch (e) {
      this.#requestFailed(e, ctrl);
    }
  }

  #requestFailed(e: unknown, ctrl: AbortController): void {
    if (ctrl.signal.aborted) return;
    this.error = e;
    this.status = 'failed';
  }

  #apply(next: PlaybackPlan): void {
    this.plan = next;
    this.status = 'ready';
    this.error = null;
    this.timedOut = false;
    if (next.state !== 'preparing') this.#deadline = null;
    if (!PREPARED.has(next.mode)) return;
    const mode = next.mode as PlaybackRequest['mode'];
    const startsOrRecords = next.state === 'not_started' || next.state === 'ready';
    if (startsOrRecords && !this.#posted.includes(mode)) void this.#post(mode);
    else if (next.state === 'preparing') this.#schedulePoll(next);
  }

  #schedulePoll(current: PlaybackPlan): void {
    const boundS = Math.min(
      (current.duration_s ?? POLL_CAP_S) * POLL_DURATION_FACTOR,
      POLL_CAP_S,
    );
    this.#deadline ??= Date.now() + boundS * 1000;
    if (Date.now() >= this.#deadline) {
      this.timedOut = true;
      return;
    }
    const delayMs = (current.retry_after_s ?? POLL_FALLBACK_S) * 1000;
    this.#timer = setTimeout(() => void this.#ask(), delayMs);
  }
}
