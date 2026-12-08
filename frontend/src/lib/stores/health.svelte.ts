/**
 * HealthStore — polls the GLOBAL {globalApi()}/health every 15s for the
 * top-bar notice (shown only when the API is down or degraded) and the System status page,
 * and the project-SCOPED {scoped()}/health
 * alongside it to keep `regionProfileStore` (and any other project
 * facts) fresh (P1 projects cutover — see CLAUDE.md "Health split").
 * The notice only ever reflects the global read: a project-scoped outage
 * (e.g. this project's OpenSearch indexes) shouldn't have to also poll
 * a second global-shaped source for "is the API up at all".
 *
 * Polling auto-stops when the tab is hidden (Page Visibility API) and
 * resumes on focus. A 404/503/network failure flips `ok` to false; the next
 * successful poll restores it.
 */

import { apiErrorText } from '$lib/api_errors';
import { getGlobalHealth, getHealth } from '$lib/api_stats';
import { onProjectChange } from '$lib/projectChange';
import { RefCountedRun } from '$lib/stores/refCountedRun';
import type { ApiHealth, GlobalHealth } from '$lib/types_health';
import { regionProfileStore } from '$stores/regionProfile.svelte';

const POLL_INTERVAL_MS = 15_000;

class HealthStore {
  health = $state<GlobalHealth | null>(null);
  scopedHealth = $state<ApiHealth | null>(null);
  ok = $state<boolean>(false);
  lastChecked = $state<number | null>(null);
  error = $state<string | null>(null);

  #timer: ReturnType<typeof setInterval> | null = null;
  #abort: AbortController | null = null;
  #run = new RefCountedRun({
    isRunning: () => this.#timer !== null,
    start: () => this.#start(),
    stop: () => this.#stop(),
  });

  acquire(): () => void {
    return this.#run.acquire();
  }

  #start(): void {
    if (typeof window === 'undefined') return;
    void this.poll();
    this.#timer = setInterval(() => void this.poll(), POLL_INTERVAL_MS);
    document.addEventListener('visibilitychange', this.#onVis);
  }

  #stop(): void {
    if (this.#timer) clearInterval(this.#timer);
    this.#timer = null;
    this.#abort?.abort();
    this.#abort = null;
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.#onVis);
    }
  }

  /** Project switch: the scoped half of the poll is per project. Drops
   *  it and, while the poll is running, re-polls at once (which aborts
   *  the previous project's in-flight read). */
  resetForProjectChange(): void {
    this.scopedHealth = null;
    if (this.#timer) void this.poll();
  }

  #onVis = (): void => {
    if (document.visibilityState === 'visible') void this.poll();
  };

  async poll(): Promise<void> {
    this.#abort?.abort();
    const ctrl = new AbortController();
    this.#abort = ctrl;
    try {
      const h = await getGlobalHealth(ctrl.signal);
      this.health = h;
      // Only 'down' or a network error surfaces the red banner: 'degraded'
      // means a non-critical dependency (e.g. the VLM) is intermittent
      // and labeling still works.
      this.ok = h?.status === 'ok' || h?.status === 'degraded';
      this.error = null;
    } catch (e) {
      if ((e as Error)?.name === 'AbortError') return;
      this.ok = false;
      this.error = apiErrorText(e);
    } finally {
      this.lastChecked = Date.now();
    }
    // Project-scoped health, alongside the global read above — feeds
    // regionProfileStore/any project facts. A failure here is silent:
    // the scoped-health poll only ever refreshes facts the app already
    // has a fallback for (see regionProfileStore's own unknown/changed
    // handling), and shouldn't flip the global API-down chip.
    try {
      const sh = await getHealth(ctrl.signal);
      this.scopedHealth = sh;
      regionProfileStore.observe(sh.region_profile);
    } catch {
      // ignore — the global poll above already recorded chip state
    }
  }
}

export interface HealthNotice {
  /** `down`: the API cannot be used; `degraded`: it answers but something it needs is missing. */
  level: 'down' | 'degraded';
  /** Short, for the top bar. */
  label: string;
  /** The served reason, for the tooltip. */
  detail: string;
}

/**
 * What the top bar tells the person about the API, or null when there is nothing to say: a
 * healthy API shows no indicator at all. Before the first poll settles there is no evidence either
 * way, so nothing is claimed. Only what stops the app working is a notice: the optional VLM being
 * unreachable (the deployment's `degraded` when no VLM is set up) is shown on System status, not
 * in the bar.
 */
export function healthNotice(
  state: {
    ok: boolean;
    lastChecked: number | null;
    error: string | null;
    health: GlobalHealth | null;
  },
  where: string,
): HealthNotice | null {
  if (state.lastChecked === null) return null;
  if (!state.ok) {
    return state.health && !state.error
      ? {
          level: 'down',
          label: 'API down',
          detail: `The API at ${where} answers that it is down.`,
        }
      : {
          level: 'down',
          label: 'API unreachable',
          detail: `Cannot reach the API at ${where}: ${state.error ?? 'no response'}`,
        };
  }
  const triton = state.health?.triton;
  if (triton && !triton.reachable) {
    return {
      level: 'degraded',
      label: 'Inference server unreachable',
      detail: triton.detail ?? `The API at ${where} cannot reach its inference server.`,
    };
  }
  return null;
}

export const healthStore = new HealthStore();
onProjectChange(() => healthStore.resetForProjectChange());
