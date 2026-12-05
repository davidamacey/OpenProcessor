/**
 * The signed-in person's interface preferences, read from the server once and written back when
 * they change, so a choice made on one device is the one every other device shows. Never
 * `localStorage`: the server is the only place they live.
 *
 * `preview` changes what the screen shows at once without saving (a slider on its way); `commit`
 * keeps the change and saves it. A save the server refuses puts the keys back where the server has
 * them and says why. Only the keys of a change are written, so two devices changing two keys both
 * land.
 */
import type { UiPreferences } from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import {
  getUiPreferences,
  patchUiPreferences,
  type UiPreferencesChange,
} from '$lib/api_uiPreferences';
import { DEFAULT_RUNG } from '$lib/library/tileLadder';
import { toastStore } from '$stores/toast.svelte';

const defaults = (): UiPreferences => ({
  tile_size: {
    timeline: DEFAULT_RUNG,
    search: DEFAULT_RUNG,
    collections: DEFAULT_RUNG,
    people: DEFAULT_RUNG,
    duplicates: DEFAULT_RUNG,
    workspace: DEFAULT_RUNG,
  },
  sidebar: { collapsed_groups: [] },
});

type Areas = keyof UiPreferencesChange;

/** Writes `change` over `target`, one key at a time. */
function apply(target: UiPreferences, change: UiPreferencesChange): void {
  for (const area of Object.keys(change) as Areas[]) {
    Object.assign(target[area], change[area]);
  }
}

/** The keys of `change` with the values `from` holds: what undoes it. */
function undo(from: UiPreferences, change: UiPreferencesChange): UiPreferencesChange {
  const back: Record<string, Record<string, unknown>> = {};
  for (const area of Object.keys(change) as Areas[]) {
    back[area] = {};
    for (const key of Object.keys(change[area]!)) {
      back[area]![key] = (from[area] as unknown as Record<string, unknown>)[key];
    }
  }
  return back as UiPreferencesChange;
}

class UiPreferencesStore {
  value = $state<UiPreferences>(defaults());
  loaded = $state(false);
  // What the server has: where a refused save goes back to.
  #saved: UiPreferences = defaults();
  #inflight: Promise<void> | null = null;
  #writes: Promise<void> = Promise.resolve();

  /** Reads the preferences once; a failed read leaves the defaults, and the next call tries again. */
  load(): Promise<void> {
    if (this.loaded) return Promise.resolve();
    this.#inflight ??= (async () => {
      try {
        const got = await getUiPreferences();
        this.#saved = structuredClone(got);
        this.value = structuredClone(got);
        this.loaded = true;
      } catch {
        // A preference: the screens draw their defaults and keep working.
      } finally {
        this.#inflight = null;
      }
    })();
    return this.#inflight;
  }

  /** The screen follows `change` now; nothing is saved. */
  preview(change: UiPreferencesChange): void {
    apply(this.value, change);
  }

  /** Keeps `change` and saves it. */
  commit(change: UiPreferencesChange): Promise<void> {
    apply(this.value, change);
    const body = structuredClone($state.snapshot(change)) as UiPreferencesChange;
    this.#writes = this.#writes.then(async () => {
      try {
        await patchUiPreferences(body);
        apply(this.#saved, body);
      } catch (e) {
        apply(this.value, undo(this.#saved, body));
        toastStore.error(`The setting could not be saved: ${apiErrorText(e)}`);
      }
    });
    return this.#writes;
  }

  /** For tests and a sign-out: back to the defaults, unloaded. */
  reset(): void {
    this.value = defaults();
    this.#saved = defaults();
    this.loaded = false;
    this.#inflight = null;
    this.#writes = Promise.resolve();
  }
}

export const uiPreferencesStore = new UiPreferencesStore();
