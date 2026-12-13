/**
 * The privacy settings of a project (`GET` and `PUT {P}/privacy`).
 *
 * Thin: the draft is the served plate mode, days and the six display choices; a save sends the
 * whole row with the revision last read, and every refusal is shown as the server worded it.
 * Nothing here knows which modes exist, what the ceiling is or whether a choice is allowed: the
 * screen reads those from the served settings.
 */
import { getPrivacy, putPrivacy } from '$lib/api_privacy';
import { apiErrorText, structuredDetail } from '$lib/api_errors';
import type { PrivacySettings, SurfaceActions } from '$contracts/ts/libraryWire';

export type PrivacySubject = 'faces' | 'plates';
export type PrivacySurface = keyof SurfaceActions;

export interface PrivacyDeps {
  get: (signal?: AbortSignal) => Promise<PrivacySettings>;
  put: typeof putPrivacy;
}

const DEFAULT_DEPS: PrivacyDeps = { get: getPrivacy, put: putPrivacy };

const SURFACES: readonly PrivacySurface[] = ['in_app', 'shares', 'exports'];

export function createPrivacyController(deps: PrivacyDeps = DEFAULT_DEPS) {
  let settings = $state<PrivacySettings | null>(null);
  let loading = $state(false);
  let error = $state<string | null>(null);
  let saving = $state(false);
  let saveError = $state<string | null>(null);
  let conflict = $state(false);
  let mode = $state('');
  let retention = $state('');
  let faces = $state<SurfaceActions>({ in_app: '', shares: '', exports: '' });
  let plates = $state<SurfaceActions>({ in_app: '', shares: '', exports: '' });
  let abort: AbortController | null = null;

  const days = (): number | null => (retention.trim() !== '' ? Number(retention) : null);
  const dirty = $derived(
    settings !== null &&
      (mode !== settings.plate_mode ||
        days() !== settings.raw_retention_days ||
        SURFACES.some(
          (s) => faces[s] !== settings!.faces[s] || plates[s] !== settings!.plates[s],
        )),
  );

  function adopt(next: PrivacySettings): void {
    settings = next;
    mode = next.plate_mode;
    retention = next.raw_retention_days == null ? '' : String(next.raw_retention_days);
    faces = { ...next.faces };
    plates = { ...next.plates };
  }

  return {
    get settings() {
      return settings;
    },
    get loading() {
      return loading;
    },
    get error() {
      return error;
    },
    get saving() {
      return saving;
    },
    get saveError() {
      return saveError;
    },
    get conflict() {
      return conflict;
    },
    get dirty() {
      return dirty;
    },
    get mode() {
      return mode;
    },
    set mode(next: string) {
      mode = next;
    },
    get retention() {
      return retention;
    },
    set retention(next: string) {
      retention = next;
    },
    action(subject: PrivacySubject, surface: PrivacySurface): string {
      return (subject === 'faces' ? faces : plates)[surface];
    },
    setAction(subject: PrivacySubject, surface: PrivacySurface, value: string): void {
      if (subject === 'faces') faces = { ...faces, [surface]: value };
      else plates = { ...plates, [surface]: value };
    },

    /** Read the settings; a failed read leaves none on screen. */
    async load(): Promise<void> {
      abort?.abort();
      abort = new AbortController();
      const mine = abort;
      loading = true;
      error = null;
      saveError = null;
      conflict = false;
      try {
        adopt(await deps.get(mine.signal));
      } catch (e) {
        if (mine.signal.aborted) return;
        settings = null;
        error = apiErrorText(e);
      } finally {
        if (abort === mine) loading = false;
      }
    },

    discard(): void {
      if (settings) adopt(settings);
      saveError = null;
      conflict = false;
    },

    /** Put the draft. False when nothing changed or the server refused it (`saveError` says why). */
    async save(): Promise<boolean> {
      if (!settings || !dirty) return false;
      saving = true;
      saveError = null;
      conflict = false;
      try {
        adopt(
          await deps.put({
            plate_mode: mode,
            raw_retention_days: days(),
            faces: { ...faces },
            plates: { ...plates },
            expected_revision: settings.revision,
          }),
        );
        return true;
      } catch (e) {
        saveError = apiErrorText(e);
        conflict = structuredDetail(e)?.error === 'revision_conflict';
        return false;
      } finally {
        saving = false;
      }
    },

    dispose(): void {
      abort?.abort();
    },
  };
}
