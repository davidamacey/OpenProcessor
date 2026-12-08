/**
 * The privacy mode of text on an object (`GET` and `PUT {P}/identity_text/policy`).
 *
 * Thin: the draft is the served mode and days; a save sends them with the revision last read, and
 * every refusal is shown as the server worded it. Nothing here knows which modes exist, what the
 * ceiling is or whether a mode is allowed: the page reads those from the served policy.
 */
import { getIdentityTextPolicy, putIdentityTextPolicy } from '$lib/api_identityText';
import { apiErrorText, structuredDetail } from '$lib/api_errors';
import type { IdentityTextPolicy } from '$contracts/ts/libraryWire';

export interface PolicyDeps {
  get: (signal?: AbortSignal) => Promise<IdentityTextPolicy>;
  put: typeof putIdentityTextPolicy;
}

const DEFAULT_DEPS: PolicyDeps = {
  get: getIdentityTextPolicy,
  put: putIdentityTextPolicy,
};

/** The mode that keeps what it reads: the only one the days apply to. */
const STORING_MODE = 'raw';

export function createPolicyController(deps: PolicyDeps = DEFAULT_DEPS) {
  let policy = $state<IdentityTextPolicy | null>(null);
  let loading = $state(false);
  let error = $state<string | null>(null);
  let saving = $state(false);
  let saveError = $state<string | null>(null);
  let conflict = $state(false);
  let mode = $state('');
  let retention = $state('');
  let abort: AbortController | null = null;

  const days = (): number | null =>
    mode === STORING_MODE && retention.trim() !== '' ? Number(retention) : null;
  const dirty = $derived(
    policy !== null &&
      (mode !== policy.mode ||
        (mode === STORING_MODE && days() !== policy.raw_retention_days)),
  );

  function adopt(next: IdentityTextPolicy): void {
    policy = next;
    mode = next.mode;
    retention = next.raw_retention_days == null ? '' : String(next.raw_retention_days);
  }

  return {
    get policy() {
      return policy;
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

    /** Read the policy; a failed read leaves no policy on screen. */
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
        policy = null;
        error = apiErrorText(e);
      } finally {
        if (abort === mine) loading = false;
      }
    },

    discard(): void {
      if (policy) adopt(policy);
      saveError = null;
      conflict = false;
    },

    /** Put the draft. False when nothing changed or the server refused it (`saveError` says why). */
    async save(): Promise<boolean> {
      if (!policy || !dirty) return false;
      saving = true;
      saveError = null;
      conflict = false;
      try {
        adopt(
          await deps.put({
            mode,
            raw_retention_days: days(),
            expected_revision: policy.revision,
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
