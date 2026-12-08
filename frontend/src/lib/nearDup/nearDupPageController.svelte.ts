/**
 * The near-duplicate page: the per-level status and run history, a run start
 * that is followed to its end, and the paged groups of the chosen level and
 * purpose. Every figure is served; this module only holds the view state.
 */
import { apiErrorText } from '$lib/api_errors';
import {
  getNearDupStatus,
  listNearDupGroups,
  listNearDupRuns,
  startNearDupRun,
} from '$lib/api_nearDup';
import { followJob } from '$lib/jobs/followJob';
import type {
  NearDupGroupSummary,
  NearDupRunView,
  NearDupStatus,
} from '$contracts/ts/curationWire';
import type {
  NearDupLevel,
  NearDupPurpose,
  NearDupRunMode,
} from '$lib/nearDup/wireTypes';

const RUN_HISTORY = 10;
const GROUP_PAGE = 24;

export function createNearDupPageController() {
  let status = $state<NearDupStatus | null>(null);
  let runs = $state<NearDupRunView[]>([]);
  let loadError = $state<string | null>(null);
  let loading = $state(false);

  let level = $state<NearDupLevel>('image');
  let purpose = $state<NearDupPurpose>('dedup');
  let groups = $state<NearDupGroupSummary[]>([]);
  let nextCursor = $state<string | null>(null);
  let groupsLoaded = $state(false);
  let groupsLoading = $state(false);
  let groupsError = $state<string | null>(null);
  /** The next page failed; the groups read so far stay. */
  let groupsMoreError = $state<string | null>(null);
  let emptyReason = $state<string | null>(null);
  let emptyTitle = $state<string | null>(null);

  let busyLevel = $state<NearDupLevel | null>(null);
  let runMessage = $state<string | null>(null);
  let runError = $state<string | null>(null);

  let abort: AbortController | null = null;
  let groupsToken = 0;

  async function loadOverview(): Promise<void> {
    loading = true;
    loadError = null;
    abort ??= new AbortController();
    const signal = abort.signal;
    try {
      const [s, r] = await Promise.all([
        getNearDupStatus(signal),
        listNearDupRuns(undefined, RUN_HISTORY, signal),
      ]);
      status = s;
      runs = r.items;
    } catch (e) {
      if (!signal.aborted) loadError = apiErrorText(e);
    } finally {
      loading = false;
    }
  }

  /** Only the per-level status (the Gallery's Duplicates control reads no run history). */
  async function loadStatus(): Promise<void> {
    abort ??= new AbortController();
    const signal = abort.signal;
    try {
      status = await getNearDupStatus(signal);
      loadError = null;
    } catch (e) {
      if (!signal.aborted) loadError = apiErrorText(e);
    }
  }

  async function loadGroups(append = false): Promise<void> {
    if (append && (!nextCursor || groupsLoading)) return;
    const token = ++groupsToken;
    abort ??= new AbortController();
    const signal = abort.signal;
    groupsLoading = true;
    groupsError = null;
    groupsMoreError = null;
    const forLevel = level;
    try {
      const page = await listNearDupGroups(
        {
          level: forLevel,
          purpose,
          limit: GROUP_PAGE,
          ...(append && nextCursor ? { cursor: nextCursor } : {}),
        },
        signal,
      );
      if (token !== groupsToken) return;
      groups = append ? [...groups, ...page.items] : page.items;
      nextCursor = page.next_cursor;
      emptyReason = page.empty_reason;
      emptyTitle = page.empty_title;
      groupsLoaded = true;
    } catch (e) {
      if (token === groupsToken && !signal.aborted) {
        if (append) groupsMoreError = apiErrorText(e);
        else groupsError = apiErrorText(e);
      }
    } finally {
      if (token === groupsToken) groupsLoading = false;
    }
  }

  function showGroups(
    nextLevel: NearDupLevel,
    nextPurpose: NearDupPurpose,
  ): Promise<void> {
    level = nextLevel;
    purpose = nextPurpose;
    groups = [];
    nextCursor = null;
    groupsLoaded = false;
    return loadGroups();
  }

  /** Start a run of one level and follow its job; the served refusal (409) is shown as sent. */
  async function startRun(
    runLevel: NearDupLevel,
    mode: NearDupRunMode,
    reload: 'overview' | 'status' = 'overview',
  ): Promise<void> {
    if (busyLevel) return;
    busyLevel = runLevel;
    runError = null;
    runMessage = null;
    abort ??= new AbortController();
    const signal = abort.signal;
    try {
      const started = await startNearDupRun({ level: runLevel, mode }, signal);
      const done = await followJob(started.job_id, {
        signal,
        onUpdate: (job) => {
          runMessage = `${runLevel} level: ${job.status}`;
        },
      });
      if (done.status === 'completed') {
        runMessage = `${runLevel} level: groups rebuilt.`;
      } else {
        runMessage = null;
        runError = `${runLevel} level run ${done.status}${done.error_message ? `: ${done.error_message}` : ''}`;
      }
    } catch (e) {
      runMessage = null;
      if (!signal.aborted) runError = apiErrorText(e);
    } finally {
      busyLevel = null;
    }
    if (signal.aborted) return;
    if (reload === 'status') {
      await loadStatus();
      return;
    }
    await loadOverview();
    await showGroups(level, purpose);
  }

  function dispose(): void {
    abort?.abort();
    abort = null;
  }

  return {
    get status() {
      return status;
    },
    get runs() {
      return runs;
    },
    get loadError() {
      return loadError;
    },
    get loading() {
      return loading;
    },
    get level() {
      return level;
    },
    get purpose() {
      return purpose;
    },
    get groups() {
      return groups;
    },
    get hasMore() {
      return nextCursor !== null;
    },
    get groupsLoaded() {
      return groupsLoaded;
    },
    get groupsLoading() {
      return groupsLoading;
    },
    get groupsError() {
      return groupsError;
    },
    get groupsMoreError() {
      return groupsMoreError;
    },
    get emptyReason() {
      return emptyReason;
    },
    get emptyTitle() {
      return emptyTitle;
    },
    get busyLevel() {
      return busyLevel;
    },
    get runMessage() {
      return runMessage;
    },
    get runError() {
      return runError;
    },
    loadOverview,
    loadStatus,
    loadGroups,
    showGroups,
    startRun,
    dispose,
  };
}

export type NearDupPageController = ReturnType<typeof createNearDupPageController>;
