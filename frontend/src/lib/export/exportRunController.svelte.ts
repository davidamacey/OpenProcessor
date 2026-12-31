/**
 * /export's YOLO export run: the export options, the served export
 * status, the progress modal, and the status poll used only when the
 * backend reports the export still running. The owner calls `dispose()`
 * on teardown so no poll outlives the page.
 */
import { apiErrorText } from '$lib/api_errors';
import { exportStatus, exportYolo, previewExportYolo } from '$lib/api_export';
import { EXPORT_NO_ANSWER_TEXT, exportMayStillRun } from '$lib/export/exportNoAnswer';
import { splitExportClasses } from '$lib/export/exportDatasetRows';
import { ItemFilterState } from '$lib/itemFilter/itemFilterState.svelte';
import { nearDupStaleLevels } from '$lib/nearDup/staleRefusal';
import { createNearDupRefreshController } from '$lib/nearDup/nearDupRefreshController.svelte';
import { toastStore } from '$stores/toast.svelte';
import type { ExportPreview, ExportResult, ExportStatus } from '$lib/types_export';

export function downloadUrl(url: string, suggestedName: string): void {
  const a = document.createElement('a');
  a.href = url;
  a.download = suggestedName;
  a.target = '_blank';
  a.rel = 'noopener';
  document.body.appendChild(a);
  a.click();
  a.remove();
}

/** The finished (or still-running) synchronous export response as an `ExportStatus`. */
function statusFromResult(res: ExportResult): ExportStatus {
  return {
    status: res.status,
    last_run: res.finished_at ?? res.started_at ?? new Date().toISOString(),
    export_name: res.export_name ?? null,
    error: res.status === 'failed' ? (res.message ?? 'unknown error') : null,
    message: res.message ?? null,
    image_count: res.image_count ?? null,
    object_count: res.object_count ?? null,
    split_object_counts:
      (res.split_object_counts as ExportStatus['split_object_counts']) ?? null,
    require_fully_labeled_images: res.require_fully_labeled_images ?? null,
    unlabeled_items_on_exported_images: res.unlabeled_items_on_exported_images ?? null,
    images_with_unlabeled_items: res.images_with_unlabeled_items ?? null,
    images_dropped_not_fully_labeled: res.images_dropped_not_fully_labeled ?? null,
    skipped_items: res.skipped_items ?? null,
  };
}

/** `loadAll` re-reads the page's data after a finished export. */
export function createExportRunController(loadAll: () => Promise<void>) {
  let versionTag = $state<string>('');
  // OpenProcessor 4c9499a: opt-in — drop any exported image that still
  // has an unlabeled object on it, rather than teaching the detector to
  // treat that object as background.
  let requireFullyLabeled = $state<boolean>(false);
  let collapseNearDuplicates = $state<boolean>(false);
  // Optional: limit the export to the items a filter matches. Empty sends
  // no `item_filter` at all (the whole dataset).
  const exportFilter = new ItemFilterState();
  let exportRunning = $state<boolean>(false);
  let exportState = $state<ExportStatus | null>(null);
  let pollHandle: ReturnType<typeof setInterval> | null = null;
  let exportModalOpen = $state<boolean>(false);
  // Set when the build's request was not answered: the dialog says so instead of a result.
  let noAnswer = $state<string | null>(null);
  // The last build when it left images out: it is not current, so `exportState` (which the
  // server answers for the current export) does not describe it.
  let incomplete = $state<{ exportName: string | null; warning: string } | null>(null);
  let preview = $state<ExportPreview | null>(null);
  let previewError = $state<string | null>(null);
  let previewSeq = 0;
  const nearDup = createNearDupRefreshController();

  const exportClassSplit = $derived(
    splitExportClasses(exportState?.class_split_counts ?? []),
  );

  // The served pre-scan of `POST /export/yolo`: only an explicit `false`
  // blocks; `null` (the count failed) never does. Row-level refusals still
  // arrive as the export's own 422 and are rendered by `runExport`.
  const exportBlocked = $derived(exportState?.can_export === false);
  const blockingReasons = $derived(exportState?.blocking_reasons ?? []);

  function startPolling(): void {
    if (pollHandle) return;
    pollHandle = setInterval(async () => {
      try {
        const s = await exportStatus();
        exportState = s;
        if (s.status !== 'running' && s.status !== 'pending') {
          exportRunning = false;
          if (pollHandle) {
            clearInterval(pollHandle);
            pollHandle = null;
          }
          if (s.status === 'success') {
            toastStore.success(`Export complete: ${s.export_name ?? 'see manifest'}`);
            await loadAll();
          } else if (s.status === 'failed') {
            toastStore.error(`Export failed: ${s.error ?? 'unknown'}`);
          }
        }
      } catch (e) {
        toastStore.warn(`Status poll failed: ${apiErrorText(e)}`);
      }
    }, 5000);
  }

  // `POST {API_PREFIX}/export/yolo` is synchronous (see `ExportResult`'s
  // doc comment in `$lib/types` — the OpenProcessor handler `await`s the
  // export before responding, there is no queued-job ack) — the response
  // IS the finished export, not a "started" acknowledgement. Render its
  // own served `status` directly instead of assuming `running` and
  // polling; only fall back to polling when the backend itself reports
  // the job still `running`/`pending` (a future async backend, or a slow
  // one that didn't finish inline).
  async function runExport(): Promise<void> {
    exportRunning = true;
    exportModalOpen = true;
    noAnswer = null;
    incomplete = null;
    nearDup.clear();
    try {
      const res = await exportYolo({
        version_tag: versionTag.trim() || undefined,
        require_fully_labeled_images: requireFullyLabeled,
        collapse_near_duplicates: collapseNearDuplicates,
        item_filter: exportFilter.toBody(),
      });
      exportState = statusFromResult(res);
      if (res.status === 'running' || res.status === 'pending') {
        toastStore.info(`Export started: ${res.status}`);
        startPolling();
        return;
      }
      exportRunning = false;
      if (res.status === 'success') {
        if (res.images_not_copied) {
          incomplete = {
            exportName: res.export_name ?? null,
            warning: res.warning ?? '',
          };
          toastStore.warn(incomplete.warning);
        } else {
          toastStore.success(`Export complete: ${res.export_name ?? res.status}`);
        }
        // Bug 1: the "frozen multi-class export" card/registry download
        // buttons are gated on `hasMulticlassExport`, which only
        // `loadAll()` (re-fetching `{API_PREFIX}/export/datasets`) can
        // set — reload now instead of waiting for the user to hit Refresh.
        // loadAll() also re-fetches GET /export/status, which fills in
        // class_count/class_split_counts/group_key — fields the
        // synchronous POST response above doesn't carry.
        await loadAll();
      } else if (res.status === 'failed') {
        toastStore.error(`Export failed: ${res.message ?? 'unknown error'}`);
      } else {
        toastStore.info(`Export: ${res.status}`);
      }
    } catch (e) {
      exportRunning = false;
      // 409 near_dup_stale: only once a holdout is frozen; the panel names the stale levels.
      const levels = nearDupStaleLevels(e);
      if (levels) {
        exportModalOpen = false;
        nearDup.show(levels);
        return;
      }
      if (exportMayStillRun(e)) {
        noAnswer = EXPORT_NO_ANSWER_TEXT;
        toastStore.warn('The export has not answered yet.');
        return;
      }
      // Closed: the dialog would show the earlier export's status as this run's result.
      exportModalOpen = false;
      // 422 "nothing to export: <reason>" (e.g. require_fully_labeled_images
      // dropped every candidate image) surfaces via ApiError's detail text.
      toastStore.error(`Export failed: ${apiErrorText(e)}`);
    }
  }

  /** Re-reads the served counts for the current options; a stale answer is dropped. */
  async function refreshPreview(): Promise<void> {
    const seq = ++previewSeq;
    try {
      const res = await previewExportYolo({
        require_fully_labeled_images: requireFullyLabeled,
        collapse_near_duplicates: collapseNearDuplicates,
        item_filter: exportFilter.toBody(),
      });
      if (seq !== previewSeq) return;
      preview = res;
      previewError = null;
      if (nearDup.stale.length > 0 && !nearDup.busy) nearDup.clear();
    } catch (e) {
      if (seq !== previewSeq) return;
      // The page shows the backend's own refusal (409 near_dup_stale names the stale levels and
      // offers the run that clears them), never a count the export would not honour.
      preview = null;
      const levels = nearDupStaleLevels(e);
      if (levels) {
        previewError = null;
        nearDup.show(levels);
      } else previewError = apiErrorText(e);
    }
  }

  function closeExportModal(): void {
    if (exportRunning) return;
    exportModalOpen = false;
  }

  function dispose(): void {
    nearDup.dispose();
    if (pollHandle) clearInterval(pollHandle);
    pollHandle = null;
  }

  return {
    get versionTag() {
      return versionTag;
    },
    set versionTag(v: string) {
      versionTag = v;
    },
    get collapseNearDuplicates() {
      return collapseNearDuplicates;
    },
    set collapseNearDuplicates(v: boolean) {
      collapseNearDuplicates = v;
    },
    get requireFullyLabeled() {
      return requireFullyLabeled;
    },
    set requireFullyLabeled(v: boolean) {
      requireFullyLabeled = v;
    },
    exportFilter,
    nearDup,
    get preview() {
      return preview;
    },
    get previewError() {
      return previewError;
    },
    refreshPreview,
    get exportRunning() {
      return exportRunning;
    },
    get exportState() {
      return exportState;
    },
    set exportState(v: ExportStatus | null) {
      exportState = v;
    },
    get exportModalOpen() {
      return exportModalOpen;
    },
    get noAnswer() {
      return noAnswer;
    },
    get incomplete() {
      return incomplete;
    },
    get exportClassSplit() {
      return exportClassSplit;
    },
    get exportBlocked() {
      return exportBlocked;
    },
    get blockingReasons() {
      return blockingReasons;
    },
    runExport,
    closeExportModal,
    dispose,
  };
}

export type ExportRunController = ReturnType<typeof createExportRunController>;
