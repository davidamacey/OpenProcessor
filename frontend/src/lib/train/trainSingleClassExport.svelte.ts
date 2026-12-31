/**
 * /train's single-class dataset export (the export-capable slot), gated
 * on the dataset controller's capability flag. Call during component
 * init (it registers effects).
 */
import { apiErrorText } from '$lib/api_errors';
import { exportSingleClass, exportSingleClassStatus } from '$lib/api_export';
import { EXPORT_NO_ANSWER_TEXT, exportMayStillRun } from '$lib/export/exportNoAnswer';
import { toastStore } from '$stores/toast.svelte';
import type { TrainDatasetController } from './trainDatasetController.svelte';

export function createTrainSingleClassExport(dataset: TrainDatasetController) {
  const datasetExportSpec = dataset.datasetExportSpec;

  // ---- Single-class dataset export (the export-capable slot) ------------
  // Built on demand via the active slot's `extras.datasetExport` spec,
  // through OpenProcessor's generic `POST /export/single_class`. Backend
  // is synchronous, so we just await it and surface the resulting dir +
  // counts. Only the four typed option controls below stay hand-written —
  // see the bakeoff-train genericization plan
  // §3.3/§3.4 for why generalizing them would produce a form builder with
  // exactly one form to build.
  let singleClassExporting = $state<boolean>(false);
  let singleClassExportMessage = $state<string | null>(null);
  // Export options. whole_frame = full source frame (deployment distribution);
  // item_crop = parent item crop with the region re-projected. 640 for a
  // fast pass, 1280 for the full run. collapse keeps one frame per near-duplicate group.
  let singleClassImageMode = $state<'whole_frame' | 'item_crop'>('whole_frame');
  let singleClassImgSize = $state<640 | 1280>(1280);
  let singleClassCollapse = $state<boolean>(false);
  // Optional N: sample at most this many positive (region-bearing) frames,
  // spread EVENLY across region clusters. Blank/0 == every positive. Lets us
  // build progressively larger dataset versions from the same labeled pool.
  let singleClassMaxPositives = $state<number | null>(null);

  async function refreshSingleClassExportStatus(): Promise<void> {
    try {
      if (!datasetExportSpec) return;
      const s = await exportSingleClassStatus(datasetExportSpec);
      dataset.singleClassExport = s.export_name
        ? { profile_name: s.profile_name, export_name: s.export_name }
        : null;
    } catch {
      // Non-fatal — the export just hasn't run yet.
    }
  }

  // Only ask for export status once the capability gate says the route
  // exists. Firing it unconditionally on mount would 404 on a backend
  // that doesn't advertise this export kind, and
  // refreshSingleClassExportStatus()'s bare `catch {}` would make that
  // invisible outside the network tab. Plain `let`, not `$state` — writing it must
  // not re-trigger this effect.
  let singleClassStatusRequested = false;
  $effect(() => {
    if (dataset.datasetExportAvailable && !singleClassStatusRequested) {
      singleClassStatusRequested = true;
      void refreshSingleClassExportStatus();
    }
  });

  async function runSingleClassExport(): Promise<void> {
    // Non-null: this handler only runs from a button inside
    // `{#if datasetExportAvailable && datasetExportSpec}`.
    const spec = datasetExportSpec!;
    singleClassExporting = true;
    singleClassExportMessage = null;
    try {
      const r = await exportSingleClass(spec, {
        image_mode: singleClassImageMode,
        img_max_side: singleClassImgSize,
        collapse_near_duplicates: singleClassCollapse,
        max_positive_images:
          singleClassMaxPositives && singleClassMaxPositives > 0
            ? singleClassMaxPositives
            : undefined,
      });
      // A build with images left out is not current: do not aim the run at it unasked.
      if (!r.images_not_copied) {
        dataset.singleClassExport = {
          profile_name: r.profile_name,
          export_name: r.export_name,
        };
      }
      // Refresh the picker so the new version shows up immediately.
      void dataset.refreshDataset();
      if (r.images_not_copied) {
        singleClassExportMessage = `${spec.label} ${r.export_name}: ${r.warning}`;
        toastStore.warn(`${spec.label}: images were left out`);
        return;
      }
      const pos = r.positive_images ?? '?';
      const bg = r.background_images ?? '?';
      singleClassExportMessage = `${spec.label} done — ${r.image_count} images (${pos} positives, ${bg} backgrounds), ${singleClassImageMode} @ ${singleClassImgSize}px${singleClassCollapse ? ', near-duplicates collapsed' : ''}. dataset_sha ${r.dataset_sha.slice(0, 12)}`;
      if (r.positives_zero_warning) {
        singleClassExportMessage +=
          ' Warning: zero positives — check labeling for this slot.';
      }
      toastStore.success(`${spec.label} complete`);
    } catch (e) {
      if (exportMayStillRun(e)) {
        singleClassExportMessage = EXPORT_NO_ANSWER_TEXT;
        toastStore.warn(`${spec.label} has not answered yet.`);
      } else {
        singleClassExportMessage = `${spec.label} failed: ${apiErrorText(e)}`;
        toastStore.error(`${spec.label} failed`);
      }
    } finally {
      singleClassExporting = false;
    }
  }

  return {
    get singleClassExporting() {
      return singleClassExporting;
    },
    get singleClassExportMessage() {
      return singleClassExportMessage;
    },
    get singleClassImageMode() {
      return singleClassImageMode;
    },
    set singleClassImageMode(v: 'whole_frame' | 'item_crop') {
      singleClassImageMode = v;
    },
    get singleClassImgSize() {
      return singleClassImgSize;
    },
    set singleClassImgSize(v: 640 | 1280) {
      singleClassImgSize = v;
    },
    get singleClassCollapse() {
      return singleClassCollapse;
    },
    set singleClassCollapse(v: boolean) {
      singleClassCollapse = v;
    },
    get singleClassMaxPositives() {
      return singleClassMaxPositives;
    },
    set singleClassMaxPositives(v: number | null) {
      singleClassMaxPositives = v;
    },
    runSingleClassExport,
  };
}

export type TrainSingleClassExport = ReturnType<typeof createTrainSingleClassExport>;
