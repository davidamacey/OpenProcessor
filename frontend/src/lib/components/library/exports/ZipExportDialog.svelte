<script lang="ts">
  /**
   * Download the selected photos as one zip of their originals. The server serves the location
   * choices (never more than the library's location policy allows, the others shown but off with
   * the reason), the size of the zip before it starts and any refusal; the person chooses what the
   * copies say about where the photos were taken, whether each photo gets a sidecar file, whether the
   * photo's own title, keywords, rating and the like are written into each copy and whether a camera
   * RAW file gets a sidecar for them (the RAW itself is never changed). "Only the picture" writes no
   * tag and no sidecar, so the two tag options say so and are off while it is chosen. The library
   * itself is not changed.
   * The zip started last in this tab is shown again when the dialog is opened on the same
   * photos, and stays reachable above the choices for other photos.
   */
  import { untrack } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { LibrarySelection, ZipEstimate } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getZipEstimate, postZipExport } from '$lib/api_libraryTidy';
  import { keepMadeFile, madeFile } from '$lib/library/madeFiles';
  import ExportStatus from './ExportStatus.svelte';

  interface Props {
    /** The selection, as the grid holds it. */
    parts: LibrarySelection[];
    onclose: () => void;
  }
  let { parts, onclose }: Props = $props();

  let estimate = $state.raw<ZipEstimate | null>(null);
  let loadError = $state<unknown>(null);
  let location = $state('');
  let sidecars = $state(false);
  let embedTags = $state(true);
  let rawSidecars = $state(true);
  let starting = $state(false);
  let error = $state<string | null>(null);
  interface Made {
    export_id: string;
    photos: string;
  }
  const photos = untrack(() => JSON.stringify(parts));
  const made = madeFile<Made>('zip');
  let exportId = $state<string | null>(made?.photos === photos ? made.export_id : null);
  let earlierId = $state(made && made.photos !== photos ? made.export_id : null);
  let attempt = $state(0);

  $effect(() => {
    void attempt;
    if (exportId !== null) return;
    const ctrl = new AbortController();
    untrack(() => {
      estimate = null;
      loadError = null;
    });
    getZipEstimate(parts, ctrl.signal).then(
      (got) => {
        estimate = got;
        location = got.choices.find((c) => c.allowed)?.value ?? '';
      },
      (e) => {
        if (!ctrl.signal.aborted) loadError = e;
      },
    );
    return () => ctrl.abort();
  });

  const chosen = $derived(estimate?.choices.find((c) => c.value === location));
  const stripped = $derived(location === 'strip');
  const canStart = $derived(
    estimate !== null && estimate.refusal === null && location !== '',
  );

  function forget(): void {
    keepMadeFile('zip', null);
    exportId = null;
    earlierId = null;
  }

  async function start(): Promise<void> {
    if (starting || !canStart) return;
    starting = true;
    error = null;
    try {
      const job = await postZipExport({
        parts,
        location: location as 'keep' | 'coarse' | 'drop' | 'strip',
        sidecars,
        embed_tags: embedTags,
        raw_sidecars: rawSidecars,
      });
      exportId = job.id;
      earlierId = null;
      keepMadeFile('zip', { export_id: job.id, photos });
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      starting = false;
    }
  }
</script>

<Modal
  label="Download as zip"
  onclose={starting ? undefined : onclose}
  panelClass="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
  data-testid="zip-dialog"
>
  <h2 class="text-title font-semibold text-fg-1">Download as zip</h2>
  <p class="mt-1 mb-4 text-meta text-fg-2">
    Make one zip of the original files of the selected photos. Your library is not
    changed.
  </p>

  {#if exportId !== null}
    <ExportStatus {exportId} ongone={forget} />
    <div class="mt-4 flex flex-wrap justify-end gap-2">
      <Button class="touch:min-h-11" data-testid="zip-again" onclick={forget}>
        Make another zip
      </Button>
      <Button class="touch:min-h-11" data-testid="zip-close" onclick={onclose}>
        Close
      </Button>
    </div>
  {:else if loadError}
    <ErrorState
      title="The zip could not be sized"
      error={loadError}
      onretry={() => attempt++}
    />
  {:else if estimate === null}
    <div data-testid="zip-loading"><Skeleton lines={3} /></div>
  {:else}
    <div class="flex flex-col gap-4">
      {#if earlierId !== null}
        <div class="flex flex-col gap-1" data-testid="zip-earlier">
          <p class="text-meta text-fg-2">The zip you made last</p>
          <ExportStatus exportId={earlierId} ongone={forget} />
        </div>
      {/if}
      <div class="flex flex-col gap-1">
        <Segmented
          label="Location in the copies"
          showLabel
          orientation="vertical"
          value={location}
          options={estimate.choices.map((c) => ({
            value: c.value,
            label: c.label,
            disabled: !c.allowed,
            title: c.reason ?? undefined,
          }))}
          onchange={(v) => (location = v)}
        />
        {#if chosen}
          <p class="text-meta text-fg-2" data-testid="zip-location-help">{chosen.help}</p>
        {/if}
      </div>
      <label class="flex items-start gap-3 text-body text-fg-1 touch:min-h-11">
        <input
          type="checkbox"
          class="mt-1"
          bind:checked={sidecars}
          data-testid="zip-sidecars"
        />
        <span>
          Add a sidecar file beside each photo
          <span class="block text-meta text-fg-2">
            A small file that holds the photo's title, keywords and place for other
            programs.
          </span>
        </span>
      </label>
      <label class="flex items-start gap-3 text-body text-fg-1 touch:min-h-11">
        <input
          type="checkbox"
          class="mt-1"
          bind:checked={embedTags}
          disabled={stripped}
          data-testid="zip-embed-tags"
        />
        <span>
          Write the title, keywords, rating and time into each copy
          <span class="block text-meta text-fg-2" data-testid="zip-embed-help">
            {stripped
              ? 'Only the picture writes no tag.'
              : 'Your export template and, if your privacy settings allow, the names of the people are written too. Your original files are not changed.'}
          </span>
        </span>
      </label>
      <label class="flex items-start gap-3 text-body text-fg-1 touch:min-h-11">
        <input
          type="checkbox"
          class="mt-1"
          bind:checked={rawSidecars}
          disabled={stripped}
          data-testid="zip-raw-sidecars"
        />
        <span>
          Add a sidecar file beside each camera RAW file
          <span class="block text-meta text-fg-2">
            A RAW file is never changed, so its tags go in a small file next to it.
          </span>
        </span>
      </label>
      <p
        class="text-body {estimate.refusal ? 'text-danger-text' : 'text-fg-1'}"
        role={estimate.refusal ? 'alert' : undefined}
        data-testid="zip-estimate"
      >
        {estimate.sentence}
      </p>
    </div>
    {#if error}
      <p class="mt-3 text-body text-danger-text" role="alert" data-testid="zip-error">
        {error}
      </p>
    {/if}
    <div class="mt-4 flex flex-wrap justify-end gap-2">
      <Button
        class="touch:min-h-11"
        disabled={starting}
        data-testid="zip-cancel"
        onclick={onclose}
      >
        Cancel
      </Button>
      <Button
        variant="primary"
        icon="download"
        class="touch:min-h-11"
        loading={starting}
        disabled={!canStart}
        data-testid="zip-start"
        onclick={() => void start()}
      >
        Make the zip
      </Button>
    </div>
  {/if}
</Modal>
