<script lang="ts">
  /**
   * Download the selected photos as a zip of their originals. The person chooses what the copies
   * say about where the photos were taken (never more than the library's location policy
   * allows) and whether each photo gets a sidecar file. Starting makes one zip per part of the
   * selection; the dialog follows each to its download link. The library itself is not changed.
   */
  import { untrack } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { LibrarySelection } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getLocationPolicy, postZipExport } from '$lib/api_libraryTidy';
  import ExportStatus from './ExportStatus.svelte';
  import { allowedChoices, type ZipChoice } from './zipChoices';

  interface Props {
    /** The selection, as the grid holds it. */
    parts: LibrarySelection[];
    onclose: () => void;
  }
  let { parts, onclose }: Props = $props();

  let policy = $state<'loading' | 'ready' | 'failed'>('loading');
  let policyError = $state<unknown>(null);
  let choices = $state.raw<ZipChoice[]>([]);
  let location = $state('');
  let sidecars = $state(false);
  let starting = $state(false);
  let error = $state<string | null>(null);
  let exportIds = $state.raw<string[]>([]);
  let attempt = $state(0);

  $effect(() => {
    void attempt;
    const ctrl = new AbortController();
    untrack(() => (policy = 'loading'));
    getLocationPolicy(ctrl.signal).then(
      (got) => {
        choices = allowedChoices(got.location_policy);
        location = choices[0]?.value ?? '';
        policy = 'ready';
      },
      (e) => {
        if (ctrl.signal.aborted) return;
        policyError = e;
        policy = 'failed';
      },
    );
    return () => ctrl.abort();
  });

  const chosen = $derived(choices.find((c) => c.value === location));

  async function start(): Promise<void> {
    if (starting || !location) return;
    starting = true;
    error = null;
    try {
      const ids: string[] = [];
      for (const selection of parts) {
        const job = await postZipExport({
          selection,
          location: location as ZipChoice['value'],
          sidecars,
        });
        ids.push(job.id);
      }
      exportIds = ids;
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

  {#if exportIds.length > 0}
    <div class="flex flex-col gap-3">
      {#each exportIds as id (id)}
        <ExportStatus exportId={id} />
      {/each}
    </div>
    <div class="mt-4 flex justify-end">
      <Button class="touch:min-h-11" data-testid="zip-close" onclick={onclose}>
        Close
      </Button>
    </div>
  {:else if policy === 'loading'}
    <div data-testid="zip-loading"><Skeleton lines={3} /></div>
  {:else if policy === 'failed'}
    <ErrorState
      title="The location policy did not load"
      error={policyError}
      onretry={() => attempt++}
    />
  {:else}
    <div class="flex flex-col gap-4">
      <div class="flex flex-col gap-1">
        <Segmented
          label="Location in the copies"
          showLabel
          orientation="vertical"
          value={location}
          options={choices.map((c) => ({ value: c.value, label: c.label }))}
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
        data-testid="zip-start"
        onclick={() => void start()}
      >
        Make the zip
      </Button>
    </div>
  {/if}
</Modal>
