<script lang="ts">
  /**
   * Turns the document into a file. Before the press it says what the profile makes (the profile's
   * own description), lists the photos that will print soft or low with a link to each, and
   * refuses while a photo can no longer be printed, with a link to its page. After the press it
   * shows the export's progress, then its size, pages and download link, or the served reason it
   * failed. Every sentence about a photo or a refusal is the server's.
   */
  import { onDestroy, onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import type { PrintDocument, PrintProfile } from '$contracts/ts/libraryWire';
  import { getPrintProfiles } from '$lib/api_libraryPrints';
  import { plural } from '$lib/format/plural';
  import OutputStatus from './OutputStatus.svelte';
  import { PrintExport } from './printExport.svelte';

  interface Props {
    doc: PrintDocument;
    /** Takes the editor to a page, and a photo on it when one is named. */
    onjump: (pageId: string, slotId: string | null) => void;
  }
  let { doc, onjump }: Props = $props();

  // The route keys the editor by the document, so the id never changes under this panel.
  // svelte-ignore state_referenced_locally
  const run = new PrintExport(doc.print_id, doc.output);
  onDestroy(() => run.close());

  let profile = $state.raw<PrintProfile | null>(null);
  onMount(() => {
    const ctrl = new AbortController();
    getPrintProfiles(ctrl.signal)
      .then(
        (p) =>
          (profile = p.profiles.find((x) => x.profile_id === doc.profile_id) ?? null),
      )
      .catch(() => {});
    return () => ctrl.abort();
  });

  interface Place {
    pageId: string;
    slotId: string;
    page: number;
    photo: number;
    words: string | null;
  }
  const places = $derived(
    doc.pages.flatMap((p, pi) =>
      p.slots.map((s, si): Place & { level: string | null; stale: boolean } => ({
        pageId: p.page_id,
        slotId: s.slot_id,
        page: pi + 1,
        photo: si + 1,
        words: s.ppi_words,
        level: s.ppi_level,
        stale: s.stale,
      })),
    ),
  );
  const stale = $derived(places.filter((p) => p.stale));
  const levels = $derived(
    (['soft', 'low'] as const).map((level) => ({
      level,
      items: places.filter((p) => p.level === level && !p.stale),
    })),
  );
  const refusal = $derived(
    stale.length === 0
      ? undefined
      : `${plural(stale.length, 'photo')} can no longer be printed. Swap them first.`,
  );
</script>

<section
  class="flex flex-col gap-3 rounded-card border border-line bg-surface-1 p-4"
  aria-labelledby="export-heading"
  data-testid="export-panel"
>
  <h2 id="export-heading" class="text-title font-semibold text-fg-1">Export</h2>
  {#if profile}
    <p class="text-body text-fg-2" data-testid="export-profile">
      <span class="font-medium text-fg-1">{profile.title}.</span>
      {profile.description}
    </p>
  {/if}

  {#each levels as { level, items } (level)}
    {#if items.length > 0}
      <div data-testid="export-{level}">
        <p class="text-body text-fg-1">
          {plural(items.length, 'photo')}: {items[0]!.words}
        </p>
        <ul class="mt-1 flex flex-wrap gap-2">
          {#each items as item (item.slotId)}
            <li>
              <button
                type="button"
                class="btn btn-sm touch:min-h-11"
                onclick={() => onjump(item.pageId, item.slotId)}
                data-testid="export-jump"
              >
                Page {item.page}, photo {item.photo}
              </button>
            </li>
          {/each}
        </ul>
      </div>
    {/if}
  {/each}

  {#if stale.length > 0}
    <div data-testid="export-stale-list">
      <p class="text-body text-danger-text">{refusal}</p>
      <ul class="mt-1 flex flex-wrap gap-2">
        {#each stale as item (item.slotId)}
          <li>
            <button
              type="button"
              class="btn btn-sm touch:min-h-11"
              onclick={() => onjump(item.pageId, item.slotId)}
              data-testid="export-stale-jump"
            >
              Page {item.page}, photo {item.photo}
            </button>
          </li>
        {/each}
      </ul>
    </div>
  {/if}

  <div>
    <Button
      variant="primary"
      icon="download"
      class="touch:min-h-11"
      loading={run.active}
      disabled={stale.length > 0}
      disabledReason={refusal}
      onclick={() => void run.start()}
      data-testid="export-start"
    >
      Export
    </Button>
  </div>

  {#if run.error}
    <p class="text-body text-danger-text" role="alert" data-testid="export-error">
      {run.error}
    </p>
  {/if}
  {#if run.output}
    <OutputStatus output={run.output} revision={doc.revision} />
  {/if}
</section>
