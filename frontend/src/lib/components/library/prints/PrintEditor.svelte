<script lang="ts">
  /**
   * The page editor of one document: its pages as they lie open (a spread, or one page on a
   * narrow screen), a strip of every page to jump to, and the photo being looked at. Everything
   * on a page is drawn from the geometry the server serves; the sentences (resolution levels,
   * warnings, refusals) are shown as sent.
   */
  import { onDestroy } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import PageStrip from './PageStrip.svelte';
  import PageView from './PageView.svelte';
  import { PrintDocumentState } from './printDocument.svelte';
  import SlotPanel from './SlotPanel.svelte';
  import { LAYOUT_BUSY } from './printWords';

  interface Props {
    printId: string;
  }
  let { printId }: Props = $props();

  const current = new PrintDocumentState();
  // The route keys this component by the document, so the id never changes under it.
  // svelte-ignore state_referenced_locally
  void current.open(printId);
  onDestroy(() => current.close());

  // The width the pages have to share. Before the first measure (and where nothing measures)
  // a desktop width is assumed so the first paint is not empty.
  const FALLBACK_WIDTH = 960;
  const NARROW_BELOW = 640;
  const GAP = 16;
  let stageWidth = $state(0);
  function measure(node: HTMLElement): { destroy: () => void } {
    stageWidth = node.clientWidth;
    if (typeof ResizeObserver === 'undefined') return { destroy: () => {} };
    const ro = new ResizeObserver(([entry]) => {
      if (entry) stageWidth = entry.contentRect.width;
    });
    ro.observe(node);
    return { destroy: () => ro.disconnect() };
  }
  const room = $derived(stageWidth > 0 ? stageWidth : FALLBACK_WIDTH);
  const narrow = $derived(room < NARROW_BELOW);
  const shown = $derived(
    narrow ? current.spread.filter((p) => p.page_id === current.pageId) : current.spread,
  );
  const pageWidth = $derived(
    Math.floor((room - GAP * (shown.length - 1)) / shown.length),
  );

  const warned = $derived(
    new Set(
      (current.doc?.warnings ?? []).flatMap((w) =>
        w.page_id === null ? [] : [w.page_id],
      ),
    ),
  );
  const slotWarnings = $derived(
    (current.doc?.warnings ?? []).filter(
      (w) =>
        w.page_id === current.pageId &&
        w.slot_id !== null &&
        w.slot_id === current.slot?.slot_id,
    ),
  );
  const slotNumber = $derived(
    (current.page?.slots.findIndex((s) => s === current.slot) ?? 0) + 1,
  );
</script>

<PageShell width="full" data-testid="print-editor">
  <PageHeader
    title={current.doc?.title ?? 'Prints and books'}
    titleLoading={current.status === 'loading'}
    description={current.doc && current.doc.state === 'draft'
      ? plural(current.pages.length, 'page')
      : undefined}
    back={{ label: 'Prints and books', href: libraryHref('/library/prints') }}
  />

  {#if current.status === 'loading'}
    <Skeleton block class="h-96" />
  {:else if current.status === 'failed'}
    <ErrorState
      title="This document did not load"
      error={current.error}
      onretry={() => void current.open(printId)}
    />
  {:else if current.doc?.state === 'laying_out'}
    <p class="text-body text-fg-2" role="status" data-testid="print-laying-out">
      {LAYOUT_BUSY}
    </p>
    <Skeleton block class="mt-3 h-96" />
  {:else if current.doc?.state === 'failed'}
    <div
      class="flex flex-col items-start gap-2 rounded-card border border-danger-line bg-danger-soft p-4"
      role="alert"
      data-testid="print-layout-failed"
    >
      <p class="text-title font-semibold text-fg-1">The pages could not be laid out</p>
      {#each current.doc.warnings as warning (warning.code)}
        <p class="text-body text-fg-2">{warning.sentence}</p>
      {/each}
    </div>
  {:else}
    <div class="flex flex-col gap-4">
      <div class="flex flex-col gap-3" use:measure data-testid="editor-stage">
        <div class="flex justify-center" style="gap:{GAP}px">
          {#each shown as page (page.page_id)}
            <div
              class="flex flex-col items-center"
              data-testid="stage-page"
              data-page-id={page.page_id}
            >
              <PageView
                {page}
                width={pageWidth}
                selectedSlotId={page.page_id === current.pageId
                  ? (current.slot?.slot_id ?? null)
                  : null}
                onselect={(slotId) => {
                  current.selectPage(page.page_id);
                  current.selectSlot(slotId);
                }}
              />
            </div>
          {/each}
        </div>
        <div class="flex items-center justify-center gap-3">
          <Button
            icon="chevron-left"
            aria-label="Previous page"
            class="touch:min-h-11 touch:min-w-11"
            disabled={!current.canStep(-1)}
            onclick={() => current.step(-1)}
            data-testid="editor-prev"
          />
          <span class="text-body text-fg-2 tabular-nums" data-testid="editor-position">
            Page {current.index + 1} of {current.pages.length}
          </span>
          <Button
            icon="chevron-right"
            aria-label="Next page"
            class="touch:min-h-11 touch:min-w-11"
            disabled={!current.canStep(1)}
            onclick={() => current.step(1)}
            data-testid="editor-next"
          />
        </div>
      </div>

      {#if current.slot}
        <SlotPanel slot={current.slot} number={slotNumber} warnings={slotWarnings} />
      {/if}

      <PageStrip
        pages={current.pages}
        currentId={current.pageId}
        {warned}
        onselect={(id) => current.selectPage(id)}
      />
    </div>
  {/if}
</PageShell>
