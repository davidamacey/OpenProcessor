<script lang="ts">
  /**
   * The page editor of one document: its pages as they lie open (a spread, or one page on a
   * narrow screen), a strip of every page to jump to, and the photo being looked at. Everything
   * on a page is drawn from the geometry the server serves; the sentences (resolution levels,
   * warnings, refusals) are shown as sent.
   */
  import { onDestroy } from 'svelte';
  import PhotoPickDialog, {
    type PickCandidate,
  } from '$components/library/PhotoPickDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { getPrintCandidates } from '$lib/api_libraryPrints';
  import { plural } from '$lib/format/plural';
  import type { Crop } from './cropMath';
  import ExportPanel from './ExportPanel.svelte';
  import PageActs from './PageActs.svelte';
  import PageStrip from './PageStrip.svelte';
  import PageView from './PageView.svelte';
  import { PrintDocumentState } from './printDocument.svelte';
  import SlotCropEditor from './SlotCropEditor.svelte';
  import SlotPanel from './SlotPanel.svelte';
  import TemplatePicker from './TemplatePicker.svelte';
  import TextEditor from './TextEditor.svelte';
  import {
    EDIT_BUSY,
    LAYOUT_BUSY,
    RESOLUTION_TONES,
    distinctSentences,
  } from './printWords';
  import { backTo } from '$lib/projectPaths';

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
  let dialog = $state<'swap' | 'crop' | 'layout' | 'add' | null>(null);

  async function swapIn(imageIds: string[]): Promise<void> {
    const page = current.page;
    const slot = current.slot;
    if (!page || !slot) return;
    const result = await current.editSlot(
      page.page_id,
      {
        slot_id: slot.slot_id,
        image_id: imageIds[0]!,
        crop: null,
        locked: null,
        reset: false,
      },
      { inline: true },
    );
    if (result.kind === 'refused') throw new Error(result.message);
    if (result.kind === 'busy') throw new Error(EDIT_BUSY);
    dialog = null;
  }

  async function saveCrop(crop: Crop): Promise<string | null> {
    const page = current.page;
    const slot = current.slot;
    if (!page || !slot) return null;
    const result = await current.editSlot(
      page.page_id,
      { slot_id: slot.slot_id, image_id: null, crop, locked: null, reset: false },
      { inline: true },
    );
    if (result.kind === 'busy') return EDIT_BUSY;
    return result.kind === 'refused' ? result.message : null;
  }

  async function chooseTemplate(templateId: string): Promise<string | null> {
    const page = current.page;
    if (!page) return null;
    const result =
      dialog === 'add'
        ? await current.addPage(templateId, page.page_id, { inline: true })
        : await current.setTemplate(page.page_id, templateId, { inline: true });
    if (result.kind === 'busy') return EDIT_BUSY;
    return result.kind === 'refused' ? result.message : null;
  }

  async function saveText(textId: string, text: string): Promise<string | null> {
    const page = current.page;
    if (!page) return null;
    const result = await current.setText(page.page_id, textId, text, { inline: true });
    if (result.kind === 'busy') return EDIT_BUSY;
    // What the person typed stays in its box on a conflict, so it is not lost to the reload.
    return result.kind === 'ok' ? null : result.message;
  }

  function resetSlot(): void {
    const page = current.page;
    const slot = current.slot;
    if (!page || !slot) return;
    void current.editSlot(page.page_id, {
      slot_id: slot.slot_id,
      image_id: null,
      crop: null,
      locked: null,
      reset: true,
    });
  }

  async function readCandidates(cursor: string | null, signal: AbortSignal) {
    const page = current.page!;
    const slot = current.slot!;
    const got = await getPrintCandidates(
      printId,
      page.page_id,
      slot.slot_id,
      cursor,
      signal,
    );
    return {
      next_cursor: got.next_cursor,
      photos: got.candidates.map((c): PickCandidate => ({
        image_id: c.image_id,
        alt: c.alt,
        thumbnail_url: c.thumbnail_url,
        aspect: c.aspect,
        redact: c.redact,
        redact_pending: c.redact_pending,
        mark: c.ppi_words,
        markTone: RESOLUTION_TONES[c.ppi_level],
      })),
    };
  }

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
    back={backTo('/library/prints')}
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
      {#each distinctSentences(current.doc.warnings) as sentence (sentence)}
        <p class="text-body text-fg-2">{sentence}</p>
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
        {#if current.doc?.warnings_note}
          <p class="text-center text-meta text-fg-2" data-testid="warnings-note">
            {current.doc.warnings_note}
          </p>
        {/if}
      </div>

      {#if current.editError}
        <div
          class="flex flex-wrap items-center gap-2 rounded-card border border-danger-line bg-danger-soft p-3"
          role="alert"
          data-testid="print-edit-error"
        >
          <p class="min-w-0 flex-1 text-body text-fg-1">{current.editError}</p>
          {#if current.conflict}
            <Button
              icon="refresh-cw"
              class="touch:min-h-11"
              onclick={() => void current.reload()}
              data-testid="print-reload"
            >
              Reload
            </Button>
          {:else}
            <Button
              variant="ghost"
              class="touch:min-h-11"
              onclick={() => current.dismissError()}
              data-testid="print-edit-dismiss"
            >
              Dismiss
            </Button>
          {/if}
        </div>
      {/if}

      {#if current.slot}
        <SlotPanel
          slot={current.slot}
          number={slotNumber}
          warnings={slotWarnings}
          busy={current.busy}
          onswap={() => (dialog = 'swap')}
          oncrop={() => (dialog = 'crop')}
          onreset={resetSlot}
        />
      {/if}

      {#if current.page}
        <PageActs
          number={current.index + 1}
          photos={current.page.slots.length}
          first={!current.canStep(-1)}
          last={!current.canStep(1)}
          busy={current.busy}
          onlayout={() => (dialog = 'layout')}
          onadd={() => (dialog = 'add')}
          onmove={(delta) => void current.movePage(current.pageId!, delta)}
          onremove={() => void current.removePage(current.pageId!)}
        />
        {#key current.pageId}
          <TextEditor texts={current.page.texts} save={saveText} />
        {/key}
      {/if}

      {#if current.doc}
        <ExportPanel
          doc={current.doc}
          onjump={(pageId, slotId) => {
            current.selectPage(pageId);
            if (slotId) current.selectSlot(slotId);
          }}
        />
      {/if}

      <PageStrip
        pages={current.pages}
        currentId={current.pageId}
        {warned}
        onselect={(id) => current.selectPage(id)}
        onreorder={(order) => void current.reorder(order)}
      />
    </div>
  {/if}
</PageShell>

{#if dialog === 'swap'}
  <PhotoPickDialog
    label="Swap this photo"
    heading="Swap photo"
    submitLabel="Use this photo"
    single
    lead="Photos of this document's source that are not on this page, with how sharp each would print here."
    empty="There is no other photo to put here."
    read={readCandidates}
    add={swapIn}
    onclose={() => (dialog = null)}
  />
{:else if (dialog === 'layout' || dialog === 'add') && current.page && current.doc}
  <TemplatePicker
    kind={current.doc.kind}
    page={current.page}
    mode={dialog === 'add' ? 'add' : 'change'}
    choose={chooseTemplate}
    onclose={() => (dialog = null)}
  />
{:else if dialog === 'crop' && current.slot}
  <SlotCropEditor slot={current.slot} save={saveCrop} onclose={() => (dialog = null)} />
{/if}
