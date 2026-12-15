<script lang="ts" module>
  /** The words a resource puts on the panel. Structure is shared. */
  export interface ActivePanelCopy {
    /** "Active pack" / "Active region profile". */
    title: string;
    /** Shown for `active.name: null` (an explicit `off`, or any source
     *  without a more specific text below). */
    noneText: string;
    /** Shown instead for `active.name: null` with `source: 'env'` (never
     *  activated, and no env default to name). */
    noneEnvText?: string;
    /** Header of the applied-runtime column naming the ref. */
    appliedColumn: string;
    /** Which applied-runtime ref this axis names. */
    appliedRef: 'pack' | 'profile' | 'vlm';
    /** An applied ref the worker reported with `name: null`. */
    appliedNoneText: string;
    rollbackTitle: string;
    rollbackBlurb: string;
    /** Present for a resource with a deactivate route. */
    deactivate?: { label: string; title: string; blurb: string };
  }
</script>

<script lang="ts">
  /**
   * What is active on one config axis, as served by `GET /{resource}/active`
   * (§7.2, §7.3, §7.6 item 4): the active ref, since when, what was active
   * before, whether the server is serving a stale snapshot, and which
   * worker processes have applied it. Rollback (confirm-gated) is offered
   * only when the server names a `previous`; Turn off (confirm-gated) only
   * for a resource with a deactivate route and something active.
   */
  import type { Snippet } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import type { ConfigActive } from '$lib/config/configActive.svelte';
  import { formatInstant } from '$lib/format/date';
  import { humanizeId } from '$lib/humanizeId';
  import type { ActiveConfigResponse, ActiveRef } from '$lib/types_config';

  interface Props {
    ctl: ConfigActive<ActiveConfigResponse>;
    copy: ActivePanelCopy;
    /** Runs the rollback (the list re-reads after it; the editor doesn't). */
    onrollback: () => Promise<boolean>;
    /** Runs the deactivate; required when `copy.deactivate` is set. */
    ondeactivate?: () => Promise<boolean>;
    /** Extra actions in the header row. */
    actions?: Snippet;
    /** Served labels for the `source` ids (a VLM endpoint list's
     *  `labels.source`); an id with no label prints raw. */
    sourceLabels?: Record<string, string> | null;
  }

  let {
    ctl,
    copy,
    onrollback,
    ondeactivate,
    actions,
    sourceLabels = null,
  }: Props = $props();

  let confirming = $state<'rollback' | 'deactivate' | null>(null);

  /** The words for the served `source` of an active ref. */
  function sourceWords(source: string): string {
    if (source === 'env') return 'default for this installation';
    if (source === 'stored') return 'chosen in the app';
    if (source === 'off') return 'turned off';
    return humanizeId(source).toLowerCase();
  }

  function noneText(source: string | null | undefined): string {
    return source === 'env' && copy.noneEnvText ? copy.noneEnvText : copy.noneText;
  }

  function refText(ref: ActiveRef | null | undefined): string {
    if (!ref || ref.name == null) return 'none';
    const name = ref.display_name ?? ref.name;
    return ref.revision == null ? name : `${name} r${ref.revision}`;
  }

  /** An applied ref: `null` is a worker that never reported the axis
   *  (served only for `vlm`); a null name is a reported "nothing here". */
  function appliedRefText(ref: ActiveRef | null | undefined): string {
    if (ref == null) return 'not reported';
    if (ref.name == null) return copy.appliedNoneText;
    return refText(ref);
  }

  function open(kind: 'rollback' | 'deactivate'): void {
    ctl.clearAction();
    confirming = kind;
  }

  async function run(): Promise<void> {
    const ok = confirming === 'deactivate' ? await ondeactivate?.() : await onrollback();
    if (ok) confirming = null;
  }
</script>

<section
  class="surface flex min-w-0 flex-col gap-2 p-4 text-body"
  data-testid="config-active-panel"
  aria-label={copy.title}
>
  {#if ctl.loadError && !ctl.active}
    <p class="text-danger-text">Could not read what is active: {ctl.loadError}</p>
  {:else if !ctl.active}
    <p class="text-fg-3">Loading what is active…</p>
  {:else}
    {@const a = ctl.active}
    <div class="flex flex-wrap items-center gap-2">
      <span class="text-fg-2">{copy.title}</span>
      {#if a.active.name == null}
        <span class="font-medium text-fg-1" data-testid="active-ref">
          {noneText(a.source)}
        </span>
      {:else}
        <code class="font-medium text-success-text" data-testid="active-ref">
          {refText(a.active)}
        </code>
      {/if}
      {#if a.source && !(a.active.name == null && a.source === 'env')}<span
          class="text-meta text-fg-3"
          data-testid="active-source"
        >
          ({sourceLabels?.[a.source] ?? sourceWords(a.source)})
        </span>{/if}
      {#if a.activated_at}
        <span class="text-meta text-fg-3" title={a.activated_at}>
          since {formatInstant(a.activated_at)}
        </span>
      {/if}
      <span class="grow"></span>
      {@render actions?.()}
      {#if a.previous}
        <button
          type="button"
          class="btn btn-sm"
          disabled={ctl.busy}
          onclick={() => open('rollback')}
        >
          Roll back to {refText(a.previous)}
        </button>
      {/if}
      {#if copy.deactivate && ondeactivate && a.active.name != null}
        <button
          type="button"
          class="btn btn-sm"
          disabled={ctl.busy}
          data-testid="active-deactivate"
          onclick={() => open('deactivate')}
        >
          {copy.deactivate.label}
        </button>
      {/if}
    </div>
    {#if a.stale}
      <p
        class="rounded border border-warn/40 bg-warn/10 px-2 py-1 text-meta text-warn-text"
        data-testid="active-stale"
      >
        The server could not refresh its config and is showing its last known state.
      </p>
    {/if}
    {#if a.applied && a.applied.length > 0}
      <!-- A scrolling table must take focus so a keyboard can scroll it. -->
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div
        class="relative min-w-0 overflow-x-auto scroll-cue-x"
        tabindex="0"
        role="region"
        aria-label="Where this config is applied"
      >
        <table class="text-meta" data-testid="active-applied">
          <thead class="text-left text-fg-3">
            <tr>
              <th class="py-0.5 pr-3 font-normal">Process</th>
              <th class="py-0.5 pr-3 font-normal">Host</th>
              <th class="py-0.5 pr-3 font-normal">{copy.appliedColumn}</th>
              <th class="py-0.5 pr-3 font-normal">Config revision</th>
              <th class="py-0.5 pr-3 font-normal">Applied at</th>
              <th class="py-0.5 font-normal"><span class="sr-only">Actions</span></th>
            </tr>
          </thead>
          <tbody>
            {#each a.applied as r, i (i)}
              <tr class="border-t border-line">
                <td class="py-0.5 pr-3">{r.process}</td>
                <td class="py-0.5 pr-3"><code>{r.host}</code></td>
                <td class="py-0.5 pr-3">
                  <code>{appliedRefText(r[copy.appliedRef])}</code>
                </td>
                <td class="py-0.5 pr-3 tabular-nums">{r.applied_config_revision}</td>
                <td class="py-0.5 pr-3 tabular-nums" data-testid="applied-at">
                  {formatInstant(r.applied_at)}
                </td>
                <td class="py-0.5">
                  {#if r.lagging}
                    <span
                      class="rounded border border-warn/40 bg-warn/10 px-1.5 text-warn-text"
                      data-testid="applied-lagging"
                    >
                      lagging
                    </span>
                  {/if}
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
    {#if ctl.actionError && !confirming}
      <p class="text-meta text-danger-text" data-testid="active-action-error">
        {ctl.actionError}
      </p>
    {/if}
  {/if}
</section>

{#if confirming === 'rollback' && ctl.active?.previous}
  <ConfirmDialog
    title={copy.rollbackTitle}
    confirmLabel="Roll back"
    busy={ctl.busy}
    onconfirm={() => void run()}
    oncancel={() => (confirming = null)}
  >
    <p>
      <code>{refText(ctl.active.active)}</code>
      →
      <code>{refText(ctl.active.previous)}</code>
    </p>
    <p class="text-meta text-fg-2">{copy.rollbackBlurb}</p>
    {#if ctl.actionError}<p class="text-danger-text" data-testid="rollback-error">
        {ctl.actionError}
      </p>{/if}
  </ConfirmDialog>
{/if}

{#if confirming === 'deactivate' && copy.deactivate && ctl.active}
  <ConfirmDialog
    title={copy.deactivate.title}
    confirmLabel={copy.deactivate.label}
    danger
    busy={ctl.busy}
    onconfirm={() => void run()}
    oncancel={() => (confirming = null)}
  >
    <p>
      <code>{refText(ctl.active.active)}</code>
      →
      <strong>{copy.noneText}</strong>
    </p>
    <p class="text-meta text-fg-2">{copy.deactivate.blurb}</p>
    {#if ctl.actionError}<p class="text-danger-text" data-testid="deactivate-error">
        {ctl.actionError}
      </p>{/if}
  </ConfirmDialog>
{/if}
