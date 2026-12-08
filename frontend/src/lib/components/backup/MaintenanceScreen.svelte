<script lang="ts">
  /**
   * What every page of the app shows while the server is in maintenance (a restore). Offline:
   * one calm screen over everything with the served label and message, the step and the time
   * since it began. Read only: a slim banner, because reads still work. Every sentence is the
   * server's; this renders it.
   */
  import Modal from '$components/Modal.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import { formatDuration } from '$lib/format/duration';
  import { maintenance } from '$stores/maintenance.svelte';

  let now = $state(Date.now());
  $effect(() => {
    if (maintenance.state.level === 'off') return;
    now = Date.now();
    const id = setInterval(() => (now = Date.now()), 1000);
    return () => clearInterval(id);
  });

  let bar = $state<HTMLElement | null>(null);
  // The app shell is as tall as the window; while the banner shows it is this much shorter, so the
  // banner never covers the last sidebar entry or the foot of a page.
  $effect(() => {
    if (!bar) return;
    const node = bar;
    const root = document.documentElement.style;
    const measure = (): void =>
      root.setProperty(
        '--maintenance-bar-height',
        `${Math.ceil(node.getBoundingClientRect().height)}px`,
      );
    measure();
    const watch =
      typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure);
    watch?.observe(node);
    return () => {
      watch?.disconnect();
      root.removeProperty('--maintenance-bar-height');
    };
  });

  const current = $derived(maintenance.state);
  const step = $derived(
    current.steps_total > 0 ? `Step ${current.step} of ${current.steps_total}` : null,
  );
  const elapsed = $derived.by(() => {
    const since = current.since ? Date.parse(current.since) : Number.NaN;
    return Number.isNaN(since)
      ? null
      : `Working for ${formatDuration((now - since) / 1000)}`;
  });
</script>

{#if maintenance.offline}
  <Modal
    label={current.label}
    scrim="bg-surface-0"
    panelClass="w-full max-w-lg rounded-modal border border-line bg-surface-1 p-8 text-center shadow-e3"
    data-testid="maintenance-screen"
  >
    <Icon name="loader-circle" size={32} class="mx-auto mb-4 animate-spin text-fg-3" />
    <h2 class="mb-2 text-title font-semibold text-fg-1">{current.label}</h2>
    <p class="mb-4 text-body text-fg-2">{current.message}</p>
    {#if current.steps_total > 0}
      <progress
        class="mb-2 block h-2 w-full"
        max={current.steps_total}
        value={current.step}
        aria-label={step}
      ></progress>
    {/if}
    {#if step}<p class="text-meta text-fg-2 tabular-nums">{step}</p>{/if}
    {#if elapsed}<p class="text-meta text-fg-3 tabular-nums">{elapsed}</p>{/if}
  </Modal>
{:else if maintenance.readOnly}
  <div
    class="fixed inset-x-0 bottom-0 z-60 border-t border-warn-line bg-surface-1"
    role="status"
    data-testid="maintenance-banner"
    bind:this={bar}
  >
    <div
      class="flex flex-col gap-1 bg-warn-soft px-4 py-2 text-body text-warn-text md:flex-row md:flex-wrap md:items-center md:gap-x-3"
    >
      <div class="flex items-center gap-2">
        <Icon name="lock" size={16} />
        <span class="font-semibold">{current.label}</span>
      </div>
      <span class="min-w-0 md:flex-1">{current.message}</span>
      {#if step || elapsed}
        <div class="flex gap-3 text-meta tabular-nums">
          {#if step}<span>{step}</span>{/if}
          {#if elapsed}<span>{elapsed}</span>{/if}
        </div>
      {/if}
    </div>
  </div>
{/if}
