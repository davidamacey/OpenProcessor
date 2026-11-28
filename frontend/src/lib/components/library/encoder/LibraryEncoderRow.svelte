<script lang="ts">
  /**
   * The "Search model" row of the library settings: the model the library's photos were embedded
   * with, a state chip, the sentence the server gives for the state and, while a re-embed runs, its
   * progress (read again every few seconds, only then). "Re-embed" is offered when the server says
   * a switch is needed or the last re-embed failed.
   */
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { formatCount } from '$lib/format/count';
  import {
    ENCODER_POLL_MS,
    LibraryEncoderController,
  } from '$lib/library/libraryEncoder.svelte';

  const STATE_WORDS: Record<
    string,
    { label: string; tone: 'success' | 'warn' | 'info' | 'danger' }
  > = {
    ready: { label: 'Ready', tone: 'success' },
    switch_needed: { label: 'Re-embed needed', tone: 'warn' },
    re_embedding: { label: 'Re-embedding', tone: 'info' },
    failed: { label: 'Re-embed failed', tone: 'danger' },
  };

  const enc = new LibraryEncoderController();

  $effect(() => {
    const ctrl = new AbortController();
    void enc.load(ctrl.signal);
    return () => ctrl.abort();
  });

  // Polls only while the server says a re-embed runs; the cleanup stops it on leave or on done.
  $effect(() => {
    if (!enc.reEmbedding) return;
    const ctrl = new AbortController();
    const timer = setInterval(() => void enc.refresh(ctrl.signal), ENCODER_POLL_MS);
    return () => {
      clearInterval(timer);
      ctrl.abort();
    };
  });

  const words = $derived(enc.encoder ? STATE_WORDS[enc.encoder.state] : undefined);
  const progress = $derived(enc.encoder?.progress ?? null);
  const percent = $derived(
    progress && progress.total > 0
      ? Math.min(100, Math.round((progress.done / progress.total) * 100))
      : 0,
  );
</script>

<div data-testid="encoder-row">
  {#if enc.status === 'loading'}
    <Skeleton lines={2} />
  {:else if enc.status === 'failed' || !enc.encoder}
    <div class="flex flex-wrap items-center gap-3" data-testid="encoder-failed">
      <p class="text-body text-fg-2" role="status">
        The search model could not be read. The other settings still work.
      </p>
      <Button size="sm" class="touch:min-h-11" onclick={() => void enc.load()}>
        Try again
      </Button>
    </div>
  {:else}
    <p class="flex flex-wrap items-center gap-2 text-body text-fg-1">
      <span class="font-medium" data-testid="encoder-label">{enc.encoder.label}</span>
      <span data-testid="encoder-state">
        <Badge tone={words?.tone ?? 'neutral'}>
          {words?.label ?? enc.encoder.state.replaceAll('_', ' ')}
        </Badge>
      </span>
    </p>
    <p class="mt-1 text-body text-fg-2" data-testid="encoder-reason">
      {enc.encoder.reason}
    </p>
    {#if enc.reEmbedding && progress}
      <div class="mt-2 max-w-md">
        <div
          class="h-2 w-full overflow-hidden rounded bg-surface-2"
          role="progressbar"
          aria-label="Re-embed progress"
          aria-valuemin="0"
          aria-valuemax="100"
          aria-valuenow={percent}
          data-testid="encoder-progress"
        >
          <div
            class="h-full bg-accent-fill transition-[width]"
            style="width: {percent}%"
          ></div>
        </div>
        <p class="mt-1 text-meta text-fg-2 tabular-nums" data-testid="encoder-counts">
          {formatCount(progress.done)} / {formatCount(progress.total)}
        </p>
      </div>
    {/if}
    {#if enc.canReEmbed}
      <div class="mt-2">
        <Button
          icon="refresh-cw"
          class="touch:min-h-11"
          loading={enc.starting}
          data-testid="encoder-re-embed"
          onclick={() => void enc.start()}
        >
          Re-embed
        </Button>
      </div>
    {/if}
    {#if enc.notice}
      <p
        class="mt-2 text-body text-danger-text"
        role="alert"
        data-testid="encoder-notice"
      >
        {enc.notice}
      </p>
    {/if}
  {/if}
</div>
