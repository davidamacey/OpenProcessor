<script lang="ts">
  /**
   * Label operations: the bulk labels and moves the server recorded for this
   * project, newest first, and undo. An undo shows the server's dry run
   * (what it would restore, what it would keep, the conflicts) before it
   * offers Confirm. Every figure is served.
   */
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import { onMount } from 'svelte';
  import LabelOpDialog from '$lib/components/labelOps/LabelOpDialog.svelte';
  import LabelOpsList from '$lib/components/labelOps/LabelOpsList.svelte';
  import { LabelOpsController } from '$lib/labelOps/labelOpsController.svelte';
  import { formatCount } from '$lib/format/count';
  import { projectHref } from '$lib/projectPaths';

  const ctl = new LabelOpsController();

  onMount(() => {
    const ac = new AbortController();
    void ctl.load(ac.signal);
    return () => ac.abort();
  });
</script>

<div class="flex flex-col gap-4">
  <header class="flex justify-end">
    <Button icon="refresh-cw" disabled={ctl.loading} onclick={() => void ctl.load()}>
      Refresh
    </Button>
  </header>
  <p class="max-w-3xl text-meta text-fg-2">
    Labels and moves recorded for this project, one at a time or in bulk. Undoing one puts
    back only the items that still carry its label. An item is left as it is when someone
    changed it since, when it is in the test set (crops kept back for testing), or when
    the class it would go back to was renamed.
    {#if ctl.retention != null && ctl.singleRetention != null}The newest {formatCount(
        ctl.retention,
      )} bulk operations and the newest {formatCount(ctl.singleRetention)} single labels are
      kept.{/if}
  </p>

  {#if ctl.loading && ctl.items.length === 0 && !ctl.loadError}
    <section class="surface p-6 text-body text-fg-3">Loading…</section>
  {:else if ctl.loadError}
    <section class="surface flex flex-col gap-3 p-6 text-body">
      <p class="text-danger-text" role="alert" data-testid="label-ops-error">
        {ctl.loadError}
      </p>
      <button type="button" class="btn w-fit" onclick={() => void ctl.load()}>
        Retry
      </button>
    </section>
  {:else if ctl.items.length === 0}
    <div data-testid="label-ops-empty">
      <EmptyState
        icon="rotate-ccw"
        title="No label operations yet"
        description="A bulk label or move from a cluster shows up here, and can be undone from here."
      >
        {#snippet action()}
          <a class="btn btn-primary" href={resolve(projectHref('/workspace'))}>
            Start labelling
          </a>
        {/snippet}
      </EmptyState>
    </div>
  {:else}
    <LabelOpsList items={ctl.items} onopen={(id) => ctl.open(id)} />
    {#if ctl.olderError}
      <p
        role="alert"
        data-testid="label-ops-older-error"
        class="text-body text-danger-text self-center"
      >
        {ctl.olderError}
      </p>
    {/if}
    {#if ctl.canLoadOlder}
      <button
        type="button"
        class="btn w-fit self-center"
        disabled={ctl.loadingOlder}
        data-testid="label-ops-older"
        onclick={() => void ctl.loadOlder()}
      >
        {ctl.loadingOlder ? 'Loading…' : 'Load older'}
      </button>
    {:else}
      <p data-testid="label-ops-end" class="text-meta text-fg-3 self-center">
        No older operations.
      </p>
    {/if}
  {/if}

  {#if ctl.selected}
    <LabelOpDialog {ctl} op={ctl.selected} />
  {/if}
</div>
