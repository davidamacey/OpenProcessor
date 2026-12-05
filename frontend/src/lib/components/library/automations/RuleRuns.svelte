<script lang="ts">
  /**
   * What one rule did, newest first: each run's served sentence and time, and an Undo that
   * withdraws that run (a run already undone says so). A rule that has not acted yet says so.
   */
  import { onMount } from 'svelte';
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import type { AutomationRun } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { undoLibraryOperation } from '$lib/api_library';
  import { listAutomationRuns } from '$lib/api_libraryTidy';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import { formatInstant } from '$lib/format/date';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    ruleId: string;
    title: string;
    onclose: () => void;
  }
  let { ruleId, title, onclose }: Props = $props();

  let undoing = $state<string | null>(null);
  const list = new CursorList<AutomationRun>((cursor, signal) =>
    listAutomationRuns(ruleId, cursor, signal).then((res) => ({
      ...res,
      items: res.runs,
    })),
  );
  onMount(() => {
    void list.load();
    return () => list.dispose();
  });

  async function undo(run: AutomationRun): Promise<void> {
    if (undoing) return;
    undoing = run.op_id;
    try {
      await undoLibraryOperation(run.op_id);
      toastStore.success('Run undone');
      await list.load(true);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      undoing = null;
    }
  }
</script>

<section
  class="flex flex-col gap-3"
  aria-labelledby="runs-heading"
  data-testid="rule-runs-panel"
>
  <div class="flex flex-wrap items-end justify-between gap-2">
    <h2 id="runs-heading" class="text-title font-semibold text-fg-1">
      What “{title}” did
    </h2>
    <Button class="touch:min-h-11" data-testid="runs-close" onclick={onclose}>
      Close
    </Button>
  </div>
  {#if list.status === 'loading'}
    <div data-testid="runs-loading"><Skeleton lines={4} /></div>
  {:else if list.status === 'failed'}
    <ErrorState
      title="The runs did not load"
      error={list.error}
      onretry={() => void list.load()}
    />
  {:else if list.items.length === 0}
    <p class="text-body text-fg-2" data-testid="runs-empty">
      This rule has not acted on a photo yet.
    </p>
  {:else}
    <ul class="divide-y divide-line rounded-card border border-line bg-surface-1">
      {#each list.items as run (run.op_id + run.action_id)}
        <li
          class="flex flex-wrap items-center justify-between gap-3 px-3 py-2"
          data-testid="run-row"
        >
          <span class="min-w-0 grow basis-60">
            <span class="block text-body text-fg-1">{run.sentence}</span>
            <span class="block text-meta text-fg-3">{formatInstant(run.ran_at)}</span>
          </span>
          {#if run.undone}
            <span data-testid="run-undone"><Badge>Undone</Badge></span>
          {:else}
            <Button
              icon="undo-2"
              class="touch:min-h-11"
              loading={undoing === run.op_id}
              disabled={undoing !== null}
              data-testid="run-undo"
              onclick={() => void undo(run)}
            >
              Undo
            </Button>
          {/if}
        </li>
      {/each}
    </ul>
    {#if list.nextCursor !== null}
      <InfiniteFooter
        shown={list.items.length}
        total={list.total}
        capped={list.totalCapped}
        unknown={list.totalUnknown}
        noun="runs"
        loading={list.moreBusy}
        error={list.moreError}
        testid="runs-more"
        onmore={() => list.more()}
      />
    {/if}
  {/if}
</section>
