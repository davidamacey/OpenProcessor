<script lang="ts">
  import { untrack } from 'svelte';
  /**
   * The grouped filter of a search: the rule builder on the served schema (all, any or none of
   * tests, groups inside groups, within the served limits) in a dialog. Apply sends the rule
   * up as the filter's `rule`; Remove takes it out. Apply is offered only for a complete rule.
   */
  import Modal from '$components/Modal.svelte';
  import RuleGroupView from '$components/library/collections/RuleGroupView.svelte';
  import { emptyRule, isComplete } from '$components/library/collections/ruleModel';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { LibraryRule, RuleSchema } from '$contracts/ts/libraryWire';
  import { getRuleSchema } from '$lib/api_libraryCollections';

  interface Props {
    /** The rule now in the filter (its JSON text); null to start a new one. */
    current: string | null;
    onapply: (rule: LibraryRule) => void;
    onremove: () => void;
    onclose: () => void;
  }
  let { current, onapply, onremove, onclose }: Props = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let loadError = $state<unknown>(null);
  let schema = $state<RuleSchema | null>(null);
  let rule = $state<LibraryRule | null>(
    untrack(() => (current ? (JSON.parse(current) as LibraryRule) : null)),
  );

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      schema = await getRuleSchema(signal);
      rule ??= emptyRule(schema);
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      loadError = e;
      status = 'failed';
    }
  }
  $effect(() => {
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  const complete = $derived(rule !== null && isComplete(rule));
</script>

<Modal
  label="Grouped filter"
  {onclose}
  panelClass="w-full max-w-3xl rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
  data-testid="grouped-filter-dialog"
>
  <h2 class="mb-1 text-title font-semibold text-fg-1">Grouped filter</h2>
  <p class="mb-3 text-meta text-fg-2">
    Only photos that match the rule stay in the search, together with every other filter.
  </p>
  {#if status === 'loading'}
    <div data-testid="rule-loading"><Skeleton lines={4} /></div>
  {:else if status === 'failed'}
    <ErrorState
      title="The rule builder did not load"
      error={loadError}
      onretry={() => void load()}
    />
  {:else if schema && rule}
    <RuleGroupView {rule} {schema} path={[]} onchange={(next) => (rule = next)} />
  {/if}
  <div class="mt-4 flex flex-wrap gap-2">
    <Button
      variant="primary"
      disabled={!complete}
      title={complete ? undefined : 'Fill in every test first'}
      data-testid="grouped-filter-apply"
      onclick={() => rule && onapply(rule)}
    >
      Apply
    </Button>
    {#if current}
      <Button data-testid="grouped-filter-remove" onclick={onremove}>
        Remove grouped filter
      </Button>
    {/if}
    <Button onclick={onclose}>Cancel</Button>
  </div>
</Modal>
