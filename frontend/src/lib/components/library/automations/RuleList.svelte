<script lang="ts">
  /**
   * Rules: what the library does by itself when a photo reaches a state, such as adding receipts
   * to an album once their text is read. The list shows each rule's name, whether it is on, its
   * trigger and its actions; a rule is edited, turned off or on at once (with Undo), deleted
   * after one question, or opened to see what it did and undo a run. A new rule or an edit
   * replaces the list with the editor.
   */
  import FollowedJob from '$lib/components/library/running/FollowedJob.svelte';
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import type {
    Automation,
    AutomationOption,
    JobRefWire,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    deleteAutomation,
    listAutomations,
    putAutomation,
    runAutomation,
  } from '$lib/api_libraryTidy';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import { pluralTotal } from '$lib/format/count';
  import { toastStore } from '$stores/toast.svelte';
  import { newRuleId, withEnabled } from './automationDraft';
  import RuleEditor from './RuleEditor.svelte';
  import RuleRuns from './RuleRuns.svelte';

  const UNDO_TTL_MS = 8000;
  // The closed lists of triggers and actions, with their words, come with every page the server serves.
  let options = $state.raw<{
    triggers: AutomationOption[];
    actions: AutomationOption[];
    maxActions: number;
  }>({ triggers: [], actions: [], maxActions: 1 });
  const wordOf = (list: AutomationOption[], kind: string): string =>
    list.find((o) => o.kind === kind)?.label ?? kind;
  const list = new CursorList<Automation>((cursor, signal) =>
    listAutomations(cursor, signal).then((res) => {
      options = {
        triggers: res.triggers,
        actions: res.actions,
        maxActions: res.max_actions,
      };
      return { ...res, items: res.automations };
    }),
  );
  onMount(() => {
    void list.load();
    return () => list.dispose();
  });

  type Mode =
    | { name: 'list' }
    | { name: 'edit'; ruleId: string; rule?: Automation }
    | { name: 'runs'; rule: Automation };
  let mode = $state<Mode>({ name: 'list' });
  let deleting = $state<Automation | null>(null);
  let busy = $state<string | null>(null);
  let running = $state(false);
  // The last run started here, followed above the list so that it outlives the editor.
  let run = $state.raw<(JobRefWire & { title: string; ruleId: string }) | null>(null);
  /** Moves when a run ends, so an open "What it did" reads again. */
  let ran = $state(0);

  async function runNow(rule: Automation): Promise<void> {
    if (running) return;
    running = true;
    try {
      const job = await runAutomation(rule.rule_id as string);
      run = { ...job, title: rule.title, ruleId: rule.rule_id as string };
      toastStore.success(`${job.kind_label} started`);
    } catch (e) {
      running = false;
      toastStore.error(apiErrorText(e));
    }
  }

  function runEnded(): void {
    ran++;
    void list.load(true);
  }

  async function setEnabled(
    rule: Automation,
    enabled: boolean,
    said: string,
    undo: boolean,
  ) {
    const id = rule.rule_id as string;
    if (busy) return;
    busy = id;
    try {
      await putAutomation(id, withEnabled(rule, enabled));
      toastStore.push({
        kind: 'success',
        text: said,
        ttl_ms: UNDO_TTL_MS,
        ...(undo
          ? {
              action: {
                label: 'Undo',
                run: () => void setEnabled(rule, !enabled, 'Rule restored', false),
              },
            }
          : {}),
      });
      await list.load(true);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = null;
    }
  }

  async function remove(rule: Automation): Promise<void> {
    busy = rule.rule_id;
    try {
      await deleteAutomation(rule.rule_id as string);
      toastStore.success(`Rule “${rule.title}” deleted`);
      deleting = null;
      await list.load(true);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = null;
    }
  }

  function saved(): void {
    toastStore.success('Rule saved');
    mode = { name: 'list' };
    void list.load(true);
  }
</script>

<PageShell width="full" data-testid="rules-page">
  <PageHeader
    title="Rules"
    description={mode.name === 'edit'
      ? undefined
      : 'Rules act on photos by themselves: add receipts to an album once their text is read, for example. Every run can be undone.'}
  >
    {#snippet actions()}
      {#if mode.name === 'list' && list.status === 'ready' && list.items.length > 0}
        <Button
          variant="primary"
          icon="plus"
          class="touch:min-h-11"
          data-testid="rule-new"
          onclick={() => (mode = { name: 'edit', ruleId: newRuleId() })}
        >
          New rule
        </Button>
      {/if}
    {/snippet}
  </PageHeader>

  {#if run}
    {#key run}
      <FollowedJob
        jobId={run.id}
        label={run.title}
        bind:busy={running}
        onended={runEnded}
      />
    {/key}
  {/if}
  {#if mode.name === 'edit'}
    <RuleEditor
      ruleId={mode.ruleId}
      rule={mode.rule}
      {options}
      oncancel={() => (mode = { name: 'list' })}
      onsaved={saved}
    />
  {:else if list.status === 'loading'}
    <div data-testid="rules-loading"><Skeleton lines={5} /></div>
  {:else if list.status === 'failed'}
    <ErrorState
      title="Your rules did not load"
      error={list.error}
      onretry={() => void list.load()}
    />
  {:else if list.items.length === 0}
    <EmptyState
      icon="rules"
      title="No rules yet"
      description="A rule acts on photos by itself when they reach a state, and every run can be undone."
    >
      {#snippet action()}
        <Button
          variant="primary"
          icon="plus"
          class="touch:min-h-11"
          data-testid="rule-new"
          onclick={() => (mode = { name: 'edit', ruleId: newRuleId() })}
        >
          New rule
        </Button>
      {/snippet}
    </EmptyState>
  {:else}
    <p class="mb-2 text-meta text-fg-2 tabular-nums">
      {pluralTotal(list.total, list.totalCapped, 'rule')}
    </p>
    <ul class="flex flex-col gap-3">
      {#each list.items as rule (rule.rule_id)}
        <li
          class="flex flex-wrap items-center justify-between gap-3 rounded-card border border-line bg-surface-1 p-4"
          data-testid="rule-row"
        >
          <div class="min-w-0 grow basis-72">
            <div class="flex flex-wrap items-center gap-2">
              <h2 class="text-title font-semibold text-fg-1">{rule.title}</h2>
              <span data-testid="rule-state">
                <Badge tone={rule.enabled ? 'success' : 'neutral'}>
                  {rule.enabled ? 'On' : 'Off'}
                </Badge>
              </span>
            </div>
            <p class="text-meta text-fg-2">
              {wordOf(options.triggers, rule.trigger.kind)}: {rule.actions
                .map((a) => wordOf(options.actions, a.kind))
                .join(', ')}
            </p>
          </div>
          <div class="flex flex-wrap gap-2">
            <Button
              icon="pencil"
              class="touch:min-h-11"
              data-testid="rule-edit"
              onclick={() =>
                (mode = { name: 'edit', ruleId: rule.rule_id as string, rule })}
            >
              Edit
            </Button>
            <Button
              class="touch:min-h-11"
              loading={busy === rule.rule_id}
              disabled={busy !== null}
              data-testid="rule-toggle"
              onclick={() =>
                void setEnabled(
                  rule,
                  !rule.enabled,
                  rule.enabled ? 'Rule turned off' : 'Rule turned on',
                  true,
                )}
            >
              {rule.enabled ? 'Turn off' : 'Turn on'}
            </Button>
            <Button
              icon="play"
              class="touch:min-h-11"
              title="Run this rule now on the photos it covers; every run can be undone"
              loading={running && run?.ruleId === rule.rule_id}
              disabled={running}
              data-testid="rule-run"
              onclick={() => void runNow(rule)}
            >
              Run now
            </Button>
            <Button
              class="touch:min-h-11"
              data-testid="rule-runs"
              onclick={() => (mode = { name: 'runs', rule })}
            >
              What it did
            </Button>
            <Button
              variant="ghost"
              icon="trash"
              aria-label="Delete rule {rule.title}"
              class="touch:min-h-11"
              data-testid="rule-delete"
              onclick={() => (deleting = rule)}
            />
          </div>
        </li>
      {/each}
    </ul>
    {#if list.nextCursor !== null}
      <InfiniteFooter
        shown={list.items.length}
        total={list.total}
        capped={list.totalCapped}
        unknown={list.totalUnknown}
        noun="rules"
        loading={list.moreBusy}
        error={list.moreError}
        testid="rules-more"
        onmore={() => list.more()}
      />
    {/if}
    {#if mode.name === 'runs'}
      <div class="mt-8">
        {#key ran}
          <RuleRuns
            ruleId={mode.rule.rule_id as string}
            title={mode.rule.title}
            onclose={() => (mode = { name: 'list' })}
          />
        {/key}
      </div>
    {/if}
  {/if}
</PageShell>

{#if deleting}
  <ConfirmDialog
    title="Delete this rule?"
    confirmLabel="Delete rule"
    danger
    busy={busy !== null}
    onconfirm={() => void remove(deleting!)}
    oncancel={() => (deleting = null)}
  >
    <p class="text-body text-fg-1">
      “{deleting.title}” stops acting on photos. What it already did stays as it is.
    </p>
  </ConfirmDialog>
{/if}
