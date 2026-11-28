<script lang="ts">
  /**
   * Exclusions: the rules that keep a person, an object, text, dates, a date or holiday of every
   * year, a place or an album out of the library's views, memories and projects. Each rule shows
   * the served counts of what it leaves out and what waits for a decision; a new rule opens
   * with the served preview. The menu entries "Exclude…" of a person and an object chip land
   * here with the subject filled in. Files are never touched.
   */
  import { onMount } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { ExclusionRule } from '$contracts/ts/libraryWire';
  import { getExclusions } from '$lib/api_libraryExclusions';
  import BodyLinkSwitch from '$lib/components/library/exclusions/BodyLinkSwitch.svelte';
  import {
    announceRuleAdded,
    setRuleEnabled,
  } from '$lib/components/library/exclusions/exclusionActs';
  import { exclusionWords } from '$lib/components/library/exclusions/exclusionWords.svelte';
  import ResetDialog from '$lib/components/library/exclusions/ResetDialog.svelte';
  import RuleEditor from '$lib/components/library/exclusions/RuleEditor.svelte';
  import RuleRow from '$lib/components/library/exclusions/RuleRow.svelte';
  import { emptyDraft, type Draft } from '$lib/components/library/exclusions/ruleDraft';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let rules = $state<ExclusionRule[]>([]);
  let busyRule = $state<string | null>(null);
  let editing = $state<Draft | null>(null);
  let resetting = $state(false);

  async function load(quiet = false): Promise<void> {
    if (!quiet) status = 'loading';
    try {
      const answer = await getExclusions();
      exclusionWords.keep(answer.options);
      rules = answer.rules;
      status = 'ready';
    } catch (e) {
      error = e;
      status = 'failed';
    }
  }

  /** The form a menu entry asks for: `?new=person&person=<id>` or `?new=class&class=<name>`. */
  function requested(): Draft | null {
    const params = page.url.searchParams;
    const kind = params.get('new');
    if (kind === 'person' && params.get('person')) {
      return { ...emptyDraft('person'), personId: params.get('person') ?? '' };
    }
    if (kind === 'class' && params.get('class')) {
      return { ...emptyDraft('class'), className: params.get('class') ?? '' };
    }
    return null;
  }

  onMount(() => {
    editing = requested();
    void load();
  });

  async function closeEditor(): Promise<void> {
    editing = null;
    if (page.url.searchParams.has('new')) {
      await goto(resolve(libraryHref('/library/exclusions') as '/'), {
        replaceState: true,
      });
    }
  }

  async function toggle(rule: ExclusionRule, enabled: boolean): Promise<void> {
    busyRule = rule.rule_id;
    const next = await setRuleEnabled(rule, enabled);
    busyRule = null;
    if (next) rules = rules.map((r) => (r.rule_id === next.rule_id ? next : r));
    else void load(true);
  }
</script>

<PageShell data-testid="exclusions-screen">
  <PageHeader
    title="Exclusions"
    description={status === 'ready' && rules.length > 0
      ? plural(rules.length, 'rule')
      : 'Keep people, objects, dates and places out of your views and memories.'}
  >
    {#snippet actions()}
      {#if status === 'ready' && rules.length > 0}
        <Button
          variant="ghost"
          icon="trash"
          data-testid="exclusions-reset"
          onclick={() => (resetting = true)}
        >
          Remove all rules
        </Button>
      {/if}
      {#if status === 'ready'}
        <Button
          variant={rules.length === 0 ? 'secondary' : 'primary'}
          icon="plus"
          data-testid="exclusions-new"
          onclick={() => (editing = emptyDraft())}
        >
          New rule
        </Button>
      {/if}
    {/snippet}
  </PageHeader>

  {#if status === 'loading'}
    <ul class="flex flex-col gap-3" data-testid="exclusions-loading">
      {#each [0, 1, 2] as i (i)}
        <li class="surface p-3"><Skeleton lines={2} /></li>
      {/each}
    </ul>
  {:else if status === 'failed'}
    <ErrorState title="Your rules did not load" {error} onretry={() => void load()} />
  {:else if rules.length === 0}
    <EmptyState
      icon="ban"
      title="No exclusion rules yet"
      description="A rule keeps a person, an object, text, dates or a place out of your views, memories and projects. Your files are never changed."
    >
      {#snippet action()}
        <Button
          variant="primary"
          icon="plus"
          data-testid="exclusions-new-empty"
          onclick={() => (editing = emptyDraft())}
        >
          New rule
        </Button>
      {/snippet}
    </EmptyState>
  {:else}
    <ul class="flex flex-col gap-3" data-testid="exclusions-list">
      {#each rules as rule (rule.rule_id)}
        <RuleRow
          {rule}
          busy={busyRule === rule.rule_id}
          onenabled={(on) => void toggle(rule, on)}
        />
      {/each}
    </ul>
  {/if}

  {#if status === 'ready'}<BodyLinkSwitch />{/if}
</PageShell>

{#if editing}
  <RuleEditor
    initial={editing}
    onclose={() => void closeEditor()}
    oncreated={(created) => {
      announceRuleAdded(created, () => void load(true));
      void closeEditor();
      void load(true);
    }}
  />
{/if}
{#if resetting}
  <ResetDialog onclose={() => (resetting = false)} onreset={() => void load(true)} />
{/if}
