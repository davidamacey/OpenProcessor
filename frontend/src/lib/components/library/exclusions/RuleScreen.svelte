<script lang="ts">
  /**
   * One rule: what it covers, its level, on or off and note, the coverage (what is left out,
   * what waits for review, what is not processed yet) and the way into the review. A change is
   * written against the revision on screen. "Remove rule" applies at once and offers Undo.
   */
  import FollowedJob from '$lib/components/library/running/FollowedJob.svelte';
  import { onMount } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Section from '$components/ui/Section.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    ExclusionCoverage,
    ExclusionRule,
    JobRefWire,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    getExclusion,
    getExclusionCoverage,
    startExclusionSweep,
  } from '$lib/api_libraryExclusions';
  import FaceImage from '$lib/components/library/people/FaceImage.svelte';
  import CoveragePanel from '$lib/components/library/exclusions/CoveragePanel.svelte';
  import {
    removeRule,
    saveRuleNote,
    setRuleEnabled,
    setRuleLevel,
  } from '$lib/components/library/exclusions/exclusionActs';
  import {
    exclusionWords,
    levelTone,
  } from '$lib/components/library/exclusions/exclusionWords.svelte';
  import { formatDay } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { toastStore } from '$stores/toast.svelte';
  import { backTo } from '$lib/projectPaths';

  interface Props {
    ruleId: string;
  }
  let { ruleId }: Props = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let rule = $state<ExclusionRule | null>(null);
  let coverage = $state<ExclusionCoverage | null>(null);
  let coverageError = $state('');
  let note = $state('');
  let busy = $state(false);
  let sweeping = $state(false);
  let search = $state.raw<JobRefWire | null>(null);

  async function load(): Promise<void> {
    status = 'loading';
    try {
      rule = await getExclusion(ruleId);
      note = rule.note ?? '';
      status = 'ready';
    } catch (e) {
      error = e;
      status = 'failed';
      return;
    }
    await loadCoverage();
  }

  async function loadCoverage(): Promise<void> {
    coverageError = '';
    try {
      coverage = await getExclusionCoverage(ruleId);
    } catch (e) {
      coverage = null;
      coverageError = apiErrorText(e);
    }
  }

  async function reread(): Promise<void> {
    try {
      rule = await getExclusion(ruleId);
      note = rule.note ?? '';
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
    await loadCoverage();
  }

  onMount(() => {
    void load();
    void exclusionWords.ensure();
  });

  async function change(
    run: (r: ExclusionRule) => Promise<ExclusionRule | null>,
  ): Promise<void> {
    if (!rule || busy) return;
    busy = true;
    const next = await run(rule);
    busy = false;
    if (next) {
      rule = next;
      note = next.note ?? '';
      void loadCoverage();
    } else {
      void reread();
    }
  }

  async function sweep(): Promise<void> {
    if (sweeping) return;
    sweeping = true;
    try {
      search = await startExclusionSweep(ruleId);
      toastStore.success(`${search.kind_label} started`);
    } catch (e) {
      sweeping = false;
      toastStore.error(apiErrorText(e));
    }
  }

  async function remove(): Promise<void> {
    if (!rule || busy) return;
    busy = true;
    const ok = await removeRule(rule, () => undefined);
    busy = false;
    if (ok) await goto(resolve(libraryHref('/library/exclusions') as '/'));
  }

  const reviewPath = $derived(
    `/library/exclusions/${encodeURIComponent(ruleId)}/review` as `/library/${string}`,
  );
</script>

<PageShell data-testid="rule-screen">
  {#if status === 'loading'}
    <PageHeader
      title="Loading the rule"
      titleLoading
      describing
      back={backTo('/library/exclusions')}
    />
    <div data-testid="rule-loading"><Skeleton lines={6} /></div>
  {:else if status === 'failed' || !rule}
    <PageHeader title="Exclusion rule" back={backTo('/library/exclusions')} />
    <ErrorState title="This rule did not load" {error} onretry={() => void load()} />
  {:else}
    <PageHeader
      title={rule.subject_label}
      description="{exclusionWords.kind(rule.subject_kind)} rule, changed {formatDay(
        rule.updated_at,
      )}"
      back={backTo('/library/exclusions')}
    >
      {#snippet meta()}
        {#if rule!.subject_kind === 'person'}
          <FaceImage url={rule!.cover_url} class="size-12 shrink-0 rounded-full" />
        {/if}
        <Chip tone={levelTone(rule!.level)}>{exclusionWords.level(rule!.level)}</Chip>
        {#if !rule!.enabled}<Chip icon="eye-off">Off</Chip>{/if}
      {/snippet}
      {#snippet actions()}
        {#if rule!.n_candidates > 0}
          <a
            class="btn btn-primary touch:min-h-11"
            href={resolve(libraryHref(reviewPath) as '/')}
            data-testid="rule-review"
          >
            Review {plural(rule!.n_candidates, 'photo')}
          </a>
        {/if}
      {/snippet}
    </PageHeader>

    <Section title="Settings">
      <div class="surface flex flex-col gap-4 p-4">
        <div>
          <Segmented
            label="How much to exclude"
            showLabel
            value={rule.level}
            options={exclusionWords.levels.map((l) => ({
              value: l.value,
              label: l.label,
            }))}
            onchange={(v) => void change((r) => setRuleLevel(r, v))}
          />
          <p class="mt-1 text-caption text-fg-3" data-testid="rule-level-help">
            {exclusionWords.levelHelp(rule!.level)}
          </p>
        </div>
        <label class="flex min-h-6 items-center gap-2 text-body text-fg-1 touch:min-h-11">
          <input
            type="checkbox"
            checked={rule.enabled}
            disabled={busy}
            data-testid="rule-enabled"
            onchange={(e) =>
              void change((r) => setRuleEnabled(r, e.currentTarget.checked))}
          />
          Leave these photos out
        </label>
        <form
          class="flex flex-col gap-2"
          onsubmit={(e) => {
            e.preventDefault();
            void change((r) => saveRuleNote(r, note));
          }}
        >
          <label class="block text-body">
            <span class="mb-1 block text-meta text-fg-2">Note</span>
            <textarea
              class="input w-full"
              rows="2"
              maxlength="500"
              bind:value={note}
              data-testid="rule-note"></textarea>
            <span class="mt-1 block text-caption text-fg-3">
              A reminder for yourself of why this rule exists.
            </span>
          </label>
          <div>
            <Button
              type="submit"
              loading={busy}
              disabled={note.trim() === (rule.note ?? '')}
              title={note.trim() === (rule.note ?? '')
                ? 'The note has not changed'
                : undefined}
              data-testid="rule-note-save"
            >
              Save note
            </Button>
          </div>
        </form>
      </div>
    </Section>

    <Section
      title="Coverage"
      description="What the rule leaves out, and what is still waiting."
    >
      {#snippet actions()}
        {#if rule!.subject_kind === 'person'}
          <Button
            icon="refresh-cw"
            loading={sweeping}
            title="Look through your photos again for more of this person"
            data-testid="rule-sweep"
            onclick={() => void sweep()}
          >
            Search again
          </Button>
        {/if}
      {/snippet}
      {#if search}
        {#key search}
          <FollowedJob
            jobId={search.id}
            label={search.kind_label}
            bind:busy={sweeping}
            onended={reread}
          />
        {/key}
      {/if}
      {#if coverage}
        <CoveragePanel {coverage} />
      {:else if coverageError}
        <p class="text-danger-text" role="alert" data-testid="coverage-error">
          {coverageError}
        </p>
        <Button
          size="sm"
          icon="refresh-cw"
          class="mt-2"
          onclick={() => void loadCoverage()}
        >
          Try again
        </Button>
      {:else}
        <div data-testid="coverage-loading"><Skeleton lines={4} /></div>
      {/if}
    </Section>

    <Section title="Remove this rule">
      <p class="mb-2 text-body text-fg-2">
        Everything the rule left out comes back. You can undo this.
      </p>
      <Button
        variant="danger"
        icon="trash"
        loading={busy}
        data-testid="rule-remove"
        onclick={() => void remove()}
      >
        Remove rule
      </Button>
    </Section>
  {/if}
</PageShell>
