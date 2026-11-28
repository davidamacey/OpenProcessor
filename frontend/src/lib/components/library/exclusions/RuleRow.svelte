<script lang="ts">
  /**
   * One rule in the list: what it covers (a link to its page), its kind and level, the served
   * counts of what it leaves out, what waits for a decision and what is not processed yet, a
   * switch to turn it off and on, and the way into its review.
   */
  import { resolve } from '$app/paths';
  import Chip from '$components/ui/Chip.svelte';
  import type { ExclusionRule } from '$contracts/ts/libraryWire';
  import FaceImage from '$lib/components/library/people/FaceImage.svelte';
  import {
    exclusionWords,
    levelTone,
  } from '$lib/components/library/exclusions/exclusionWords.svelte';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';

  interface Props {
    rule: ExclusionRule;
    busy: boolean;
    onenabled: (enabled: boolean) => void;
  }
  let { rule, busy, onenabled }: Props = $props();

  // Rules of unnamed people share a label, so the counts tell their links apart (the visible text
  // stays first in the name, WCAG 2.5.3).
  const linkName = $derived(
    rule.n_excluded == null
      ? `${rule.subject_label}, ${rule.n_candidates.toLocaleString()} to review`
      : `${rule.subject_label}, ${plural(rule.n_excluded, 'photo')} left out, ${rule.n_candidates.toLocaleString()} to review`,
  );
  const base = $derived(
    `/library/exclusions/${encodeURIComponent(rule.rule_id)}` as `/library/${string}`,
  );
</script>

<li
  class="surface flex flex-wrap items-center gap-x-4 gap-y-2 p-3"
  data-testid="rule-row"
  data-rule-id={rule.rule_id}
>
  {#if rule.subject_kind === 'person'}
    <FaceImage url={rule.cover_url} size={96} class="size-12 shrink-0 rounded-full" />
  {/if}
  <div class="min-w-0 grow basis-60">
    <div class="flex flex-wrap items-center gap-2">
      <a
        class="min-w-0 truncate text-title font-semibold text-fg-1 hover:underline"
        href={resolve(libraryHref(base) as '/')}
        title={rule.subject_label}
        aria-label={linkName}
        data-testid="rule-link"
      >
        {rule.subject_label}
      </a>
      <Chip>{exclusionWords.kind(rule.subject_kind)}</Chip>
      <Chip tone={levelTone(rule.level)} title={exclusionWords.levelHelp(rule.level)}>
        {exclusionWords.level(rule.level)}
      </Chip>
      {#if !rule.enabled}<Chip icon="eye-off">Off</Chip>{/if}
    </div>
    <p
      class="mt-1 flex flex-wrap gap-x-4 text-meta text-fg-2 tabular-nums"
      data-testid="rule-counts"
    >
      {#if rule.n_excluded == null}
        <span data-testid="rule-count-unknown">Too many to count quickly</span>
      {:else}
        <span>{plural(rule.n_excluded, 'photo')} left out</span>
      {/if}
      <span>{rule.n_candidates.toLocaleString()} to review</span>
      {#if rule.n_waiting != null && rule.n_waiting > 0}
        <span class="text-warn-text">
          {rule.n_waiting.toLocaleString()} not processed yet
        </span>
      {/if}
    </p>
  </div>
  <div class="flex flex-wrap items-center gap-3">
    {#if rule.n_candidates > 0}
      <a
        class="btn btn-sm touch:min-h-11"
        href={resolve(libraryHref(`${base}/review` as `/library/${string}`) as '/')}
        aria-label="Review {plural(rule.n_candidates, 'photo')} of {rule.subject_label}"
        data-testid="rule-review-link"
      >
        Review {plural(rule.n_candidates, 'photo')}
      </a>
    {/if}
    <label class="flex min-h-6 items-center gap-2 text-body text-fg-2 touch:min-h-11">
      <input
        type="checkbox"
        checked={rule.enabled}
        disabled={busy}
        aria-label="Leave out photos of {rule.subject_label}"
        data-testid="rule-enabled"
        onchange={(e) => onenabled(e.currentTarget.checked)}
      />
      Leave these photos out
    </label>
  </div>
</li>
