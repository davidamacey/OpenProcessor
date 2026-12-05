<script lang="ts">
  /**
   * The notice above a photo in the viewer when an exclusion rule covers it (mount point
   * `viewer.banner`): which rules, by the served reason, and a way to the rule. Nothing is drawn
   * for a photo no rule covers.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import type { PhotoDetail } from '$contracts/ts/libraryWire';
  import {
    exclusionWords,
    levelTone,
  } from '$lib/components/library/exclusions/exclusionWords.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';

  interface Props {
    photo: PhotoDetail;
  }
  let { photo }: Props = $props();

  const rules = $derived(photo.excluded_by);
  $effect(() => {
    if (rules.length > 0) void exclusionWords.ensure();
  });
  const target = $derived(
    rules.length === 1
      ? (`/library/exclusions/${encodeURIComponent(rules[0].rule_id)}` as `/library/${string}`)
      : ('/library/exclusions' as const),
  );
</script>

{#if rules.length > 0}
  <div
    class="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-warn-line bg-warn-soft px-4 py-2"
    role="status"
    data-testid="excluded-banner"
  >
    <Icon name="eye-off" size={16} class="shrink-0 text-warn-text" />
    <ul
      class="flex min-w-0 flex-1 flex-wrap items-center gap-x-3 gap-y-1 text-body text-warn-text"
    >
      {#each rules as r (r.rule_id)}
        <li class="flex items-center gap-2">
          <span>{r.reason_label}</span>
          <span
            class="chip chip-{levelTone(r.level)}"
            title={exclusionWords.levelHelp(r.level)}
            data-testid="excluded-level"
          >
            {exclusionWords.level(r.level)}
          </span>
        </li>
      {/each}
    </ul>
    <a
      class="inline-flex min-h-6 items-center text-body text-accent-text hover:underline touch:min-h-11"
      href={resolve(libraryHref(target) as '/')}
      data-testid="excluded-banner-link"
    >
      {rules.length === 1 ? 'See the rule' : 'See the rules'}
    </a>
  </div>
{/if}
