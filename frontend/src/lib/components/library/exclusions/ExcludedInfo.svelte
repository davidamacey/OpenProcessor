<script lang="ts">
  /**
   * The photo info panel's section about exclusions (mount point `info.panel`): every rule that
   * covers the photo, by its served reason and level, each linking to the rule. It is absent for
   * a photo no rule covers.
   */
  import { resolve } from '$app/paths';
  import Chip from '$components/ui/Chip.svelte';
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

  $effect(() => {
    if (photo.excluded_by.length > 0) void exclusionWords.ensure();
  });
</script>

{#if photo.excluded_by.length > 0}
  <section
    class="px-4 py-3"
    aria-labelledby="info-exclusions"
    data-testid="info-exclusions"
  >
    <h2 id="info-exclusions" class="mb-1 text-body font-semibold text-fg-1">
      Left out by a rule
    </h2>
    <ul class="flex flex-col gap-1">
      {#each photo.excluded_by as r (r.rule_id)}
        <li class="flex flex-wrap items-center gap-2">
          <a
            class="min-h-6 py-0.5 text-body text-accent-text hover:underline touch:min-h-11 touch:py-2.5"
            href={resolve(
              libraryHref(
                `/library/exclusions/${encodeURIComponent(r.rule_id)}` as `/library/${string}`,
              ) as '/',
            )}
          >
            {r.reason_label}
          </a>
          <Chip tone={levelTone(r.level)}>{exclusionWords.level(r.level)}</Chip>
        </li>
      {/each}
    </ul>
  </section>
{/if}
