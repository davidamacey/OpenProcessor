<script lang="ts">
  /**
   * A row of links to every section the search leaves, so a long list of shortcuts is not one
   * scroll: a link moves to the section's heading (same-page anchors, which the sections carry as
   * ids).
   */
  import {
    groupLabel,
    visibleContexts,
    visibleGroups,
  } from '$components/settings/keymap/keymapModel';
  import type { KeymapCardController } from '$components/settings/keymap/keymapCardController.svelte';

  let { ctl }: { ctl: KeymapCardController } = $props();

  const links = $derived([
    ...visibleGroups(ctl.matches).map((g) => ({
      href: `#group-${g}`,
      label: groupLabel(g),
    })),
    ...visibleContexts(ctl.matches).map(({ ctx }) => ({
      href: `#context-${ctx.id}`,
      label: ctx.label,
    })),
  ]);
</script>

{#if links.length > 1}
  <nav
    class="mb-3"
    aria-label="Jump to a section of the shortcuts"
    data-testid="keymap-jump"
  >
    <ul class="flex flex-wrap gap-x-3 gap-y-1 text-meta">
      {#each links as link (link.href)}
        <li>
          <!-- eslint-disable svelte/no-navigation-without-resolve -- a same-page anchor, not a route -->
          <a
            class="inline-flex min-h-6 items-center text-accent-text hover:underline"
            href={link.href}
          >
            {link.label}
          </a>
          <!-- eslint-enable svelte/no-navigation-without-resolve -->
        </li>
      {/each}
    </ul>
  </nav>
{/if}
