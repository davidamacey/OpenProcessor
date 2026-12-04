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

  // A closed section would leave the link at a bare heading: open it as the page moves there.
  function openTarget(href: string): void {
    const el = document.getElementById(href.slice(1));
    if (el instanceof HTMLDetailsElement) el.open = true;
  }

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
    <ul class="flex flex-wrap gap-1 text-meta">
      {#each links as link (link.href)}
        <li>
          <!-- eslint-disable svelte/no-navigation-without-resolve -- a same-page anchor, not a route -->
          <a
            class="chip chip-accent"
            href={link.href}
            onclick={() => openTarget(link.href)}
          >
            {link.label}
          </a>
          <!-- eslint-enable svelte/no-navigation-without-resolve -->
        </li>
      {/each}
    </ul>
  </nav>
{/if}
