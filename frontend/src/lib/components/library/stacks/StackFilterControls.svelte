<script lang="ts">
  /**
   * The stack and quality terms of the Photos list (the `list.filterbar` mount point). The
   * terms live in the address (`filterOf`); a term left out is the server's own choice, so the
   * first choice of each switch takes the term out. Other lists do not read these terms, so
   * nothing is drawn there.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import Segmented from '$components/ui/Segmented.svelte';
  import type { LibraryFilter } from '$contracts/ts/libraryWire';
  import { libraryPathOf, withStackTerms } from '$lib/library/libraryUrl';

  /** The stack term of the photo list (`LibraryFilter.collapse_stacks`): left out collapses. */
  const COLLAPSE_OPTIONS = [
    { value: 'collapsed', label: 'Collapsed', title: 'Show one photo for each stack' },
    { value: 'open', label: 'Open', title: 'Show every photo of every stack' },
  ];
  /** The quality term of the photo list (`LibraryFilter.quality`): left out follows the setting. */
  const QUALITY_OPTIONS = [
    { value: 'default', label: 'Default', title: 'Follow the hide low quality setting' },
    { value: 'low', label: 'Low quality', title: 'Only photos below the blur limit' },
    {
      value: 'ok',
      label: 'Not low quality',
      title: 'Leave out photos below the blur limit',
    },
  ];

  let { filter }: { filter: LibraryFilter } = $props();
  const onPhotos = $derived(libraryPathOf(page.url.pathname) === '/library');

  function go(terms: Parameters<typeof withStackTerms>[1]): void {
    void goto(resolve(withStackTerms(page.url, terms) as '/'), { reset: false });
  }
</script>

{#if onPhotos}
  <Segmented
    label="Stacks"
    showLabel
    size="sm"
    value={filter.collapse_stacks === false ? 'open' : 'collapsed'}
    options={COLLAPSE_OPTIONS}
    onchange={(v) => go({ collapse_stacks: v === 'open' ? false : null })}
  />
  <Segmented
    label="Quality"
    showLabel
    size="sm"
    value={filter.quality ?? 'default'}
    options={QUALITY_OPTIONS}
    onchange={(v) => go({ quality: v === 'default' ? null : v })}
  />
{/if}
