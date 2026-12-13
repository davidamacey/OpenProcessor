<script lang="ts">
  /**
   * The stack, quality and expression (eyes, smile) terms of the Photos list (the `list.filterbar` mount point). The
   * terms live in the address (`filterOf`); a term left out is the server's own choice, so the
   * first choice of each switch takes the term out. Other lists do not read these terms, so
   * nothing is drawn there. The eyes and smile switches are drawn only while face recognition
   * is on for the library; with it off the server refuses the terms (409 `faces_off`).
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import Segmented from '$components/ui/Segmented.svelte';
  import type { LibraryFilter } from '$contracts/ts/libraryWire';
  import { getLibrarySettings } from '$lib/api_librarySettings';
  import { libraryPathOf, withStackTerms } from '$lib/library/libraryUrl';
  import { onMount } from 'svelte';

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

  /** The eyes term (`LibraryFilter.eyes`) of the photo list: left out keeps every photo. */
  const EYES_OPTIONS = [
    { value: 'any', label: 'Any', title: 'Do not filter by eyes' },
    {
      value: 'open',
      label: 'Open',
      icon: 'eye',
      title: 'Photos where the main faces have open eyes',
    },
    {
      value: 'closed',
      label: 'Closed',
      icon: 'eye-closed',
      title: 'Photos where a main face has closed eyes',
    },
  ] as const;
  /** The smile term (`LibraryFilter.smiling`): left out keeps every photo. */
  const SMILE_OPTIONS = [
    { value: 'any', label: 'Any', title: 'Do not filter by smile' },
    {
      value: 'yes',
      label: 'Smiling',
      icon: 'smile',
      title: 'Photos with a smiling main face',
    },
    { value: 'no', label: 'Not smiling', title: 'Photos without a smiling main face' },
  ] as const;

  let { filter }: { filter: LibraryFilter } = $props();
  let facesOn = $state(false);
  onMount(() => {
    const ctrl = new AbortController();
    getLibrarySettings(ctrl.signal).then(
      (s) => (facesOn = s.faces_enabled && s.faces_available),
      () => (facesOn = false),
    );
    return () => ctrl.abort();
  });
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
  {#if facesOn}
    <Segmented
      label="Eyes"
      showLabel
      size="sm"
      value={filter.eyes ?? 'any'}
      options={[...EYES_OPTIONS]}
      onchange={(v) => go({ eyes: v === 'any' ? null : v })}
    />
    <Segmented
      label="Smile"
      showLabel
      size="sm"
      value={filter.smiling === null ? 'any' : filter.smiling ? 'yes' : 'no'}
      options={[...SMILE_OPTIONS]}
      onchange={(v) => go({ smiling: v === 'any' ? null : v === 'yes' })}
    />
  {/if}
{/if}
