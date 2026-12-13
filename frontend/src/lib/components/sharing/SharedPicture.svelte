<script lang="ts">
  /**
   * One served picture of a share. While the server says the picture is pending (`pending`), or
   * when the picture address answers an error (a 409 while its burned copy is made), a
   * placeholder is drawn instead; the picture is never swapped for another address.
   */
  import Icon from '$components/ui/Icon.svelte';
  import { resolveApiUrl } from '$lib/api';

  interface Props {
    src: string;
    pending: boolean;
    class?: string;
    width?: number;
    height?: number;
    alt?: string;
    loading?: 'lazy' | 'eager';
    'data-testid'?: string;
  }
  let {
    src,
    pending,
    class: className = '',
    width,
    height,
    alt = '',
    loading = 'eager',
    'data-testid': testid,
  }: Props = $props();

  let failedSrc = $state<string | null>(null);
  const shown = $derived(!pending && failedSrc !== src);
</script>

{#if shown}
  <img
    class={className}
    src={resolveApiUrl(src)}
    {alt}
    {width}
    {height}
    {loading}
    decoding="async"
    onerror={() => (failedSrc = src)}
    data-testid={testid}
  />
{:else}
  <span
    class="flex size-full min-h-16 min-w-16 items-center justify-center bg-surface-2 text-fg-2 {className}"
    role="img"
    aria-label={alt}
    data-testid="picture-placeholder"
  >
    <Icon name="no-photo" size={24} />
  </span>
{/if}
