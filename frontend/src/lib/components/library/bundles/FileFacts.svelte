<script lang="ts">
  /**
   * One file of a photo, in the info panel: its served kind (JPEG, CR2, ...), size, and a link that
   * downloads the file as stored. The kind and size are served; nothing is worked out here.
   */
  import Icon from '$components/ui/Icon.svelte';
  import { formatBytes } from '$lib/format/bytes';

  let {
    format,
    sizeBytes,
    href,
    name,
  }: { format: string; sizeBytes: number; href: string; name: string } = $props();
</script>

<span
  class="flex flex-wrap items-center gap-x-2 text-meta text-fg-2"
  data-testid="file-facts"
>
  <span class="tabular-nums"
    >{format === '' ? 'File' : format} · {formatBytes(sizeBytes)}</span
  >
  <!-- eslint-disable svelte/no-navigation-without-resolve -- a served file URL that downloads, not a SvelteKit route -->
  <a
    class="inline-flex min-h-6 items-center gap-1 text-accent-text hover:underline max-md:min-h-11"
    {href}
    download={name}
    aria-label={`Download ${name}`}
    data-testid="file-download"
  >
    <Icon name="download" size={14} />
    Download
  </a>
  <!-- eslint-enable svelte/no-navigation-without-resolve -->
</span>
