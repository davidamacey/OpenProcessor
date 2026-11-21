<script lang="ts">
  /**
   * A face picture in a box the caller sizes: the served face thumbnail over a plain person
   * glyph, which shows while the picture loads and stays for a person with no cover. The
   * picture is decoration; the control around it carries the name.
   */
  import Icon from '$components/ui/Icon.svelte';
  import { faceSrc } from '$lib/api_libraryPeople';

  interface Props {
    /** The served thumbnail route of the face; null shows the glyph only. */
    url: string | null;
    /** The edge in pixels asked of the server (twice the box, for sharp screens). */
    size?: number;
    class?: string;
  }
  let { url, size = 320, class: className = '' }: Props = $props();

  let loaded = $state(false);
</script>

<span class="relative block overflow-hidden bg-surface-2 text-fg-3 {className}">
  {#if !loaded}
    <span class="absolute inset-0 flex items-center justify-center" aria-hidden="true">
      <Icon name="person" size={32} />
    </span>
  {/if}
  {#if url}
    <img
      src={faceSrc(url, size)}
      alt=""
      loading="lazy"
      decoding="async"
      draggable="false"
      class="absolute inset-0 size-full object-cover transition-opacity duration-200 {loaded
        ? 'opacity-100'
        : 'opacity-0'}"
      onload={() => (loaded = true)}
    />
  {/if}
</span>
