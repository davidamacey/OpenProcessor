<script lang="ts">
  /**
   * A face picture in a box the caller sizes: the served face thumbnail over a plain person
   * glyph, which shows while the picture loads and stays for a person with no cover. The
   * picture is decoration; the control around it carries the name. The url is used as served
   * (its `c=` content key makes the answer immutable); a failed load is asked again twice.
   */
  import Icon from '$components/ui/Icon.svelte';
  import { resolveApiUrl } from '$lib/api';

  /** Waits before each new ask after a failed load (the face's crop is cut on its first request
   *  when the thumbnail job has not reached it, and a busy image engine answers 503). */
  const RETRY_DELAYS_MS = [1_500, 4_000];

  interface Props {
    /** The served thumbnail route of the face, content key included; null shows the glyph only. */
    url: string | null;
    /** On the first screen: fetched at once and first, not when it scrolls near. */
    eager?: boolean;
    class?: string;
  }
  let { url, eager = false, class: className = '' }: Props = $props();

  let loaded = $state(false);
  let attempt = $state(0);
  let timer: ReturnType<typeof setTimeout> | undefined;

  $effect(() => {
    void url;
    loaded = false;
    attempt = 0;
    return () => clearTimeout(timer);
  });

  function failed(): void {
    const wait = RETRY_DELAYS_MS[attempt];
    if (wait === undefined) return;
    timer = setTimeout(() => (attempt += 1), wait);
  }
</script>

<span class="relative block overflow-hidden bg-surface-2 text-fg-3 {className}">
  {#if !loaded}
    <span class="absolute inset-0 flex items-center justify-center" aria-hidden="true">
      <Icon name="person" size={32} />
    </span>
  {/if}
  {#if url}
    {#key attempt}
      <img
        src={resolveApiUrl(url)}
        alt=""
        loading={eager ? 'eager' : 'lazy'}
        fetchpriority={eager ? 'high' : undefined}
        decoding="async"
        draggable="false"
        class="absolute inset-0 size-full object-cover transition-opacity duration-200 {loaded
          ? 'opacity-100'
          : 'opacity-0'}"
        onload={() => (loaded = true)}
        onerror={failed}
      />
    {/key}
  {/if}
</span>
