<script lang="ts">
  /**
   * One album or smart album in a grid: its cover, name and a line of facts, as a link to its
   * page. A collection with no cover shows its icon on a quiet tile. `extra` is a row of marks
   * under the facts (how sure a reading is, whether it has places).
   */
  import type { Snippet } from 'svelte';
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import type { IconName } from '$components/ui/iconRegistry';
  import CoveredPicture from '$components/privacy/CoveredPicture.svelte';
  import type { RedactBox } from '$contracts/ts/libraryWire';

  interface Props {
    href: string;
    title: string;
    detail: string;
    coverUrl: string | null;
    /** The served blur and cover of the cover photo. */
    redact?: readonly RedactBox[];
    redactPending?: boolean;
    icon: IconName;
    extra?: Snippet;
    testid?: string;
  }
  let {
    href,
    title,
    detail,
    coverUrl,
    redact = [],
    redactPending = false,
    icon,
    extra,
    testid = 'collection-card',
  }: Props = $props();
</script>

<a
  href={resolve(href as '/')}
  class="group flex min-w-0 flex-col gap-2 rounded-card focus-visible:outline-offset-2"
  data-testid={testid}
>
  <div
    class="flex aspect-[4/3] items-center justify-center overflow-hidden rounded-card bg-surface-2"
  >
    {#if coverUrl}
      <CoveredPicture
        src={coverUrl}
        boxes={redact}
        pending={redactPending}
        class="size-full transition duration-200 group-hover:scale-105"
      />
    {:else}
      <Icon name={icon} size={32} class="text-fg-3" />
    {/if}
  </div>
  <div class="min-w-0">
    <p class="line-clamp-2 text-body font-medium break-words text-fg-1" {title}>
      {title}
    </p>
    <p class="text-meta text-fg-2 tabular-nums">{detail}</p>
    {@render extra?.()}
  </div>
</a>
