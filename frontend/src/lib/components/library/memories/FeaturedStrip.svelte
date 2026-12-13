<script lang="ts">
  /**
   * Today's featured photos from earlier years, in a row that scrolls sideways on a narrow screen. Each
   * photo opens in the viewer. The strip is left out when the server has none for today.
   */
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import { resolve } from '$app/paths';
  import Section from '$components/ui/Section.svelte';
  import type { FeaturedPhoto } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { yearsAgo } from './memoryText';

  interface Props {
    photos: FeaturedPhoto[];
  }
  let { photos }: Props = $props();
</script>

<Section
  title="Featured photos"
  description="Photos from earlier years, a new set each day"
>
  <ul class="flex gap-3 overflow-x-auto pb-2" data-testid="featured-strip">
    {#each photos as p (p.image_id)}
      <li class="shrink-0">
        <a
          href={resolve(
            libraryHref(`/library/photo/${encodeURIComponent(p.image_id)}`) as '/',
          )}
          class="flex flex-col gap-1 rounded-card focus-visible:outline-offset-2"
          aria-label="{yearsAgo(p.years_ago)}: {p.alt}"
          title={p.alt}
          data-testid="featured-photo"
          data-image-id={p.image_id}
        >
          <span class="relative block h-32" style:aspect-ratio={p.aspect}>
            <img
              src={resolveApiUrl(p.thumbnail_url)}
              alt=""
              loading="lazy"
              class="size-full rounded-card bg-surface-2 object-cover"
            />
            <RedactLayer boxes={p.redact} pending={p.redact_pending} aspect={p.aspect} />
          </span>
          <span class="text-meta text-fg-2 tabular-nums">{yearsAgo(p.years_ago)}</span>
        </a>
      </li>
    {/each}
  </ul>
</Section>
