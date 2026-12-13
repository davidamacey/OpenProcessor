<script lang="ts">
  /**
   * What the memory holds: why the memory was made and what it is about, its chapters with their photos (each opens
   * in the viewer; a video opens at its highlight, with that frame and its time shown) and the cover marked, as the server serves them.
   */
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import { resolve } from '$app/paths';
  import FrameTileView from '$components/library/FrameTileView.svelte';
  import MomentBadge from '$components/library/MomentBadge.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Section from '$components/ui/Section.svelte';
  import type { Memory } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { tileHref } from '$lib/library/viewerContext';
  import MemoryWhy from './MemoryWhy.svelte';

  interface Props {
    memory: Memory;
  }
  let { memory }: Props = $props();

  // A chapter named like the memory would print the title a second time on the page.
  const chapterHeading = (title: string) => (title === memory.title ? 'Photos' : title);
</script>

<div class="flex flex-col gap-2" data-testid="memory-chapters">
  <MemoryWhy why={memory.why} about={memory.about} reasons={memory.reasons} />

  {#each memory.chapters as chapter (chapter.idx)}
    <Section
      title={chapterHeading(chapter.title)}
      description={chapter.caption ?? undefined}
    >
      <ul class="grid grid-cols-3 gap-2 sm:grid-cols-4 md:grid-cols-3 xl:grid-cols-4">
        {#each chapter.photos as photo (photo.image_id)}
          <li class="relative min-w-0">
            <a
              href={resolve(
                tileHref(photo, { context: 'timeline', filter: NO_FILTER }) as '/',
              )}
              class="relative block overflow-hidden rounded-card focus-visible:outline-offset-2"
              title={photo.moment
                ? `${photo.alt}. ${photo.moment.time_words}`
                : photo.alt}
              data-testid="chapter-photo"
              data-image-id={photo.image_id}
            >
              {#if photo.moment?.frame}
                <FrameTileView
                  frame={photo.moment.frame}
                  class="relative aspect-square w-full bg-surface-2"
                />
              {:else}
                <img
                  src={resolveApiUrl(photo.thumbnail_url)}
                  alt={photo.alt}
                  loading="lazy"
                  class="aspect-square w-full bg-surface-2 object-cover"
                />
              {/if}
              <RedactLayer
                boxes={photo.redact}
                pending={photo.redact_pending}
                aspect={photo.aspect}
              />
              {#if photo.moment}<MomentBadge moment={photo.moment} />{/if}
            </a>
            {#if photo.role === 'cover'}
              <span
                class="pointer-events-none absolute left-1 top-1 rounded-chip bg-surface-1"
                data-testid="cover-mark"
              >
                <Chip tone="accent">Cover</Chip>
              </span>
            {/if}
          </li>
        {/each}
      </ul>
    </Section>
  {/each}

  {#if memory.meanings.length > 0}
    <Section title="What is in it">
      <ul class="flex flex-wrap gap-2" data-testid="memory-meanings">
        {#each memory.meanings as meaning (meaning.meaning_id)}
          <li><Chip>{meaning.label}</Chip></li>
        {/each}
      </ul>
    </Section>
  {/if}
</div>
