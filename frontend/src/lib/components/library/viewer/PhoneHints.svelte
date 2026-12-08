<script lang="ts">
  /**
   * What the person's phone read in one photo, marked as the phone's and shown after the
   * server's own values. Each hint carries its served words and the device it came from: text is
   * shown as text, labels as chips, a score as a number. Collapsed until opened. Nothing is drawn
   * when the phone sent no hints.
   */
  import type { MediaNoun } from '$lib/library/mediaKind';
  import Icon from '$components/ui/Icon.svelte';
  import type {
    LabelsHintPayload,
    PhotoHint,
    ScoreHintPayload,
    TextHintPayload,
  } from '$contracts/ts/libraryWire';

  interface Props {
    hints: PhotoHint[];
    /** What the opened item is called in the sentence: "photo" or "video". */
    noun?: MediaNoun;
  }
  let { hints, noun = 'photo' }: Props = $props();

  const asText = (h: PhotoHint) => (h.payload as TextHintPayload).lines;
  const asLabels = (h: PhotoHint) => (h.payload as LabelsHintPayload).labels;
  const asScore = (h: PhotoHint) => h.payload as ScoreHintPayload;
  const isText = (h: PhotoHint) => 'lines' in h.payload;
  const isLabels = (h: PhotoHint) => 'labels' in h.payload;
</script>

{#if hints.length > 0}
  <details class="group px-4 py-3" data-testid="phone-hints">
    <summary
      class="flex min-h-6 cursor-pointer items-center gap-1.5 touch:min-h-11"
      title="What your phone read in this {noun}. The values above are the server's own."
    >
      <Icon name="smartphone" size={14} class="text-fg-3" />
      <h2 id="info-phone" class="text-body font-semibold text-fg-1">From your phone</h2>
    </summary>
    <ul class="mt-2 flex flex-col gap-3">
      {#each hints as h, i (i)}
        <li data-testid="phone-hint">
          <p class="text-meta text-fg-2">
            {h.label}{#if h.device}<span class="text-fg-3"> · {h.device}</span>{/if}
          </p>
          {#if isText(h)}
            <p
              class="mt-1 text-body whitespace-pre-line text-fg-1"
              data-testid="phone-hint-text"
            >
              {asText(h)
                .map((l) => l.text)
                .join('\n')}
            </p>
          {:else if isLabels(h)}
            <ul class="mt-1 flex flex-wrap gap-1.5">
              {#each asLabels(h) as l (l.label)}
                <li class="chip" data-testid="phone-hint-chip">{l.label}</li>
              {/each}
            </ul>
          {:else}
            <p
              class="mt-1 text-body text-fg-1 tabular-nums"
              data-testid="phone-hint-score"
            >
              {asScore(h).name}: {asScore(h).value.toLocaleString()}
            </p>
          {/if}
        </li>
      {/each}
    </ul>
  </details>
{/if}
