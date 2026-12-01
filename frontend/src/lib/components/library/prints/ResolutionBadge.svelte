<script lang="ts">
  /**
   * How sharp a photo prints in its box: the server's sentence for the level it computed, tinted
   * by that level, with the resolution as the tooltip. A photo that is not there has no level and
   * shows nothing.
   */
  import { RESOLUTION_TONES } from './printWords';

  interface Props {
    level: string | null;
    words: string | null;
    ppi: number | null;
  }
  let { level, words, ppi }: Props = $props();
</script>

{#if level !== null && words !== null}
  <span
    class="chip {RESOLUTION_TONES[level] ? `chip-${RESOLUTION_TONES[level]}` : ''}"
    title={ppi === null
      ? undefined
      : `${Math.round(ppi).toLocaleString()} pixels per inch`}
    data-testid="resolution-badge"
    data-level={level}
  >
    {words}
  </span>
{/if}
