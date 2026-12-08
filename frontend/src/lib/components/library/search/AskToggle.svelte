<script lang="ts">
  /**
   * "Ask in your own words": a switch that sends the box as a question (`POST {L}/search/ask`) instead
   * of a sentence. The server reads it by rules (favorites, a quoted phrase, videos, a color, then the
   * sentence); no model is asked. It is offered only when the library's served `questions` setting is
   * not `off`; with it off, or unread, nothing is drawn.
   */
  interface Props {
    /** The served `LibrarySettings.questions`; null when the settings are not read. */
    questions: string | null;
    on: boolean;
    onchange: (on: boolean) => void;
  }
  let { questions, on, onchange }: Props = $props();
</script>

{#if questions && questions !== 'off'}
  <label class="flex items-center gap-2 text-body text-fg-1 touch:min-h-11">
    <input
      type="checkbox"
      role="switch"
      checked={on}
      data-testid="ask-toggle"
      onchange={(e) => onchange(e.currentTarget.checked)}
    />
    Ask in your own words
  </label>
{/if}
