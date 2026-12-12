<script lang="ts">
  /**
   * One stage as a switch in the Custom list: label, served description and note, and the
   * served `needs` and `needed_by` as sentences. A stage the server cannot run here shows the
   * served reason and stays off. Turning one off is only a request: the screen shows the
   * answer of the preview.
   */
  import type { StageRowShape } from '$lib/processing/stageShapes';

  interface Props {
    row: StageRowShape;
    checked: boolean;
    disabled?: boolean;
    /** Stage key to its served label, to name the stages in `needs` and `needed_by`. */
    labels: Record<string, string>;
    onchange: (on: boolean) => void;
  }
  let { row, checked, disabled = false, labels, onchange }: Props = $props();
  const helpId = $props.id();

  const name = (stage: string): string => labels[stage] ?? stage;
</script>

<label
  class="flex items-start gap-3 py-2 touch:min-h-11"
  data-testid="stage-row-{row.stage}"
>
  <input
    type="checkbox"
    class="mt-1"
    {checked}
    disabled={disabled || !row.available}
    aria-describedby={helpId}
    data-testid="stage-switch-{row.stage}"
    onchange={(e) => onchange(e.currentTarget.checked)}
  />
  <span class="min-w-0">
    <span class="block text-body text-fg-1">{row.label}</span>
    <span id={helpId} class="block text-meta text-fg-2">
      {row.description}
      {#if row.note}
        <span class="block" data-testid="stage-note-{row.stage}">{row.note}</span>
      {/if}
      {#if row.engine_note}
        <span class="block text-warn-text" data-testid="stage-engine-note-{row.stage}">
          {row.engine_note}
        </span>
      {/if}
      {#if !row.available && row.unavailable_reason}
        <span class="block text-warn-text" data-testid="stage-unavailable-{row.stage}">
          {row.unavailable_reason}
        </span>
      {/if}
      {#if row.needs.length > 0}
        <span class="block text-fg-3" data-testid="stage-needs-{row.stage}">
          Needs: {row.needs.map(name).join(', ')}.
        </span>
      {/if}
      {#if row.needs_any.length > 0}
        <span class="block text-fg-3" data-testid="stage-needs-any-{row.stage}">
          Needs one of: {row.needs_any.map(name).join(', ')}.
        </span>
      {/if}
      {#if row.needed_by.length > 0}
        <span class="block text-fg-3" data-testid="stage-needed-by-{row.stage}">
          Needed by: {row.needed_by.map(name).join(', ')}.
        </span>
      {/if}
    </span>
  </span>
</label>
