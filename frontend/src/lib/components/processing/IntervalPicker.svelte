<script lang="ts">
  /**
   * How often a still is taken from a video: one of the served intervals, in seconds. A pick
   * only asks the editor for a preview; the server refuses an interval it does not offer.
   */
  import Segmented from '$components/ui/Segmented.svelte';

  interface Props {
    intervals: number[];
    value: number;
    disabled?: boolean;
    onpick: (seconds: number) => void;
  }
  let { intervals, value, disabled = false, onpick }: Props = $props();
</script>

<div data-testid="interval-picker">
  <Segmented
    label="A still every"
    showLabel
    options={intervals.map((s) => ({ value: String(s), label: `${s} s`, disabled }))}
    value={String(value)}
    onchange={(v) => onpick(Number(v))}
  />
</div>
