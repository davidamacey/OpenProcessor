<script lang="ts">
  /**
   * One applied filter as a chip: it names its kind and value ("Object: car", "Camera: Canon
   * EOS R5") and has a remove button with a tooltip. The remove target is 24px (44px of hit
   * area below md).
   */
  import Icon from '$components/ui/Icon.svelte';

  interface Props {
    /** The whole chip text, kind and value. */
    text: string;
    onremove: () => void;
    testid?: string;
  }
  let { text, onremove, testid = 'filter-chip' }: Props = $props();
</script>

<span class="chip chip-accent min-h-6 gap-1 pr-0.5" data-testid={testid}>
  <span class="max-w-64 truncate" title={text}>{text}</span>
  <button
    type="button"
    class="relative inline-flex size-5 items-center justify-center rounded-chip hover:bg-accent-line/30 max-md:after:absolute max-md:after:-inset-3 max-md:after:content-['']"
    aria-label="Remove filter {text}"
    title="Remove filter {text}"
    data-testid="filter-chip-remove"
    onclick={onremove}
  >
    <Icon name="x" size={12} />
  </button>
</span>
