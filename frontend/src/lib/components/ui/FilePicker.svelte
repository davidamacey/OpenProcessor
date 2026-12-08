<script lang="ts">
  /**
   * A file field: a styled button that opens the browser's own file picker, and the name of
   * what was chosen beside it. The native `<input type="file">` stays in the page (visually
   * hidden, never `display: none`), so the keyboard, the form, `required` validation and
   * assistive tech all work as they do on a bare input; the button is its `<label>`, and
   * pressing it opens the picker
   * (https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/input/file).
   * The field label and the button together name the input; the chosen file describes it.
   * `onchange` gets the chosen files (none when a pick was cleared).
   */
  import { plural } from '$lib/format/plural';
  import Icon from './Icon.svelte';
  import type { IconName } from './iconRegistry';

  interface Props {
    /** The field's name in words ("Audio file"); drawn above the button unless `hideLabel`. */
    label: string;
    /** The label stays for assistive tech when the screen already says what the field is. */
    hideLabel?: boolean;
    buttonLabel?: string;
    icon?: IconName;
    size?: 'sm' | 'md';
    accept?: string;
    multiple?: boolean;
    required?: boolean;
    disabled?: boolean;
    /** Working: the input is off and the button shows a spinner. */
    busy?: boolean;
    name?: string;
    /** The test id of the native input. */
    testid?: string;
    /** What is said while nothing is chosen (the browser's own words for it). */
    emptyText?: string;
    onchange: (files: File[]) => void;
  }
  let {
    label,
    hideLabel = false,
    buttonLabel = 'Choose file',
    icon,
    size = 'md',
    accept,
    multiple = false,
    required = false,
    disabled = false,
    busy = false,
    name,
    testid,
    emptyText = 'No file chosen',
    onchange,
  }: Props = $props();

  const uid = $props.id();
  let input = $state<HTMLInputElement | null>(null);
  let names = $state<string[]>([]);

  const summary = $derived(
    names.length === 0
      ? emptyText
      : names.length === 1
        ? names[0]!
        : plural(names.length, 'file'),
  );
  const off = $derived(disabled || busy);

  function changed(e: Event & { currentTarget: HTMLInputElement }): void {
    const files = Array.from(e.currentTarget.files ?? []);
    names = files.map((f) => f.name);
    onchange(files);
  }

  /** Forgets the chosen files, so the same file can be picked again. */
  export function clear(): void {
    if (input) input.value = '';
    names = [];
  }
</script>

<div class="flex min-w-0 flex-col gap-1">
  <span id="{uid}-label" class={hideLabel ? 'sr-only' : 'block text-meta text-fg-2'}>
    {label}
  </span>
  <div class="relative flex min-w-0 items-center gap-2">
    <input
      bind:this={input}
      id="{uid}-input"
      class="peer sr-only"
      type="file"
      {accept}
      {multiple}
      {required}
      {name}
      disabled={off}
      aria-labelledby={hideLabel ? `${uid}-button` : `${uid}-label ${uid}-button`}
      aria-describedby="{uid}-name"
      data-testid={testid}
      onchange={changed}
    />
    <label
      id="{uid}-button"
      for="{uid}-input"
      class="{size === 'sm'
        ? 'btn-sm'
        : 'btn touch:min-h-11'} shrink-0 peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-accent {off
        ? 'cursor-not-allowed opacity-60'
        : ''}"
      aria-busy={busy || undefined}
    >
      {#if busy}
        <Icon name="loader-circle" size={size === 'sm' ? 14 : 16} class="animate-spin" />
      {:else if icon}
        <Icon name={icon} size={size === 'sm' ? 14 : 16} />
      {/if}
      {buttonLabel}
    </label>
    <span
      id="{uid}-name"
      class="min-w-0 truncate text-meta text-fg-2"
      title={names.length > 0 ? names.join(', ') : undefined}
      aria-live="polite"
      data-testid="file-picker-name"
    >
      {summary}
    </span>
  </div>
</div>
