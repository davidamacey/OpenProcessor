<script lang="ts">
  /**
   * What the people a share is for learn about each photo: the served choices (the library's
   * location policy decides which are allowed; a refused one stays in the list, off, with its
   * reason as the tooltip), and the help of the one chosen.
   */
  import Segmented from '$components/ui/Segmented.svelte';
  import type { DetailsChoice } from '$contracts/ts/libraryWire';

  interface Props {
    choices: DetailsChoice[];
    value: string;
    label?: string;
    onchange: (value: string) => void;
  }
  let {
    choices,
    value,
    label = 'What they see about each photo',
    onchange,
  }: Props = $props();

  const chosen = $derived(choices.find((c) => c.value === value));
</script>

<div class="flex flex-col gap-1" data-testid="details-picker">
  <Segmented
    {label}
    showLabel
    orientation="vertical"
    {value}
    options={choices.map((c) => ({
      value: c.value,
      label: c.label,
      disabled: !c.allowed,
      title: c.reason ?? undefined,
    }))}
    {onchange}
  />
  {#if chosen}
    <p class="text-meta text-fg-2" data-testid="details-help">{chosen.help}</p>
  {/if}
</div>
