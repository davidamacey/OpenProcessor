<script lang="ts">
  /**
   * The choices that belong to one kind of document: captions for a book, the year and the days
   * for a printed calendar, the sizes and the border for prints, the columns for a contact
   * sheet. The sizes on offer are the served print sizes; the form holds the choice.
   */
  import type { PrintCreateForm } from './printCreateForm.svelte';
  import { WEEK_STARTS, monthName, weekdayName } from './printWords';

  interface Props {
    form: PrintCreateForm;
  }
  let { form }: Props = $props();
  const MONTHS = Array.from({ length: 12 }, (_, i) => i + 1);
</script>

{#if form.kind === 'book'}
  <label class="flex min-h-9 items-center gap-2 touch:min-h-11">
    <input type="checkbox" bind:checked={form.captions} data-testid="print-captions" />
    <span class="text-body text-fg-1">Add captions under the photos</span>
  </label>
{:else if form.kind === 'calendar'}
  <div class="grid grid-cols-1 gap-3 sm:grid-cols-3" data-testid="print-calendar-options">
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Year</span>
      <input
        class="input w-full touch:min-h-11"
        type="number"
        step="1"
        bind:value={form.year}
        data-testid="print-year"
      />
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">First month</span>
      <select
        class="select w-full touch:min-h-11"
        bind:value={form.startMonth}
        data-testid="print-start-month"
      >
        {#each MONTHS as m (m)}
          <option value={m}>{monthName(m)}</option>
        {/each}
      </select>
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Week starts on</span>
      <select
        class="select w-full touch:min-h-11"
        bind:value={form.weekStarts}
        data-testid="print-week-starts"
      >
        <option value={null}>The library's usual day</option>
        {#each WEEK_STARTS as w (w)}
          <option value={w}>{weekdayName(w)}</option>
        {/each}
      </select>
    </label>
  </div>
  <div class="flex flex-col gap-1">
    <label class="flex min-h-9 items-center gap-2 touch:min-h-11">
      <input type="checkbox" bind:checked={form.holidays} data-testid="print-holidays" />
      <span class="text-body text-fg-1">Show public holidays</span>
    </label>
    <label class="flex min-h-9 items-center gap-2 touch:min-h-11">
      <input
        type="checkbox"
        bind:checked={form.birthdays}
        data-testid="print-birthdays"
      />
      <span class="text-body text-fg-1">Show the birthdays of the people you named</span>
    </label>
  </div>
{:else if form.kind === 'prints'}
  <fieldset class="flex flex-col gap-1" data-testid="print-sizes">
    <legend class="mb-1 text-meta text-fg-2">Sizes</legend>
    {#each form.profiles.print_sizes as size (size.print_size_id)}
      <label class="flex min-h-9 items-center gap-2 touch:min-h-11">
        <input
          type="checkbox"
          checked={form.sizeIds.includes(size.print_size_id)}
          onchange={() => form.toggleSize(size.print_size_id)}
          data-testid="print-size"
          data-size-id={size.print_size_id}
        />
        <span class="text-body text-fg-1">{size.title}</span>
      </label>
    {/each}
  </fieldset>
  <label class="block text-body sm:max-w-48">
    <span class="mb-1 block text-meta text-fg-2">White border, in millimetres</span>
    <input
      class="input w-full touch:min-h-11"
      type="number"
      min="0"
      step="1"
      bind:value={form.borderMm}
      data-testid="print-border"
    />
    <span class="mt-1 block text-caption text-fg-3">0 fills the whole print.</span>
  </label>
{:else if form.kind === 'contact_sheet'}
  <div class="flex flex-col gap-2">
    <label class="block text-body sm:max-w-48">
      <span class="mb-1 block text-meta text-fg-2">Photos across</span>
      <input
        class="input w-full touch:min-h-11"
        type="number"
        min="1"
        step="1"
        bind:value={form.columns}
        data-testid="print-columns"
      />
    </label>
    <label class="flex min-h-9 items-center gap-2 touch:min-h-11">
      <input
        type="checkbox"
        bind:checked={form.fileNames}
        data-testid="print-file-names"
      />
      <span class="text-body text-fg-1">Write each file name under its photo</span>
    </label>
    <label class="flex min-h-9 items-center gap-2 touch:min-h-11">
      <input type="checkbox" bind:checked={form.dates} data-testid="print-dates" />
      <span class="text-body text-fg-1">Write each date under its photo</span>
    </label>
  </div>
{/if}
