<script lang="ts">
  /**
   * "Add birth date" / "Change birth date": a day, a month and an optional year. The server holds
   * the rules (a day the month lacks, a date in the future) and its own sentence is shown when it
   * refuses; "Remove birth date" clears it.
   */
  import Modal from '$components/Modal.svelte';
  import { NO_BIRTH_DATE } from '$lib/components/library/people/personStore.svelte';
  import type { BirthDate } from '$lib/library/wireStage0';

  interface Props {
    /** The date now, or null while the person has none. */
    birth: BirthDate | null;
    /** Saves the date; the served refusal comes back as `error`. */
    onsave: (birth: BirthDate) => Promise<{ ok: true } | { ok: false; error: string }>;
    onclose: () => void;
  }
  let { birth, onsave, onclose }: Props = $props();

  // the fields start at the date and are the person's edit

  // svelte-ignore state_referenced_locally
  let day = $state(birth?.day ? String(birth.day) : '');
  // svelte-ignore state_referenced_locally
  let month = $state(birth?.month ? String(birth.month) : '');
  // svelte-ignore state_referenced_locally
  let year = $state(birth?.year ? String(birth.year) : '');
  let busy = $state(false);
  let error = $state<string | null>(null);
  const has = $derived(birth !== null && birth.month !== null);
  const months = Array.from({ length: 12 }, (_, i) => ({
    value: String(i + 1),
    label: new Intl.DateTimeFormat('en', { month: 'long' }).format(new Date(2000, i, 1)),
  }));
  const ready = $derived(day.trim() !== '' && month !== '');

  async function run(next: BirthDate): Promise<void> {
    if (busy) return;
    busy = true;
    error = null;
    const res = await onsave(next);
    busy = false;
    if (res.ok) onclose();
    else error = res.error;
  }

  function submit(e: SubmitEvent): void {
    e.preventDefault();
    if (!ready) return;
    void run({
      day: Number(day),
      month: Number(month),
      year: year.trim() === '' ? null : Number(year),
    });
  }

  function focus(node: HTMLInputElement): void {
    node.focus();
  }
</script>

<Modal
  label={has ? 'Change birth date' : 'Add birth date'}
  onclose={busy ? undefined : onclose}
>
  <h3 class="mb-3 text-title font-semibold text-fg-1">
    {has ? 'Change birth date' : 'Add birth date'}
  </h3>
  <form onsubmit={submit}>
    <div class="mb-1 flex flex-wrap gap-3">
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Day</span>
        <input
          type="text"
          class="input w-20 max-md:min-h-11"
          bind:value={day}
          maxlength="2"
          inputmode="numeric"
          data-testid="birth-day"
          use:focus
        />
      </label>
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Month</span>
        <select
          class="select max-md:min-h-11"
          bind:value={month}
          data-testid="birth-month"
        >
          <option value="">Choose</option>
          {#each months as m (m.value)}
            <option value={m.value}>{m.label}</option>
          {/each}
        </select>
      </label>
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Year (optional)</span>
        <input
          type="text"
          class="input w-28 max-md:min-h-11"
          bind:value={year}
          maxlength="4"
          inputmode="numeric"
          data-testid="birth-year"
        />
      </label>
    </div>
    <p class="mb-3 text-caption text-fg-3">
      Stays on this computer. With a year, photos show their age; without one, only the
      birthday is used.
    </p>
    {#if error}
      <p class="mb-3 text-body text-danger-text" role="alert" data-testid="birth-error">
        {error}
      </p>
    {/if}
    <div class="flex flex-wrap justify-end gap-2">
      {#if has}
        <button
          type="button"
          class="btn btn-ghost mr-auto max-md:min-h-11"
          disabled={busy}
          data-testid="birth-remove"
          onclick={() => void run(NO_BIRTH_DATE)}>Remove birth date</button
        >
      {/if}
      <button type="button" class="btn max-md:min-h-11" disabled={busy} onclick={onclose}
        >Cancel</button
      >
      <button
        type="submit"
        class="btn btn-primary max-md:min-h-11"
        disabled={!ready || busy}
        aria-busy={busy}
        data-testid="birth-save"
      >
        {busy ? 'Saving…' : 'Save birth date'}
      </button>
    </div>
  </form>
</Modal>
