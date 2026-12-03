<script lang="ts">
  /**
   * Adds a calendar from an ICS file or from a link to one. The server answers the account it
   * made, or says why it could not read the calendar; that sentence is shown as sent.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import type { CalendarAccount } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { addIcsFile, addIcsLink } from '$lib/api_libraryCalendar';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    onclose: () => void;
    onadded: (account: CalendarAccount) => void;
  }
  let { onclose, onadded }: Props = $props();

  let way = $state<'file' | 'link'>('file');
  let file = $state<File | null>(null);
  let link = $state('');
  let busy = $state(false);
  let error = $state<string | null>(null);
  const ready = $derived(way === 'file' ? file !== null : link.trim() !== '');

  async function add(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (busy || !ready) return;
    busy = true;
    error = null;
    try {
      const added =
        way === 'file' && file ? await addIcsFile(file) : await addIcsLink(link.trim());
      toastStore.success(`${added.display_name} added`);
      onadded(added);
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<Modal
  label="Add a calendar file or link"
  onclose={busy ? undefined : onclose}
  data-testid="ics-dialog"
>
  <h2 class="mb-3 text-title font-semibold text-fg-1">Add a calendar file or link</h2>
  <form class="flex flex-col gap-3" onsubmit={add}>
    <Segmented
      label="Where the calendar is"
      value={way}
      onchange={(v) => (way = v as 'file' | 'link')}
      options={[
        { value: 'file', label: 'File' },
        { value: 'link', label: 'Link' },
      ]}
    />
    {#if way === 'file'}
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Calendar file (.ics)</span>
        <input
          class="input w-full"
          type="file"
          accept=".ics,text/calendar"
          data-testid="ics-file"
          onchange={(e) => (file = e.currentTarget.files?.[0] ?? null)}
        />
        <span class="mt-1 block text-caption text-fg-3">
          A calendar exported from another app. It is a snapshot of that day.
        </span>
      </label>
    {:else}
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Link to a calendar</span>
        <input
          class="input w-full"
          type="url"
          bind:value={link}
          placeholder="https://"
          data-testid="ics-url"
        />
        <span class="mt-1 block text-caption text-fg-3">
          A shared or public calendar address, often ending in .ics.
        </span>
      </label>
    {/if}
    {#if error}
      <p class="text-body text-danger-text" role="alert" data-testid="ics-error">
        {error}
      </p>
    {/if}
    <div class="mt-1 flex justify-end gap-2">
      <Button onclick={onclose} disabled={busy}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={!ready}
        data-testid="ics-add"
      >
        Add calendar
      </Button>
    </div>
  </form>
</Modal>
