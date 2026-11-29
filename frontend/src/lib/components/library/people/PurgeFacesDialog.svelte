<script lang="ts">
  /**
   * "Remove faces found so far": the served counts of what would be removed (a dry run), then one
   * confirmation that sends the faces' count back. The photos stay; every face and person found
   * in this library goes. Only offered while face recognition is off, so nothing refills it.
   */
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import type { ForgetResponse } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { purgeFaces } from '$lib/api_libraryPeople';
  import { plural } from '$lib/format/plural';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    onclose: () => void;
    /** The removal was started. */
    onpurged: () => void;
  }
  let { onclose, onpurged }: Props = $props();

  let counts = $state<ForgetResponse | null>(null);
  let phase = $state<'loading' | 'ready' | 'failed'>('loading');
  let reason = $state('');
  let busy = $state(false);
  let failure = $state('');

  async function count(): Promise<void> {
    phase = 'loading';
    try {
      counts = await purgeFaces({ dry_run: true, confirm_count: null });
      phase = 'ready';
    } catch (e) {
      reason = apiErrorText(e);
      phase = 'failed';
    }
  }
  onMount(() => void count());

  async function purge(): Promise<void> {
    if (!counts) return;
    busy = true;
    failure = '';
    try {
      const res = await purgeFaces({ dry_run: false, confirm_count: counts.n_faces });
      toastStore.success(`${plural(res.n_faces, 'face')} are being removed`);
      onpurged();
      onclose();
    } catch (e) {
      failure = apiErrorText(e);
    } finally {
      busy = false;
    }
  }

  const ROWS = $derived<[string, number][]>(
    counts
      ? [
          ['Faces removed', counts.n_faces],
          ['Photos that lose faces', counts.n_photos],
        ]
      : [],
  );
</script>

<ConfirmDialog
  title="Remove faces found so far"
  confirmLabel="Remove faces found so far"
  danger
  {busy}
  busyLabel="Removing…"
  confirmDisabled={phase !== 'ready'}
  focusConfirm={false}
  onconfirm={() => void purge()}
  oncancel={onclose}
>
  <p>
    This removes every face and every person found in this library. Your photos stay, with
    their other details. Turn face recognition on again later to find faces anew.
  </p>
  {#if phase === 'loading'}
    <p class="text-fg-3" role="status">Counting…</p>
  {:else if phase === 'failed'}
    <p class="text-danger-text" role="alert" data-testid="purge-error">{reason}</p>
    <Button size="sm" icon="refresh-cw" onclick={() => void count()}>Try again</Button>
  {:else if counts}
    <dl
      class="grid grid-cols-[1fr_auto] gap-x-6 gap-y-1 text-body"
      data-testid="purge-counts"
    >
      {#each ROWS as [label, n] (label)}
        <dt class="text-fg-2">{label}</dt>
        <dd class="text-right text-fg-1 tabular-nums">{n.toLocaleString()}</dd>
      {/each}
    </dl>
    {#if counts.kept_for_models.n_photos > 0}
      <p class="text-fg-1" data-testid="purge-kept">{counts.kept_for_models.sentence}</p>
    {/if}
  {/if}
  {#if failure}
    <p class="text-danger-text" role="alert" data-testid="purge-failure">{failure}</p>
  {/if}
</ConfirmDialog>
