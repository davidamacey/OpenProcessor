<script lang="ts">
  /**
   * "Forget this person": the served counts of what would be erased (a dry run), then one
   * confirmation that sends the count back. The photos stay; the face data of this person goes.
   * When trained models still use copies of erased photos, the backend's own sentence says so.
   */
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import type { ForgetResponse } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { forgetPerson } from '$lib/api_libraryPeople';
  import { personLabel } from '$lib/components/library/people/peopleActs';
  import { plural } from '$lib/format/plural';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    personId: string;
    name: string | null;
    onclose: () => void;
    /** The erasure was started: the screen leaves the person's page. */
    onforgotten: () => void;
  }
  let { personId, name, onclose, onforgotten }: Props = $props();

  let counts = $state<ForgetResponse | null>(null);
  let phase = $state<'loading' | 'ready' | 'failed'>('loading');
  let reason = $state('');
  let busy = $state(false);
  let failure = $state('');

  async function count(): Promise<void> {
    phase = 'loading';
    try {
      counts = await forgetPerson(personId, { dry_run: true, confirm_count: null });
      phase = 'ready';
    } catch (e) {
      reason = apiErrorText(e);
      phase = 'failed';
    }
  }
  onMount(() => void count());

  async function forget(): Promise<void> {
    if (!counts) return;
    busy = true;
    failure = '';
    try {
      const res = await forgetPerson(personId, {
        dry_run: false,
        confirm_count: counts.n_faces,
      });
      toastStore.success(
        `${personLabel(name)} is being forgotten: ${plural(res.n_faces, 'face')} erased`,
      );
      onforgotten();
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
          ['Faces erased', counts.n_faces],
          ['Photos that lose this face', counts.n_photos],
          ['Smart album rules that use this person', counts.n_rules],
          ['Memories about this person', counts.n_memories],
        ]
      : [],
  );
</script>

<ConfirmDialog
  title="Forget {personLabel(name)}"
  confirmLabel="Forget {personLabel(name)}"
  danger
  {busy}
  busyLabel="Forgetting…"
  confirmDisabled={phase !== 'ready'}
  focusConfirm={false}
  onconfirm={() => void forget()}
  oncancel={onclose}
>
  <p>
    This erases everything the library knows about this person's face. Your photos stay,
    with their other faces and details. If this person appears in new photos, they may
    show up again as a new, unnamed person.
  </p>
  {#if phase === 'loading'}
    <p class="text-fg-3" role="status">Counting…</p>
  {:else if phase === 'failed'}
    <p class="text-danger-text" role="alert" data-testid="forget-error">{reason}</p>
    <Button size="sm" icon="refresh-cw" onclick={() => void count()}>Try again</Button>
  {:else if counts}
    <dl
      class="grid grid-cols-[1fr_auto] gap-x-6 gap-y-1 text-body"
      data-testid="forget-counts"
    >
      {#each ROWS as [label, n] (label)}
        <dt class="text-fg-2">{label}</dt>
        <dd class="text-right text-fg-1 tabular-nums">{n.toLocaleString()}</dd>
      {/each}
    </dl>
    {#if counts.kept_for_models.n_photos > 0}
      <p class="text-fg-1" data-testid="forget-kept">{counts.kept_for_models.sentence}</p>
    {/if}
  {/if}
  {#if failure}
    <p class="text-danger-text" role="alert" data-testid="forget-failure">{failure}</p>
  {/if}
</ConfirmDialog>
