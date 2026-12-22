<script lang="ts">
  /**
   * "Remove all plate text", under the plate switch of Settings, Privacy: the button that removes
   * every stored reading (the ones a person typed included) while plate reading is off. It asks
   * first, in the served words, and answers in the server's own sentence on a refusal (reading
   * still on, another text job running). The button is absent while reading is on: turning it off
   * already removes the text, and this one is for what remains. The removal is a job: it is
   * followed to its end, and then `onchanged` reads the settings again.
   */
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import JobStateLine from '$components/ui/JobStateLine.svelte';
  import { FollowedJob } from '$lib/jobs/followedJob.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { purgePlateText } from '$lib/api_libraryPlateAdmin';
  import { plateTextWords as words } from '$lib/plateText/wordsStore.svelte';
  import { newUuid } from '$lib/uuid';

  interface Props {
    onchanged: () => unknown;
  }
  let { onchanged }: Props = $props();

  const job = new FollowedJob();
  $effect(() => () => job.dispose());

  let confirming = $state(false);
  let busy = $state(false);
  let error = $state<string | null>(null);
  /** One key per click: a retry of a failed click is the same request, a new click a new one. */
  let key = newUuid();
  const remove = $derived(words.control('remove_all'));

  async function confirm(): Promise<void> {
    busy = true;
    error = null;
    try {
      const purge = await purgePlateText(key);
      key = newUuid();
      confirming = false;
      void job.run(
        async () => ({ id: purge.job_id, kind_label: remove.label }),
        onchanged,
      );
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<div class="mt-2" data-testid="plate-remove">
  <Button
    variant="ghost"
    icon="trash"
    class="touch:min-h-11"
    data-testid="plate-remove-open"
    loading={job.busy}
    onclick={() => {
      error = null;
      confirming = true;
    }}
  >
    {remove.label}
  </Button>
  <JobStateLine {job} />
</div>

{#if confirming}
  <ConfirmDialog
    title={remove.label}
    confirmLabel={remove.label}
    danger
    {busy}
    onconfirm={() => void confirm()}
    oncancel={() => (confirming = false)}
  >
    <p class="text-body text-fg-1">{remove.help}</p>
    {#if error}
      <p
        class="mt-2 text-meta text-danger-text"
        role="alert"
        data-testid="plate-remove-error"
      >
        {error}
      </p>
    {/if}
  </ConfirmDialog>
{/if}
