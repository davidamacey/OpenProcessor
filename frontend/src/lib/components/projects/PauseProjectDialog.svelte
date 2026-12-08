<script lang="ts">
  /**
   * Confirm pausing or resuming one project's pipeline (`POST
   * {prefix}/pause` / `{prefix}/resume`, projects P2 §5.1), addressed
   * through that project's own served `prefix`. A refusal shows the
   * served message verbatim.
   */
  import type { ProjectSummary } from '$lib/types_projects';
  import { projectPauseStore } from '$stores/projectPause.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import Modal from '$components/Modal.svelte';

  interface Props {
    /** The project, and whether this dialog pauses (true) or resumes it. */
    target: { project: ProjectSummary; pause: boolean } | null;
    onclose: () => void;
    /** Fires after the server accepted the change, so the caller re-reads
     *  the served list (whose `paused` is what its chips show). */
    onchanged?: () => void;
  }
  let { target, onclose, onchanged }: Props = $props();

  let busy = $state(false);
  let errorText = $state<string | null>(null);
  let openFor = $state<string | null>(null);

  $effect(() => {
    const key = target ? `${target.project.slug}:${target.pause}` : null;
    if (key !== openFor) {
      openFor = key;
      errorText = null;
    }
  });

  async function confirm(): Promise<void> {
    if (!target) return;
    const { project, pause } = target;
    busy = true;
    errorText = null;
    const res = await projectPauseStore.set(project, pause);
    busy = false;
    if (!res.ok) {
      errorText = res.message;
      return;
    }
    toastStore.success(
      res.paused
        ? `Paused "${project.display_name}".`
        : `Resumed "${project.display_name}".`,
    );
    onchanged?.();
    onclose();
  }
</script>

{#if target}
  <Modal
    label={target.pause ? 'Pause project' : 'Resume project'}
    {onclose}
    data-testid="pause-project-dialog"
  >
    <h3 class="mb-1 text-title font-semibold">
      {target.pause ? 'Pause pipeline' : 'Resume pipeline'}
    </h3>
    <p class="mb-3 text-meta text-fg-3"><code>{target.project.slug}</code></p>
    <p class="mb-3 text-body text-fg-2" data-testid="pause-project-text">
      {#if target.pause}
        Pause {target.project.display_name}'s pipeline? Workers skip this project until
        it's resumed. Nothing is deleted, and labeling in the app keeps working.
      {:else}
        Resume {target.project.display_name}'s pipeline? Workers pick it up on their next
        cycle.
      {/if}
    </p>
    {#if errorText}
      <p class="mb-3 text-meta text-danger-text" data-testid="pause-project-error">
        {errorText}
      </p>
    {/if}
    <div class="flex items-center justify-end gap-2">
      <button type="button" class="btn" onclick={onclose} disabled={busy}>Cancel</button>
      <button
        type="button"
        class="btn btn-primary"
        data-testid="pause-project-confirm"
        disabled={busy}
        onclick={() => void confirm()}
      >
        {busy ? 'Saving…' : target.pause ? 'Pause' : 'Resume'}
      </button>
    </div>
  </Modal>
{/if}
