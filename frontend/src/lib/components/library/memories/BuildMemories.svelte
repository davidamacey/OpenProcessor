<script lang="ts">
  /**
   * "Build memories now": makes the library look for trips, events and days worth remembering at once
   * instead of waiting for the nightly pass, then shows the job's progress and how it ended. The words of
   * the job and every refusal are the server's; the lists below read again when a build finishes.
   */
  import Button from '$components/ui/Button.svelte';
  import { MemoriesBuild } from './memoriesBuild.svelte';

  let { onmade }: { onmade?: () => void } = $props();

  const build = new MemoriesBuild();
  build.onmade = () => onmade?.();
</script>

<div class="flex flex-col items-end gap-1" data-testid="build-memories">
  <Button
    icon="memories"
    loading={build.phase === 'running'}
    data-testid="build-memories-run"
    onclick={() => void build.run()}
  >
    Build memories now
  </Button>
  <p class="text-meta text-fg-2" role="status" data-testid="build-memories-status">
    {#if build.phase === 'running'}
      {build.label || 'Make memories'}: {build.queued
        ? 'waiting to start'
        : (build.progress ?? 'working')}
    {:else if build.phase === 'done'}
      {build.outcome}
    {:else if build.phase === 'failed'}
      <span class="text-danger-text" data-testid="build-memories-failure">
        {build.failure}
      </span>
    {/if}
  </p>
</div>
