<script lang="ts">
  /** Where a job this screen started stands, and why it did not finish. */
  import type { FollowedJob } from '$lib/jobs/followedJob.svelte';

  interface Props {
    job: FollowedJob;
  }
  let { job }: Props = $props();
</script>

{#if job.state}
  <p class="text-meta text-fg-2" role="status" data-testid="job-state">{job.state}</p>
{/if}
{#if job.failure}
  <p class="text-body text-danger-text" role="alert" data-testid="job-failure">
    {job.failure}
  </p>
{/if}
