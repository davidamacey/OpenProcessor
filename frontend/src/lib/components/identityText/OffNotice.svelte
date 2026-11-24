<script lang="ts">
  /**
   * What every text screen shows while the effective mode is off: that no text is stored, and the
   * one next step. It draws no reading and holds none.
   */
  import { resolve } from '$app/paths';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import { projectHref } from '$lib/projectPaths';
</script>

<EmptyState
  icon="eye-off"
  title="Text on objects is not stored"
  description="This project does not read or keep the text on its objects, so there is nothing to show, search or group."
>
  {#snippet action()}
    <a
      class="btn btn-primary"
      href={resolve(projectHref('/identity_text/privacy') as '/')}
      data-testid="identity-text-open-privacy">Open privacy settings</a
    >
  {/snippet}
</EmptyState>
