<script lang="ts">
  /**
   * A slim bar across the top while a page is on its way: the old page stays on screen until the
   * new one's loads (session, project, region profile) have answered, which on a busy API is
   * seconds of a page that looks dead. Announced as a progress bar with an unknown value.
   * It lies outside every landmark, so its place on the page is a live region that is always there:
   * a screen reader says when the bar appears (WAI-ARIA, `aria-live`).
   */
  import { navigating } from '$app/state';
</script>

<div aria-live="polite">
  {#if navigating.to}
    <div
      class="fixed inset-x-0 top-0 z-80 h-0.5 overflow-hidden bg-surface-2"
      role="progressbar"
      aria-label="Loading page"
      data-testid="navigation-progress"
    >
      <div class="h-full w-1/3 animate-pulse bg-accent"></div>
    </div>
  {/if}
</div>
