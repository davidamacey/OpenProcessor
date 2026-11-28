<!--
  The project's active ingest profile, read-only: the profile names the
  detector an ingest runs. It is edited through the ingest-profile routes,
  not here.
-->
<script lang="ts">
  import type { ActiveConfigResponse } from '$lib/types_config';
  import type { IngestDetectorInfo } from '$lib/types_detector';

  let {
    profile,
    error,
    detector = null,
  }: {
    profile: ActiveConfigResponse | null;
    error: string | null;
    detector?: IngestDetectorInfo | null;
  } = $props();

  const DOCS =
    'https://github.com/davidamacey/OpenProcessor/blob/main/docs/CURATION.md#ingest-profiles';
</script>

<section class="surface space-y-2 p-4" data-testid="active-ingest-profile">
  <h2 class="text-body font-semibold">Detector (ingest profile)</h2>
  {#if error}
    <p class="text-meta text-danger-text" data-testid="active-ingest-profile-error">
      {error}
    </p>
  {:else if profile === null}
    <p class="text-meta text-fg-2">Loading the active ingest profile.</p>
  {:else if profile.active.name === null}
    <p class="text-meta text-fg-2" data-testid="active-ingest-profile-none">
      No ingest profile is active; ingest uses the detector this installation came with{#if detector}:
        <span class="text-fg-1">{detector.display_name}</span>
        (version {detector.version}){/if}.
    </p>
  {:else}
    <p class="text-meta text-fg-2" data-testid="active-ingest-profile-name">
      Active profile
      <code class="text-fg-1">{profile.active.name}</code>
      {#if profile.active.revision !== null}(revision {profile.active.revision}){/if}.
    </p>
  {/if}
  <p class="text-meta text-fg-3">
    The detector a project ingests with is chosen by its active ingest profile, not by
    this policy. See
    <a
      class="text-accent-text hover:underline"
      href={DOCS}
      target="_blank"
      rel="noopener"
    >
      Ingest profiles
    </a>.
  </p>
</section>
