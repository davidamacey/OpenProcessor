<script lang="ts">
  /**
   * The facts of the running build, as the server serves them (`GET /about`, through the shared
   * `aboutStore`): release, commit, build time, API version and what is on. A `Copy` button puts
   * the same facts, as plain text, on the clipboard for a bug report. Used by the About dialog and
   * Settings, System status.
   */
  import { untrack } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { aboutSummary } from '$lib/api_about';
  import { formatInstant } from '$lib/format/date';
  import { aboutStore } from '$stores/about.svelte';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    appName: string;
  }
  let { appName }: Props = $props();

  $effect(() => {
    untrack(() => void aboutStore.ensure());
  });

  async function copy(): Promise<void> {
    if (!aboutStore.info) return;
    try {
      await navigator.clipboard.writeText(aboutSummary(aboutStore.info, appName));
      toastStore.success('Version details copied');
    } catch {
      toastStore.error('Version details could not be copied');
    }
  }
</script>

<div data-testid="about-build">
  {#if aboutStore.error}
    <ErrorState
      title="The version details did not load"
      message={aboutStore.error}
      onretry={() => void aboutStore.ensure()}
    />
  {:else if !aboutStore.info}
    <Skeleton block class="h-24 w-full" />
  {:else}
    {@const info = aboutStore.info}
    <dl class="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-meta text-fg-2">
      <dt class="text-fg-3">Release</dt>
      <dd data-testid="about-release">{info.release_version}</dd>
      <dt class="text-fg-3">Commit</dt>
      <dd data-testid="about-commit">{info.commit ?? 'Not recorded'}</dd>
      <dt class="text-fg-3">Built</dt>
      <dd data-testid="about-built" title={info.build_date}>
        {info.build_date ? formatInstant(info.build_date) : 'Not recorded'}
      </dd>
      <dt class="text-fg-3">API version</dt>
      <dd data-testid="about-api">{info.api_version}</dd>
      {#each info.features as feature (feature.key)}
        <dt class="text-fg-3">{feature.label}</dt>
        <dd>{feature.on ? 'On' : 'Off'}</dd>
      {/each}
    </dl>
    <div class="mt-2">
      <Button size="sm" icon="copy" data-testid="about-copy" onclick={() => void copy()}>
        Copy version details
      </Button>
    </div>
  {/if}
</div>
