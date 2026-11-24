<script lang="ts">
  /**
   * The "no visible face" switch: with it on, the sweep of a person rule also looks for the
   * person's body in photos taken close to one of their confirmed faces (the library setting
   * `body_link`). It is read from and written to the library settings against their revision,
   * and the sentence about its limit is the screen's own.
   */
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { LibrarySettings } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getLibrarySettings, patchLibrarySettings } from '$lib/api_libraryExclusions';
  import { toastStore } from '$stores/toast.svelte';

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let settings = $state<LibrarySettings | null>(null);
  let reason = $state('');
  let busy = $state(false);

  async function read(): Promise<void> {
    status = 'loading';
    try {
      settings = await getLibrarySettings();
      status = 'ready';
    } catch (e) {
      reason = apiErrorText(e);
      status = 'failed';
    }
  }
  onMount(() => void read());

  async function change(on: boolean): Promise<void> {
    if (!settings || busy) return;
    busy = true;
    try {
      settings = await patchLibrarySettings({
        body_link: on,
        expected_revision: settings.revision,
      });
      toastStore.success(
        on ? 'Looking for bodies as well as faces' : 'Looking for faces only',
      );
    } catch (e) {
      toastStore.error(apiErrorText(e));
      await read();
    } finally {
      busy = false;
    }
  }
</script>

<section
  class="surface mt-6 p-4"
  aria-labelledby="body-link-title"
  data-testid="body-link-section"
>
  <h2 id="body-link-title" class="text-title font-semibold text-fg-1">
    Photos where the face is not visible
  </h2>
  <p class="mt-1 text-body text-fg-2">
    Photos where the person's face is not visible may still appear. Review candidates to
    catch more.
  </p>
  {#if status === 'loading'}
    <div class="mt-3 h-6 w-64" data-testid="body-link-loading"><Skeleton block /></div>
  {:else if status === 'failed'}
    <p class="mt-3 text-danger-text" role="alert" data-testid="body-link-error">
      {reason}
    </p>
    <Button size="sm" icon="refresh-cw" class="mt-2" onclick={() => void read()}
      >Try again</Button
    >
  {:else if settings}
    <label
      class="mt-3 flex min-h-6 items-center gap-2 text-body text-fg-1 max-md:min-h-11"
    >
      <input
        type="checkbox"
        checked={settings.body_link}
        disabled={busy}
        data-testid="body-link-switch"
        onchange={(e) => void change(e.currentTarget.checked)}
      />
      Also look for the person's body in photos taken close to one of their faces
    </label>
  {/if}
</section>
