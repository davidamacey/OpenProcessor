<script lang="ts">
  /**
   * The library's "hide low quality photos" setting (`LibrarySettings.hide_low_quality`): with
   * it on, the Photos list leaves out photos below the blur limit unless the list asks for
   * them. It is written against the settings revision on screen, and the server's own refusal
   * is shown as sent.
   */
  import { onMount } from 'svelte';
  import type { LibrarySettings } from '$contracts/ts/libraryWire';
  import { getLibrarySettings, patchLibrarySettings } from '$lib/api_librarySettings';
  import { apiErrorText } from '$lib/api_errors';
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';

  let settings = $state.raw<LibrarySettings | null>(null);
  let failure = $state<string | null>(null);
  let saving = $state(false);
  const ctrl = new AbortController();

  async function load(): Promise<void> {
    failure = null;
    try {
      settings = await getLibrarySettings(ctrl.signal);
    } catch (e) {
      if (!ctrl.signal.aborted) failure = apiErrorText(e);
    }
  }

  async function set(on: boolean): Promise<void> {
    if (!settings || saving) return;
    saving = true;
    failure = null;
    try {
      settings = await patchLibrarySettings({
        hide_low_quality: on,
        expected_revision: settings.revision,
      });
    } catch (e) {
      failure = apiErrorText(e);
      await load();
    } finally {
      saving = false;
    }
  }

  onMount(() => {
    void load();
    return () => ctrl.abort();
  });
</script>

<div class="flex flex-col gap-1" data-testid="hide-low-quality">
  {#if settings}
    <label class="flex items-center gap-2 text-body text-fg-1">
      <input
        type="checkbox"
        role="switch"
        checked={settings.hide_low_quality}
        disabled={saving}
        data-testid="hide-low-quality-switch"
        onchange={(e) => void set(e.currentTarget.checked)}
      />
      Hide low quality photos in Photos
    </label>
    <p class="text-meta text-fg-2">
      Leaves out photos below the blur limit. Photos stays complete when you set Quality
      to Low quality.
    </p>
  {:else if failure}
    <p class="text-body text-danger-text" role="alert">{failure}</p>
    <div><Button size="sm" onclick={() => void load()}>Try again</Button></div>
  {:else}
    <Skeleton lines={2} class="w-64" />
  {/if}
  {#if settings && failure}
    <p class="text-meta text-danger-text" role="alert">{failure}</p>
  {/if}
</div>
