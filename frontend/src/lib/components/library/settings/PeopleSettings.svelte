<script lang="ts">
  /**
   * The people sections of the library settings: whether faces are found in this library at all,
   * and whether the names of people are read from and written into photo files. The sections
   * read and write the library's settings on their own; each write goes against the revision
   * read just before it, so a change made in another section of the page never makes it fail.
   */
  import SettingSwitch from '$components/library/calendar/SettingSwitch.svelte';
  import Button from '$components/ui/Button.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { LibrarySettings } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    getLibrarySettings,
    patchLibrarySettings,
    type SettingsChange,
  } from '$lib/api_librarySettings';
  import { toastStore } from '$stores/toast.svelte';

  const UNDO_TTL_MS = 8000;

  let settings = $state<LibrarySettings | null>(null);
  let phase = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<string | null>(null);
  let busy = $state(false);
  let attempt = $state(0);

  $effect(() => {
    void attempt;
    const ctrl = new AbortController();
    phase = 'loading';
    getLibrarySettings(ctrl.signal).then(
      (got) => {
        settings = got;
        phase = 'ready';
      },
      () => {
        if (!ctrl.signal.aborted) phase = 'failed';
      },
    );
    return () => ctrl.abort();
  });

  /** Writes `change`; `undo` is what puts it back. False when the server refused it. */
  async function apply(
    change: SettingsChange,
    said: string,
    undo: SettingsChange | null,
  ): Promise<boolean> {
    if (busy) return false;
    busy = true;
    error = null;
    try {
      const current = await getLibrarySettings();
      settings = await patchLibrarySettings({
        ...change,
        expected_revision: current.revision,
      });
      toastStore.push({
        kind: 'success',
        text: said,
        ttl_ms: UNDO_TTL_MS,
        ...(undo
          ? {
              action: {
                label: 'Undo',
                run: () => void apply(undo, 'Setting restored', null),
              },
            }
          : {}),
      });
      return true;
    } catch (e) {
      error = apiErrorText(e);
      return false;
    } finally {
      busy = false;
    }
  }

  function toggle(
    key: 'faces_enabled' | 'face_regions_import' | 'face_regions_export',
    said: string,
  ): (on: boolean) => Promise<boolean> {
    return (on) =>
      apply({ [key]: on }, `${said} is ${on ? 'on' : 'off'}`, { [key]: !on });
  }
</script>

{#if phase === 'loading'}
  <div class="mb-6" data-testid="people-settings-loading"><Skeleton lines={4} /></div>
{:else if phase === 'failed' || !settings}
  <p
    class="mb-6 flex flex-wrap items-center gap-3 text-body text-fg-2"
    data-testid="people-settings-failed"
  >
    <span>The settings for faces could not be read.</span>
    <Button
      size="sm"
      icon="refresh-cw"
      data-testid="people-settings-retry"
      onclick={() => attempt++}
    >
      Try again
    </Button>
  </p>
{:else}
  {#if error}
    <p
      class="mb-4 rounded-card border border-danger-line bg-danger-soft px-3 py-2 text-body text-danger-text"
      role="alert"
      data-testid="people-settings-error"
    >
      {error}
    </p>
  {/if}
  <Section title="Faces" description="Who is in your photos.">
    <SettingSwitch
      label="Find faces and group them into people"
      help="Faces are found in new photos and grouped into the people you see under People."
      checked={settings.faces_enabled}
      disabled={busy}
      testid="setting-faces-enabled"
      onchange={toggle('faces_enabled', 'Face recognition')}
    />
  </Section>
  <Section
    title="Face names in files"
    description="Other photo programs can keep the names of people inside the photo files."
  >
    <SettingSwitch
      label="Read face names from files"
      help="When a photo is added, the names of people marked in its file are read."
      checked={settings.face_regions_import}
      disabled={busy}
      testid="setting-face-regions-import"
      onchange={toggle('face_regions_import', 'Reading face names from files')}
    />
    <SettingSwitch
      label="Write face names into exported files"
      help="The names of the people in a photo are written into its exported sidecar file."
      checked={settings.face_regions_export}
      disabled={busy}
      testid="setting-face-regions-export"
      onchange={toggle('face_regions_export', 'Writing face names into files')}
    />
  </Section>
{/if}
