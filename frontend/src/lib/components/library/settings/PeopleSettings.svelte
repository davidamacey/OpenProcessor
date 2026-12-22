<script lang="ts">
  /**
   * The people sections of the library settings: whether faces are found in this library at all,
   * and whether the names of people are read from and written into photo files. The settings and
   * the writer come from the page (`SettingsSectionProps`), so a write carries the page's
   * revision and a refusal shows beside the control.
   */
  import SettingSwitch from '$components/library/calendar/SettingSwitch.svelte';
  import Button from '$components/ui/Button.svelte';
  import Section from '$components/ui/Section.svelte';
  import PurgeFacesDialog from '$lib/components/library/people/PurgeFacesDialog.svelte';
  import type { SettingsSectionProps } from './sectionProps';

  let { settings, apply, busy }: SettingsSectionProps = $props();

  let purging = $state(false);
  // Face recognition runs only while the server has it available and the library has it on.
  const recognitionOn = $derived(settings.faces_enabled && settings.faces_available);

  function toggle(
    key: 'faces_enabled' | 'face_regions_import' | 'face_regions_export',
    said: string,
  ): (on: boolean) => Promise<boolean> {
    return (on) =>
      apply({ [key]: on }, `${said} is ${on ? 'on' : 'off'}`, { [key]: !on });
  }
</script>

<Section title="Faces" description="Who is in your photos.">
  <SettingSwitch
    label="Find faces and group them into people"
    help={settings.faces_available
      ? 'Faces are found in new photos and grouped into the people you see under People.'
      : 'This server has face recognition turned off, so it cannot be turned on for this library.'}
    checked={recognitionOn}
    disabled={busy || !settings.faces_available}
    testid="setting-faces-enabled"
    field="faces_enabled"
    onchange={toggle('faces_enabled', 'Face recognition')}
  />
  {#if !recognitionOn}
    <div class="py-2">
      <Button
        icon="trash"
        class="touch:min-h-11"
        data-testid="setting-faces-purge"
        onclick={() => (purging = true)}
      >
        Remove faces found so far
      </Button>
      <p class="mt-1 text-meta text-fg-2">
        Removes the faces and people found earlier. Your photos stay.
      </p>
    </div>
  {/if}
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
    field="face_regions_import"
    onchange={toggle('face_regions_import', 'Reading face names from files')}
  />
  <SettingSwitch
    label="Write face names into exported files"
    help="The names of the people in a photo are written into its exported sidecar file."
    checked={settings.face_regions_export}
    disabled={busy}
    testid="setting-face-regions-export"
    field="face_regions_export"
    onchange={toggle('face_regions_export', 'Writing face names into files')}
  />
</Section>

{#if purging}
  <PurgeFacesDialog onclose={() => (purging = false)} onpurged={() => {}} />
{/if}
