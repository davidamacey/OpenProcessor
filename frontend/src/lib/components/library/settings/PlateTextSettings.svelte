<script lang="ts">
  /**
   * The Privacy section of the library settings: the project's privacy table (whether plates are
   * read and kept, and what faces and plates look like in the app, in a share and in an export)
   * and, around it, what only a library has: why plates cannot be turned on (the plate detector
   * is not installed), how many photos reading would look at while it is off, the button that
   * removes whatever text remains, and the note that PP-OCR reads alone. Turning plates off
   * removes the stored readings, so the table asks first. Every sentence is the server's.
   */
  import { onMount } from 'svelte';
  import PlateTextRemove from '$components/library/settings/PlateTextRemove.svelte';
  import PlateTurnOnEstimate from '$components/library/settings/PlateTurnOnEstimate.svelte';
  import PrivacyTable from '$components/privacy/PrivacyTable.svelte';
  import Section from '$components/ui/Section.svelte';
  import type { LibrarySettings } from '$contracts/ts/libraryWire';
  import { plateTextWords as words } from '$lib/plateText/wordsStore.svelte';
  import { plateSwitch } from '$lib/library/plateSwitch';

  interface Props {
    settings: LibrarySettings;
    /** Reads the settings again, so the page shows the mode the server now holds. */
    onchanged: () => Promise<void>;
  }
  let { settings, onchanged }: Props = $props();

  const sw = $derived(plateSwitch(settings));

  onMount(() => void words.ensure());

  const reason = $derived(words.unavailable(sw.reason ?? 'unavailable'));
  const blocked = $derived(
    sw.unavailable && !sw.on
      ? [`${reason.label}.`, reason.help].filter((w) => w !== '').join(' ')
      : null,
  );
</script>

<Section
  title="Privacy"
  description="What the library reads from your photos, keeps and shows."
>
  {#if blocked}
    <p class="mb-3 text-meta text-fg-2" data-testid="plate-unavailable">{blocked}</p>
  {/if}
  <PrivacyTable removesOnOff modeBlocked={blocked} onsaved={onchanged} />
  {#if !sw.on && !sw.unavailable}
    <PlateTurnOnEstimate />
  {/if}
  {#if !sw.on}
    <PlateTextRemove {onchanged} />
  {/if}
  {#if sw.on && sw.singleReader}
    <p class="text-meta text-fg-2" data-testid="plate-single-reader">
      {words.agreement('single').label}. {words.agreement('single').help}
    </p>
  {/if}
</Section>
