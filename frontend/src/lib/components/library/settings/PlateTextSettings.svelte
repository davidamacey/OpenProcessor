<script lang="ts">
  /**
   * The Privacy section of the library settings: whether the plates in this library's photos are
   * read and kept (on by default). The mode is the library's text policy (`PUT {P}/identity_text/policy`),
   * not a library setting, so a change reads the policy for its revision and writes against it;
   * the page then reads the settings again. The switch cannot be turned on while the plate
   * detector is not installed (409 `identity_text_unavailable`, shown as the server worded it).
   * Turning it off removes the stored readings, so it asks first. While it is off the section
   * shows how many photos reading would look at, and a button that removes whatever text remains.
   * Every sentence is the server's, from the words document.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import SettingSwitch from '$components/library/calendar/SettingSwitch.svelte';
  import PlateTextRemove from '$components/library/settings/PlateTextRemove.svelte';
  import PlateTurnOnEstimate from '$components/library/settings/PlateTurnOnEstimate.svelte';
  import Section from '$components/ui/Section.svelte';
  import type { LibrarySettings } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getIdentityTextPolicy, putIdentityTextPolicy } from '$lib/api_identityText';
  import { plural } from '$lib/format/plural';
  import { identityTextWords as words } from '$lib/identityText/wordsStore.svelte';
  import { modeAfterToggle, plateSwitch } from '$lib/library/plateSwitch';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    settings: LibrarySettings;
    /** Reads the settings again, so the page shows the mode the server now holds. */
    onchanged: () => Promise<void>;
  }
  let { settings, onchanged }: Props = $props();

  const sw = $derived(plateSwitch(settings));
  let keepDays = $state<number | null>(null);
  let error = $state<string | null>(null);
  let confirmingOff = $state(false);
  let busy = $state(false);

  onMount(() => {
    void words.ensure();
    const ctrl = new AbortController();
    getIdentityTextPolicy(ctrl.signal).then(
      (p) => (keepDays = p.raw_retention_days),
      () => {},
    );
    return () => ctrl.abort();
  });

  const reason = $derived(words.unavailable(sw.reason ?? 'unavailable'));
  const help = $derived(
    sw.unavailable && !sw.on
      ? [reason.label, reason.help].filter((w) => w !== '').join('. ') + '.'
      : words.control('switch').help,
  );

  /** Puts the library's mode; the policy is read first for the revision to write against. */
  async function setMode(mode: 'raw' | 'off'): Promise<boolean> {
    busy = true;
    error = null;
    try {
      const policy = await getIdentityTextPolicy();
      await putIdentityTextPolicy({
        mode,
        raw_retention_days: policy.raw_retention_days,
        expected_revision: policy.revision,
      });
      await onchanged();
      toastStore.success(mode === 'raw' ? 'Plate text is on' : 'Plate text is off');
      return true;
    } catch (e) {
      error = apiErrorText(e);
      return false;
    } finally {
      busy = false;
    }
  }

  function toggle(on: boolean): Promise<boolean> {
    if (!on) {
      confirmingOff = true;
      return Promise.resolve(false);
    }
    return setMode(modeAfterToggle(on));
  }

  async function confirmOff(): Promise<void> {
    if (await setMode('off')) confirmingOff = false;
  }
</script>

<Section title="Privacy" description="What the library reads from your photos and keeps.">
  <SettingSwitch
    label={words.control('switch').label}
    {help}
    checked={sw.on}
    disabled={busy || (sw.unavailable && !sw.on)}
    testid="setting-plate-text"
    onchange={toggle}
  />
  {#if !sw.on && !sw.unavailable}
    <PlateTurnOnEstimate />
  {/if}
  {#if !sw.on}
    <PlateTextRemove />
  {/if}
  {#if sw.on && sw.singleReader}
    <p class="text-meta text-fg-2" data-testid="plate-single-reader">
      {words.agreement('single').label}. {words.agreement('single').help}
    </p>
  {/if}
  {#if sw.on && keepDays !== null}
    <p class="text-meta text-fg-2" data-testid="plate-keep-days">
      Plate text is kept for {plural(keepDays, 'day')} after it is read.
    </p>
  {/if}
  {#if error}
    <p
      class="mt-1 text-meta text-danger-text"
      role="alert"
      data-testid="plate-setting-error"
    >
      {error}
    </p>
  {/if}
</Section>

{#if confirmingOff}
  <ConfirmDialog
    title={words.control('turn_off').label}
    confirmLabel={words.control('turn_off').label}
    danger
    {busy}
    onconfirm={() => void confirmOff()}
    oncancel={() => (confirmingOff = false)}
  >
    <p class="text-body text-fg-1">{words.control('turn_off').help}</p>
    {#if error}
      <p class="mt-2 text-meta text-danger-text" role="alert">{error}</p>
    {/if}
  </ConfirmDialog>
{/if}
