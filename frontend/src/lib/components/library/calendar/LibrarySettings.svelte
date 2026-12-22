<script lang="ts">
  /**
   * The library's own settings: the language of titles, who writes memory titles, whether memories
   * are made, the home place and holiday country, whether calendar descriptions are kept, and two
   * switches for photos. A switch or a pick applies at once with a message and Undo; the home and
   * holiday fields save together. Every write carries the revision on screen, so a stale page is
   * refused with the server's own sentence. A line says whether things in photos are on or off.
   */
  import { resolve } from '$app/paths';
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import LibraryEncoderRow from '$components/library/encoder/LibraryEncoderRow.svelte';
  import HomeSuggestion from '$components/library/settings/HomeSuggestion.svelte';
  import PlateTextSettings from '$components/library/settings/PlateTextSettings.svelte';
  import ExportTemplateSettings from '$components/library/settings/ExportTemplateSettings.svelte';
  import PeopleSettings from '$components/library/settings/PeopleSettings.svelte';
  import SettingRefusal from '$components/library/settings/SettingRefusal.svelte';
  import { setSettingRefusal } from '$components/library/settings/settingRefusal';
  import PointsSettings from '$components/library/settings/PointsSettings.svelte';
  import TidySettings from '$components/library/settings/TidySettings.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    LibrarySettings as LibrarySettingsView,
    MeaningStatus,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    getLibrarySettings,
    patchLibrarySettings,
    type SettingsChange,
  } from '$lib/api_librarySettings';
  import { getThingsStatus } from '$lib/api_libraryThings';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { projectHref } from '$lib/projectPaths';
  import { toastStore } from '$stores/toast.svelte';
  import {
    THINGS_STATE_LABELS,
    SEARCH_TRANSLATION_LABELS,
    VLM_TITLES_LABELS,
    languageName,
    wordsOf,
  } from './calendarLabels';
  import {
    HIDE_LOW_QUALITY_HELP,
    HIDE_LOW_QUALITY_LABEL,
  } from '$lib/library/lowQualityWords';
  import HolidayPlacePicker from './HolidayPlacePicker.svelte';
  import HomePlacePicker from './HomePlacePicker.svelte';
  import RankingSection from './RankingSection.svelte';
  import SettingSwitch from './SettingSwitch.svelte';

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let loadError = $state<unknown>(null);
  let settings = $state.raw<LibrarySettingsView | null>(null);
  let things = $state.raw<MeaningStatus | null>(null);
  let thingsFailed = $state(false);
  let busy = $state(false);
  let refusal = $state<{ fields: string[]; text: string } | null>(null);
  let country = $state('');
  let subdivision = $state('');
  let attempt = $state(0);

  setSettingRefusal({
    get refusal() {
      return refusal;
    },
    reload: () => attempt++,
  });

  const dirty = $derived(
    settings !== null &&
      (country !== (settings.holiday_country ?? '') ||
        subdivision !== (settings.holiday_subdivision ?? '')),
  );
  /** The inferred home is offered only while no home is set. */
  const suggestion = $derived(
    settings && !settings.home_place ? settings.home_inferred : null,
  );

  function adopt(next: LibrarySettingsView): void {
    settings = next;
    country = next.holiday_country ?? '';
    subdivision = next.holiday_subdivision ?? '';
  }

  $effect(() => {
    void attempt;
    const ctrl = new AbortController();
    status = 'loading';
    refusal = null;
    getLibrarySettings(ctrl.signal).then(
      (got) => {
        adopt(got);
        status = 'ready';
      },
      (e) => {
        if (ctrl.signal.aborted) return;
        loadError = e;
        status = 'failed';
      },
    );
    getThingsStatus(ctrl.signal).then(
      (got) => {
        things = got;
        thingsFailed = false;
      },
      () => {
        if (!ctrl.signal.aborted) thingsFailed = true;
      },
    );
    return () => ctrl.abort();
  });

  /** Writes `change` against the revision on screen; `undo` is what puts it back. */
  async function apply(
    change: SettingsChange,
    said: string,
    undo: SettingsChange | null,
  ): Promise<boolean> {
    if (!settings || busy) return false;
    busy = true;
    refusal = null;
    try {
      adopt(
        await patchLibrarySettings({ ...change, expected_revision: settings.revision }),
      );
      toastStore.push({
        kind: 'success',
        text: said,
        ttl_ms: 8000,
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
      refusal = { fields: Object.keys(change), text: apiErrorText(e) };
      return false;
    } finally {
      busy = false;
    }
  }

  /** Reads the settings again without the loading screen (the mode changed elsewhere). */
  async function refresh(): Promise<void> {
    adopt(await getLibrarySettings());
  }

  function toggle(
    key:
      | 'memories_enabled'
      | 'calendar_store_descriptions'
      | 'hide_low_quality'
      | 'body_link'
      | 'machine_captions',
    said: string,
  ): (on: boolean) => Promise<boolean> {
    return (on) =>
      apply({ [key]: on }, `${said} ${on ? 'is on' : 'is off'}`, { [key]: !on });
  }

  function saveHoliday(e: SubmitEvent): void {
    e.preventDefault();
    if (!settings) return;
    void apply(
      { holiday_country: country || null, holiday_subdivision: subdivision || null },
      'Holiday settings saved',
      {
        holiday_country: settings.holiday_country,
        holiday_subdivision: settings.holiday_subdivision,
      },
    );
  }

  function setHome(key: string | null, name: string): void {
    if (!settings) return;
    void apply(
      { home_place: key },
      key ? `Home place is ${name}` : 'Home place cleared',
      { home_place: settings.home_place?.key ?? null },
    );
  }
</script>

<PageShell data-testid="settings-page">
  <PageHeader
    title="Library settings"
    description="How your library finds events, writes titles and makes memories. Checkboxes and choices save as soon as you change them; the holiday country and region have their own Save button."
  />

  {#if status === 'loading'}
    <div data-testid="settings-loading" class="flex flex-col gap-6">
      {#each [0, 1, 2, 3] as n (n)}
        <div class="flex flex-col gap-2" data-testid="settings-loading-section">
          <Skeleton lines={1} class="w-40" />
          <Skeleton block class="h-9 w-full max-w-sm" />
          <Skeleton block class="h-9 w-full max-w-sm" />
        </div>
      {/each}
    </div>
  {:else if status === 'failed' || !settings}
    <ErrorState
      title="Your settings did not load"
      error={loadError}
      onretry={() => attempt++}
    />
  {:else}
    <Section
      title="Processing"
      description="Which stages new photos go through: faces, text, duplicates, vectors and more."
    >
      <a
        class="btn touch:min-h-11"
        href={resolve(projectHref('/settings/processing') as '/')}
        data-testid="settings-processing-link"
      >
        Open Processing settings
      </a>
    </Section>

    <Section title="Titles" description="How memories and events are named.">
      <div class="flex flex-col gap-4">
        <label class="block text-body">
          <span class="mb-1 block text-meta text-fg-2">Language of titles</span>
          <select
            class="select w-full max-w-sm touch:min-h-11"
            value={settings.language}
            disabled={busy}
            data-testid="setting-language"
            onchange={async (e) => {
              const pick = e.currentTarget;
              const done = await apply(
                { language: pick.value },
                `Titles are written in ${languageName(pick.value)}`,
                { language: settings!.language },
              );
              if (!done) pick.value = settings!.language;
            }}
          >
            {#each settings.language_options as code (code)}
              <option value={code}>{languageName(code)}</option>
            {/each}
          </select>
          <span class="mt-1 block text-meta text-fg-2">
            Only the languages this version ships titles for are listed.
          </span>
        </label>
        <SettingRefusal fields={['language']} />
        <label class="block text-body">
          <span class="mb-1 block text-meta text-fg-2">Who writes memory titles</span>
          <select
            class="select w-full max-w-sm touch:min-h-11"
            value={settings.vlm_titles}
            disabled={busy}
            data-testid="setting-vlm-titles"
            onchange={async (e) => {
              const pick = e.currentTarget;
              const done = await apply(
                { vlm_titles: pick.value },
                `Titles: ${wordsOf(VLM_TITLES_LABELS, pick.value).toLowerCase()}`,
                { vlm_titles: settings!.vlm_titles },
              );
              if (!done) pick.value = settings!.vlm_titles;
            }}
          >
            {#each Object.entries(VLM_TITLES_LABELS) as [code, label] (code)}
              <option value={code}>{label}</option>
            {/each}
          </select>
          <span class="mt-1 block text-meta text-fg-2">
            Templates are filled on this computer. A hosted service gets facts such as
            dates and places as text, never pictures.
          </span>
        </label>
        <SettingRefusal fields={['vlm_titles']} />
      </div>
    </Section>

    <Section title="Search" description="Search in the languages your family writes in.">
      <div class="flex flex-col gap-4">
        <fieldset class="block text-body" disabled={busy}>
          <legend class="mb-1 text-meta text-fg-2">
            Languages search understands besides English
          </legend>
          {#each settings.search_language_options as code (code)}
            <label class="flex items-center gap-2 py-1 touch:min-h-11">
              <input
                type="checkbox"
                checked={settings.search_languages.includes(code)}
                data-testid={`setting-search-language-${code}`}
                onchange={async (e) => {
                  const box = e.currentTarget;
                  const chosen = settings!.search_languages;
                  const next = settings!.search_language_options.filter((c) =>
                    c === code ? box.checked : chosen.includes(c),
                  );
                  const done = await apply(
                    { search_languages: next },
                    next.length
                      ? `Search understands ${next.map((c) => languageName(c)).join(', ')}`
                      : 'Search understands English only',
                    { search_languages: chosen },
                  );
                  if (!done) box.checked = !box.checked;
                }}
              />
              <span>{languageName(code)}</span>
            </label>
          {/each}
        </fieldset>
        <SettingRefusal fields={['search_languages']} />
        <label class="block text-body">
          <span class="mb-1 block text-meta text-fg-2">Translating what you type</span>
          <select
            class="select w-full max-w-sm touch:min-h-11"
            value={settings.search_translation}
            disabled={busy}
            data-testid="setting-search-translation"
            onchange={async (e) => {
              const pick = e.currentTarget;
              const done = await apply(
                { search_translation: pick.value },
                `Search translation: ${wordsOf(SEARCH_TRANSLATION_LABELS, pick.value).toLowerCase()}`,
                { search_translation: settings!.search_translation },
              );
              if (!done) pick.value = settings!.search_translation;
            }}
          >
            {#each Object.entries(SEARCH_TRANSLATION_LABELS) as [code, label] (code)}
              <option value={code}>{label}</option>
            {/each}
          </select>
          <span class="mt-1 block text-meta text-fg-2">
            The words a search leaves after its chips are translated to English. A name,
            place or date the search recognized is not sent; other words are sent as you
            typed them. A hosted model gets text only, never a picture.
          </span>
        </label>
        <SettingRefusal fields={['search_translation']} />
      </div>
    </Section>

    <Section
      title="Memories"
      description="Stories the library puts together from your photos."
    >
      <SettingSwitch
        label="Make memories"
        help="New memories are put together from your photos each night."
        checked={settings.memories_enabled}
        disabled={busy}
        testid="setting-memories-enabled"
        field="memories_enabled"
        onchange={toggle('memories_enabled', 'Making memories')}
      />
      <label class="mt-2 block text-body">
        <span class="mb-1 block text-meta text-fg-2">Time zone</span>
        <input
          class="input w-full max-w-sm touch:min-h-11"
          type="text"
          list="time-zone-options"
          placeholder="Europe/Lisbon"
          autocomplete="off"
          value={settings.time_zone ?? ''}
          disabled={busy}
          data-testid="setting-time-zone"
          onchange={async (e) => {
            const field = e.currentTarget;
            const next = field.value.trim();
            const known = settings!.time_zone_options;
            if (next === (settings!.time_zone ?? '')) return;
            if (next !== '' && !known.includes(next)) {
              refusal = {
                fields: ['time_zone'],
                text: 'Choose a time zone from the list.',
              };
              field.value = settings!.time_zone ?? '';
              return;
            }
            const done = await apply(
              { time_zone: next || null },
              next ? `Time zone is ${next}` : 'Time zone cleared',
              { time_zone: settings!.time_zone ?? null },
            );
            if (!done) field.value = settings!.time_zone ?? '';
          }}
        />
        <datalist id="time-zone-options">
          {#each settings.time_zone_options as zone (zone)}
            <option value={zone}></option>
          {/each}
        </datalist>
        <span class="mt-1 block text-caption text-fg-3">
          Decides when a day starts for memories. Start typing a city, for example
          Europe/Lisbon, and pick it from the list. Leave empty to use this computer's.
        </span>
      </label>
      <SettingRefusal fields={['time_zone']} />
    </Section>

    <RankingSection />

    <Section
      title="Home and holidays"
      description="Home decides which journeys count as trips. The country decides which holidays can name an event."
    >
      <div class="flex flex-col gap-4">
        <div data-testid="home-place">
          <p class="text-meta text-fg-2">Home place</p>
          <p class="text-body text-fg-1" data-testid="home-place-name">
            {settings.home_place?.name ?? 'Not set'}
          </p>
          {#if suggestion}
            <HomeSuggestion
              place={suggestion}
              since={settings.home_inferred_since}
              {busy}
              onconfirm={(place) => setHome(place.key, place.name)}
            />
          {/if}
          {#if settings.home_place}
            <Button
              size="sm"
              variant="ghost"
              class="mt-2 touch:min-h-11"
              disabled={busy}
              data-testid="clear-home"
              onclick={() => setHome(null, '')}
            >
              Clear home place
            </Button>
          {/if}
        </div>
        <HomePlacePicker
          hasHome={settings.home_place !== null}
          disabled={busy}
          onpick={(key, name) => setHome(key, name)}
        />
        <SettingRefusal fields={['home_place']} />
        <form class="flex flex-col gap-3" onsubmit={saveHoliday}>
          <HolidayPlacePicker
            country={country || null}
            region={subdivision || null}
            onchange={(next, nextRegion) => {
              country = next ?? '';
              subdivision = nextRegion ?? '';
            }}
          />
          <div>
            <Button
              type="submit"
              variant="primary"
              class="touch:min-h-11"
              loading={busy}
              disabled={!dirty}
              disabledReason="Change the country or the region first."
              data-testid="save-holidays"
            >
              Save holiday settings
            </Button>
          </div>
        </form>
        <SettingRefusal fields={['holiday_country', 'holiday_subdivision']} />
      </div>
    </Section>

    <Section title="Calendars" description="What is kept from the calendars you connect.">
      <SettingSwitch
        label="Keep calendar entry descriptions"
        help="Off keeps only titles and times. Attendees and links are never kept."
        checked={settings.calendar_store_descriptions}
        disabled={busy}
        testid="setting-calendar-descriptions"
        field="calendar_store_descriptions"
        onchange={toggle('calendar_store_descriptions', 'Keeping calendar descriptions')}
      />
      <p class="mt-2 text-meta text-fg-2">
        Connect calendars and choose which are read on the
        <a
          class="underline"
          href={resolve(libraryHref('/library/calendars') as '/')}
          data-testid="settings-calendars-link"
        >
          Calendars page
        </a>.
      </p>
    </Section>

    <Section
      title="Photos"
      description="How the grid and the exclusion review treat photos."
    >
      <SettingSwitch
        label={HIDE_LOW_QUALITY_LABEL}
        help={HIDE_LOW_QUALITY_HELP}
        checked={settings.hide_low_quality}
        disabled={busy}
        testid="setting-hide-low-quality"
        field="hide_low_quality"
        onchange={toggle('hide_low_quality', 'Hiding low-quality photos')}
      />
      <SettingSwitch
        label="Suggest excluded people seen from behind"
        help="In the same event, a person in the same clothes as an excluded person is suggested for your review. Nothing is excluded without your decision."
        checked={settings.body_link}
        disabled={busy}
        testid="setting-body-link"
        field="body_link"
        onchange={toggle('body_link', 'Suggesting people seen from behind')}
      />
      <SettingSwitch
        label="Write short captions for photos"
        help="A vision model on this computer writes one short caption per photo in the background. It is shown in the photo's info, labeled as the model's, and search finds its words. Your own captions are never changed. Off stops the writing and hides these captions."
        checked={settings.machine_captions}
        disabled={busy}
        testid="setting-machine-captions"
        field="machine_captions"
        onchange={toggle('machine_captions', 'Writing captions')}
      />
    </Section>

    <Section
      title="Things in photos"
      description="Scenes and objects such as beach or dog, found by comparing photos with short phrases."
    >
      <div data-testid="things-status">
        {#if things}
          <p class="flex flex-wrap items-center gap-2 text-body text-fg-1">
            <Badge tone={things.state === 'on' ? 'success' : 'neutral'}>
              {wordsOf(THINGS_STATE_LABELS, things.state)}
            </Badge>
            <span data-testid="things-reason">{things.reason}</span>
          </p>
          {#if things.state === 'on'}
            <p class="mt-1 text-meta text-fg-2 tabular-nums">
              {plural(things.n_meanings, 'thing')}{things.last_run_at
                ? `. Last updated ${formatInstant(things.last_run_at)}`
                : ''}
            </p>
          {/if}
        {:else if thingsFailed}
          <p class="text-body text-fg-2" role="status">
            Whether things in photos are on could not be read. The other settings still
            work.
          </p>
        {:else}
          <Skeleton lines={1} />
        {/if}
      </div>
    </Section>

    <PeopleSettings {settings} {apply} {busy} />
    <PlateTextSettings {settings} onchanged={refresh} />
    <PointsSettings {settings} {apply} {busy} />
    <TidySettings {settings} {apply} {busy} />
    <ExportTemplateSettings />

    <Section
      title="Search model"
      description="The model that turns your photos into what search, things, memories and stacks compare."
    >
      <LibraryEncoderRow />
    </Section>
  {/if}
</PageShell>
