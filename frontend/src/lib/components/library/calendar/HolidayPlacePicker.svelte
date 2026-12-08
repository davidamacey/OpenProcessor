<script lang="ts">
  /**
   * Picks the holiday country and region by name. Both lists are served (`GET {L}/holiday-countries`
   * and `.../{country}/regions`); the typed words only narrow the rows already served. A country is
   * read when the page opens and the regions of a country when it is chosen; choosing another
   * country clears the region. A region list that is empty means the country has none, and the
   * region box is left out.
   */
  import PagedCombobox, { type ComboOption } from '$components/ui/PagedCombobox.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { getHolidayCountries, getHolidayRegions } from '$lib/api_librarySettings';

  interface Props {
    country: string | null;
    region: string | null;
    onchange: (country: string | null, region: string | null) => void;
  }
  let { country, region, onchange }: Props = $props();

  let countries = $state.raw<ComboOption[]>([]);
  let regions = $state.raw<ComboOption[]>([]);
  let countryWords = $state('');
  let regionWords = $state('');
  let error = $state<string | null>(null);

  function id(place: { code: string; name: string }): ComboOption {
    return { id: place.code, text: place.name };
  }
  function narrow(rows: ComboOption[], words: string): ComboOption[] {
    const needle = words.toLowerCase();
    return needle === ''
      ? rows
      : rows.filter(
          (r) => r.text.toLowerCase().includes(needle) || r.id.toLowerCase() === needle,
        );
  }

  $effect(() => {
    const ctrl = new AbortController();
    getHolidayCountries(ctrl.signal).then(
      (got) => (countries = got.countries.map(id)),
      (e) => {
        if (!ctrl.signal.aborted) error = apiErrorText(e);
      },
    );
    return () => ctrl.abort();
  });

  $effect(() => {
    const chosen = country;
    regionWords = '';
    if (!chosen) {
      regions = [];
      return;
    }
    const ctrl = new AbortController();
    getHolidayRegions(chosen, ctrl.signal).then(
      (got) => (regions = got.regions.map(id)),
      (e) => {
        if (!ctrl.signal.aborted) {
          regions = [];
          error = apiErrorText(e);
        }
      },
    );
    return () => ctrl.abort();
  });
</script>

<div class="flex flex-col gap-3" data-testid="holiday-place-picker">
  <div class="w-full max-w-sm">
    <PagedCombobox
      label="Holiday country"
      options={narrow(countries, countryWords)}
      value={country}
      noneLabel="No holidays"
      noun="countries"
      hasMore={false}
      onmore={() => {}}
      onquery={(words) => (countryWords = words)}
      onchange={(code) => onchange(code, null)}
      testid="setting-holiday-country"
    />
    <p class="mt-1 text-meta text-fg-2">
      Type to search. The country decides which holidays can name an event.
    </p>
  </div>
  {#if country && regions.length > 0}
    <div class="w-full max-w-sm">
      <PagedCombobox
        label="Holiday region"
        options={narrow(regions, regionWords)}
        value={region}
        noneLabel="Whole country"
        noun="regions"
        hasMore={false}
        onmore={() => {}}
        onquery={(words) => (regionWords = words)}
        onchange={(code) => onchange(country, code)}
        testid="setting-holiday-subdivision"
      />
      <p class="mt-1 text-meta text-fg-2">
        Optional. For holidays that only apply in one region.
      </p>
    </div>
  {/if}
  {#if error}
    <p class="text-meta text-danger-text" role="alert" data-testid="holiday-place-error">
      {error}
    </p>
  {/if}
</div>
