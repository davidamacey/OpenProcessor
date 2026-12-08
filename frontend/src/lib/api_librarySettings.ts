/**
 * The library's settings routes (`{prefix}/library/settings`, `{prefix}/library/holidays`,
 * `{prefix}/library/holiday-countries`): the settings with the revision a write goes against, the
 * holidays of the library's country and the countries and regions the holiday setting can name.
 * Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  HolidayCountries,
  HolidayRegions,
  Holidays,
  LibrarySettings,
  LibrarySettingsPatch,
} from '$contracts/ts/libraryWire';

/** What a settings write changes: the fields it names, nothing else. */
export type SettingsChange = Partial<Omit<LibrarySettingsPatch, 'expected_revision'>>;

/** `GET {L}/settings`: the library's settings with the revision to write against. */
export function getLibrarySettings(signal?: AbortSignal): Promise<LibrarySettings> {
  return apiFetch<LibrarySettings>(`${scoped()}/library/settings`, {}, signal);
}

/** `PATCH {L}/settings`: changes the named settings; a stale revision answers 409. */
export function patchLibrarySettings(
  body: SettingsChange & Pick<LibrarySettingsPatch, 'expected_revision'>,
): Promise<LibrarySettings> {
  return apiFetch<LibrarySettings>(`${scoped()}/library/settings`, {
    method: 'PATCH',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
}

/** `GET {L}/holidays`: the holidays of the library's country in one year. */
export function getHolidays(year: number, signal?: AbortSignal): Promise<Holidays> {
  return apiFetch<Holidays>(`${scoped()}/library/holidays${qs({ year })}`, {}, signal);
}

/** `GET {L}/holiday-countries`: the countries the holiday setting can name, with their names. */
export function getHolidayCountries(signal?: AbortSignal): Promise<HolidayCountries> {
  return apiFetch<HolidayCountries>(`${scoped()}/library/holiday-countries`, {}, signal);
}

/** `GET {L}/holiday-countries/{country}/regions`: a country's regions with holidays of their own. */
export function getHolidayRegions(
  country: string,
  signal?: AbortSignal,
): Promise<HolidayRegions> {
  return apiFetch<HolidayRegions>(
    `${scoped()}/library/holiday-countries/${encodeURIComponent(country)}/regions`,
    {},
    signal,
  );
}
