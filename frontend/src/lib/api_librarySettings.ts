/**
 * The library's settings routes (`{prefix}/library/settings`, `{prefix}/library/holidays`): the
 * settings with the revision a write goes against, and the holidays of the library's country.
 * Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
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
