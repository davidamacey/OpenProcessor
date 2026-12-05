/**
 * The person's interface preferences (`{prefix}/account/ui_preferences`): what the screens remember
 * about them on every device, such as the tile size of each family of grids and which sidebar
 * groups are folded. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import type {
  SidebarPreferencesPatch,
  TileSizeRungsPatch,
  UiPreferences,
} from '$contracts/ts/libraryWire';
import { apiFetch, API_PREFIX } from '$lib/api';

const URL = `${API_PREFIX}/account/ui_preferences`;

/** A change names only the keys it sets (the generated patch type lists every key). */
export interface UiPreferencesChange {
  tile_size?: Partial<TileSizeRungsPatch>;
  sidebar?: Partial<SidebarPreferencesPatch>;
}

/** `GET /account/ui_preferences`: every preference with the person's choice or its default. */
export function getUiPreferences(signal?: AbortSignal): Promise<UiPreferences> {
  return apiFetch<UiPreferences>(URL, {}, signal);
}

/** `PATCH /account/ui_preferences`: the named keys change, the others keep their value. */
export function patchUiPreferences(body: UiPreferencesChange): Promise<UiPreferences> {
  return apiFetch<UiPreferences>(URL, {
    method: 'PATCH',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
}
