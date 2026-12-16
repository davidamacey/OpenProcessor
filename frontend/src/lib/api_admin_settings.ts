/** `/curation/admin/settings` (administrator): the deployment-wide server settings. */
import { apiFetch, globalApi } from '$lib/api';
import type {
  ServerSettingsAnswer,
  ServerSettingsPatch,
} from '$lib/types_admin_settings';

const GLOBAL = { global: true } as const;

export function getServerSettings(signal?: AbortSignal): Promise<ServerSettingsAnswer> {
  return apiFetch<ServerSettingsAnswer>(
    `${globalApi()}/admin/settings`,
    {},
    signal,
    GLOBAL,
  );
}

/** Asks for a fresh proof of identity first: run it through `stepUp.run`. */
export function patchServerSettings(
  body: ServerSettingsPatch,
): Promise<ServerSettingsAnswer> {
  return apiFetch<ServerSettingsAnswer>(
    `${globalApi()}/admin/settings`,
    {
      method: 'PATCH',
      body: JSON.stringify(body),
    },
    undefined,
    GLOBAL,
  );
}
