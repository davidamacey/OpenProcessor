/** `GET {globalApi()}/system/capabilities`: what this deployment can do and why a feature is off. */
import { apiFetch, globalApi } from '$lib/api';
import type { SystemCapabilities } from '$contracts/ts/libraryWire';

export function getCapabilities(signal?: AbortSignal): Promise<SystemCapabilities> {
  return apiFetch<SystemCapabilities>(`${globalApi()}/system/capabilities`, {}, signal, {
    global: true,
  });
}
