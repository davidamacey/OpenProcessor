/**
 * The phone routes the web Phones page and the connect page use: the library's phones, forgetting
 * one, the connect payload, and the device connect that hands a one-time code to the app. Wire
 * models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, globalApi, qs, scoped } from '$lib/api';
import type {
  DeviceConnectAnswer,
  DeviceConnectRequest,
  PhoneConnect,
  PhoneDevice,
  PhoneDevices,
} from '$contracts/ts/libraryWire';

/** One page of phones is at most this many. */
export const PHONES_PAGE_LIMIT = 50;

/** `GET {L}/phone/devices`: the phones, most recently seen first, with the served state words. */
export function getPhoneDevices(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<PhoneDevices> {
  return apiFetch<PhoneDevices>(
    `${scoped()}/library/phone/devices${qs({ cursor, limit: PHONES_PAGE_LIMIT })}`,
    {},
    signal,
  );
}

/** `DELETE {L}/phone/devices/{device_id}`: forgets the phone and ends its key. */
export function forgetPhoneDevice(deviceId: string): Promise<PhoneDevice> {
  return apiFetch<PhoneDevice>(
    `${scoped()}/library/phone/devices/${encodeURIComponent(deviceId)}`,
    { method: 'DELETE' },
  );
}

/** `GET {L}/phone/connect`: the server address and library the QR code carries (no credential). */
export function getPhoneConnect(signal?: AbortSignal): Promise<PhoneConnect> {
  return apiFetch<PhoneConnect>(`${scoped()}/library/phone/connect`, {}, signal);
}

/**
 * `POST /curation/account/devices/connect`: the signed-in person lets the app they opened this
 * page from in; the answer is the address that returns the one-time code to the app.
 */
export function connectDevice(
  request: DeviceConnectRequest,
): Promise<DeviceConnectAnswer> {
  return apiFetch<DeviceConnectAnswer>(
    `${globalApi()}/account/devices/connect`,
    {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(request),
    },
    undefined,
    { global: true },
  );
}
