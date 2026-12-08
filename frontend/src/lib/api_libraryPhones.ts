/**
 * The phone routes the web Phones page and the connect page use: the library's phones, forgetting
 * one, the connect payload, the device connect that hands a one-time code to the app, and the
 * pairing the signed-in computer approves (`/account/devices/pairings`). Wire
 * models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, globalApi, qs, scoped } from '$lib/api';
import type {
  DeviceConnectAnswer,
  DeviceConnectRequest,
  PhoneConnect,
  PhoneDevice,
  PhoneDevices,
  PhonePairing,
  PhonePairingStarted,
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

const PAIRINGS = '/account/devices/pairings';

/** `POST /curation/account/devices/pairings`: a pairing for the person's library and its one-time code. */
export function startPhonePairing(project: string): Promise<PhonePairingStarted> {
  return apiFetch<PhonePairingStarted>(
    `${globalApi()}${PAIRINGS}`,
    {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ project }),
    },
    undefined,
    { global: true },
  );
}

/** `GET /curation/account/devices/pairings/{pairing_id}`: where the pairing stands, and the phone that claimed it. */
export function getPhonePairing(
  pairingId: string,
  signal?: AbortSignal,
): Promise<PhonePairing> {
  return apiFetch<PhonePairing>(
    `${globalApi()}${PAIRINGS}/${encodeURIComponent(pairingId)}`,
    {},
    signal,
    { global: true },
  );
}

/** `POST .../pairings/{pairing_id}/approve` or `/deny`: the person's verdict on the phone that claimed it. */
export function decidePhonePairing(
  pairingId: string,
  verdict: 'approve' | 'deny',
): Promise<PhonePairing> {
  const id = encodeURIComponent(pairingId);
  if (verdict === 'approve') {
    return apiFetch<PhonePairing>(
      `${globalApi()}${PAIRINGS}/${id}/approve`,
      { method: 'POST' },
      undefined,
      { global: true },
    );
  }
  return apiFetch<PhonePairing>(
    `${globalApi()}${PAIRINGS}/${id}/deny`,
    { method: 'POST' },
    undefined,
    { global: true },
  );
}
