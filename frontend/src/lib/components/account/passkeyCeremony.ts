/**
 * The browser half of a passkey: `@simplewebauthn/browser` 14.0.0 (MIT) does the WebAuthn call
 * and the base64url encoding; the options come from the server untouched and the answer goes
 * back untouched. Docs: https://simplewebauthn.dev/docs/packages/browser
 */
import {
  browserSupportsWebAuthn,
  startAuthentication,
  startRegistration,
  type PublicKeyCredentialCreationOptionsJSON,
  type PublicKeyCredentialRequestOptionsJSON,
} from '@simplewebauthn/browser';
import type { PasskeyOptions } from '$lib/api_account';

/** The person closed the browser's passkey prompt: not an error to show. */
export class CeremonyCancelled extends Error {
  constructor() {
    super('passkey prompt closed');
    this.name = 'CeremonyCancelled';
  }
}

export const passkeysSupported = (): boolean => browserSupportsWebAuthn();

function asCancel(e: unknown): unknown {
  const name = e instanceof Error ? e.name : '';
  return name === 'NotAllowedError' || name === 'AbortError'
    ? new CeremonyCancelled()
    : e;
}

/** Asks the browser to sign in with a passkey; the result is the credential to send back. */
export async function authenticate(
  served: PasskeyOptions,
): Promise<Record<string, unknown>> {
  try {
    const credential = await startAuthentication({
      optionsJSON: served.options as unknown as PublicKeyCredentialRequestOptionsJSON,
    });
    return credential as unknown as Record<string, unknown>;
  } catch (e) {
    throw asCancel(e);
  }
}

/** Asks the browser to make a new passkey. */
export async function register(served: PasskeyOptions): Promise<Record<string, unknown>> {
  try {
    const credential = await startRegistration({
      optionsJSON: served.options as unknown as PublicKeyCredentialCreationOptionsJSON,
    });
    return credential as unknown as Record<string, unknown>;
  } catch (e) {
    throw asCancel(e);
  }
}
