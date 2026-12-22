/** The Server settings screen's logic: drafts, the one change a save sends, stale saves. */
import { describe, expect, it } from 'vitest';
import { ApiError } from '$lib/api_errors';
import {
  buildPatch,
  defaultPort,
  dirtySections,
  isStale,
  sectionsOf,
  toDraft,
  wordsOf,
} from '$lib/settings/serverSettings';
import type { ServerSettingsAnswer } from '$lib/types_admin_settings';

const ANSWER: ServerSettingsAnswer = {
  revision: 3,
  sign_in: {
    password_sign_in: true,
    password_min_length: 12,
    oidc_issuer: null,
    oidc_client_id: null,
    oidc_scopes: ['openid', 'profile'],
    oidc_role_claim: null,
    oidc_quota_claim: null,
    oidc_admin_group: 'admins',
    oidc_allow_http: false,
    oidc_auto_create: true,
    oidc_button_text: 'Sign in with SSO',
  },
  email: { host: null, port: null, security: 'starttls', username: null, sender: null },
  phones: { hints: true, title_drafts: true },
  videos: { transcode: 'nvenc' },
  exports: { keep_last: 5 },
  models: { turned_off: [] },
  sections: [
    { key: 'sign_in', title: 'Sign-in', help: 'h1' },
    { key: 'email', title: 'Email', help: 'h2' },
  ],
  settings: [{ field: 'email.host', label: 'Mail server', help: 'Empty is off.' }],
  options: {
    smtp_security: [{ value: 'starttls', label: 'STARTTLS' }],
    media_transcode: [{ value: 'nvenc', label: 'Graphics card' }],
    smtp_default_ports: { starttls: 587 },
    password_min_length: { minimum: 8, maximum: 128, default: 12 },
    smtp_port: { minimum: 1, maximum: 65535, default: null },
    export_keep_last: { minimum: 0, maximum: null, default: 5 },
    oidc_default_scopes: ['openid'],
  },
};

describe('server settings drafts', () => {
  it('an untouched draft has no changes and sends no section', () => {
    const d = toDraft(ANSWER);
    expect(dirtySections(ANSWER, d)).toEqual([]);
    expect(buildPatch(ANSWER, d)).toEqual({ expected_revision: 3 });
  });

  it('a changed section is sent whole with the revision read; blank text clears', () => {
    const d = toDraft(ANSWER);
    d.email.host = 'smtp.example.test';
    d.email.sender = 'photos@example.test';
    d.email.port = '2525';
    d.sign_in.oidc_scopes = 'openid, email  profile';
    d.sign_in.oidc_role_claim = '  ';
    const patch = buildPatch(ANSWER, d);
    expect(Object.keys(patch).sort()).toEqual(['email', 'expected_revision', 'sign_in']);
    expect(patch.email).toEqual({
      host: 'smtp.example.test',
      port: 2525,
      security: 'starttls',
      username: null,
      sender: 'photos@example.test',
    });
    expect(patch.sign_in!.oidc_scopes).toEqual(['openid', 'email', 'profile']);
    expect(patch.sign_in!.oidc_role_claim).toBeNull();
    expect(patch.expected_revision).toBe(3);
  });

  it('draws only served words, options and ports', () => {
    expect(wordsOf(ANSWER, 'email.host')).toEqual({
      label: 'Mail server',
      help: 'Empty is off.',
    });
    expect(wordsOf(ANSWER, 'email.port').help).toBe('');
    expect(sectionsOf(ANSWER).map((s) => s.title)).toEqual(['Sign-in', 'Email']);
    expect(defaultPort(ANSWER, 'starttls')).toBe(587);
    expect(defaultPort(ANSWER, 'tls')).toBeNull();
  });

  it('only a 409 revision_conflict is a stale save', () => {
    const conflict = new ApiError(409, '/x', {
      detail: { error: 'revision_conflict', message: 'at revision 4' },
    });
    expect(isStale(conflict)).toBe(true);
    expect(isStale(new ApiError(422, '/x', { detail: 'bad' }))).toBe(false);
  });
});
