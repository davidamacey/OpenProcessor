/** `types_admin_settings.ts` vs the vendored OpenAPI: each interface is compile-time exact against its key map and pinned to the schema's property set. */
import { describe, expect, it } from 'vitest';
import spec from '$contracts/openapi/curation.json';
import type * as T from '$lib/types_admin_settings';

type Schema = { properties?: Record<string, unknown>; required?: string[] };
const schemas = (spec as { components: { schemas: Record<string, Schema> } }).components
  .schemas;
const keys = <K extends string>(o: Record<K, true>) => Object.keys(o).sort();

const CASES: [string, string[]][] = [
  [
    'SignInSettings',
    keys({
      password_sign_in: true,
      password_min_length: true,
      oidc_issuer: true,
      oidc_client_id: true,
      oidc_scopes: true,
      oidc_role_claim: true,
      oidc_quota_claim: true,
      oidc_admin_group: true,
      oidc_allow_http: true,
      oidc_auto_create: true,
      oidc_button_text: true,
    } satisfies Record<keyof T.SignInSettings, true>),
  ],
  [
    'EmailSettings',
    keys({
      host: true,
      port: true,
      security: true,
      username: true,
      sender: true,
    } satisfies Record<keyof T.EmailSettings, true>),
  ],
  [
    'PhoneSettings',
    keys({ hints: true, title_drafts: true } satisfies Record<
      keyof T.PhoneSettings,
      true
    >),
  ],
  [
    'VideoSettings',
    keys({ transcode: true } satisfies Record<keyof T.VideoSettings, true>),
  ],
  [
    'ExportSettings',
    keys({ keep_last: true } satisfies Record<keyof T.ExportSettings, true>),
  ],
  [
    'ModelSettings',
    keys({ turned_off: true } satisfies Record<keyof T.ModelSettings, true>),
  ],
  [
    'IntBounds',
    keys({ minimum: true, maximum: true, default: true } satisfies Record<
      keyof T.IntBounds,
      true
    >),
  ],
  [
    'SettingWords',
    keys({ field: true, label: true, help: true } satisfies Record<
      keyof T.SettingWords,
      true
    >),
  ],
  [
    'SectionWords',
    keys({ key: true, title: true, help: true } satisfies Record<
      keyof T.SectionWords,
      true
    >),
  ],
  [
    'ServerSettingsOptions',
    keys({
      smtp_security: true,
      media_transcode: true,
      smtp_default_ports: true,
      password_min_length: true,
      smtp_port: true,
      export_keep_last: true,
      oidc_default_scopes: true,
    } satisfies Record<keyof T.ServerSettingsOptions, true>),
  ],
  [
    'ServerSettingsAnswer',
    keys({
      revision: true,
      sign_in: true,
      email: true,
      phones: true,
      videos: true,
      exports: true,
      models: true,
      sections: true,
      settings: true,
      options: true,
    } satisfies Record<keyof T.ServerSettingsAnswer, true>),
  ],
  [
    'ServerSettingsPatch',
    keys({
      expected_revision: true,
      sign_in: true,
      email: true,
      phones: true,
      videos: true,
      exports: true,
      models: true,
    } satisfies Record<keyof T.ServerSettingsPatch, true>),
  ],
];

describe('types_admin_settings.ts matches the vendored OpenAPI', () => {
  it.each(CASES)('%s', (name, ours) => {
    const schema = schemas[name];
    expect(schema, `${name} missing from the vendored OpenAPI`).toBeDefined();
    expect(ours).toEqual(Object.keys(schema!.properties ?? {}).sort());
  });

  it('the change requires only the revision it is based on', () => {
    expect(schemas.ServerSettingsPatch!.required).toEqual(['expected_revision']);
  });
});
