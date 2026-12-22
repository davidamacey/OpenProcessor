/**
 * Wire types of `GET` and `PATCH /curation/admin/settings` (the server settings screen). Every
 * option list, bound and sentence on the screen is in the answer; the screen holds none.
 * Pinned key-for-key to the vendored OpenAPI by `contract/adminSettingsContract.test.ts`.
 */
import type { LabelledChoice } from '$lib/api_account';

export interface SignInSettings {
  password_sign_in: boolean;
  password_min_length: number;
  oidc_issuer: string | null;
  oidc_client_id: string | null;
  oidc_scopes: string[];
  oidc_role_claim: string | null;
  oidc_quota_claim: string | null;
  oidc_admin_group: string;
  oidc_allow_http: boolean;
  oidc_auto_create: boolean;
  oidc_button_text: string;
}

export interface EmailSettings {
  host: string | null;
  port: number | null;
  security: string;
  username: string | null;
  sender: string | null;
}

export interface PhoneSettings {
  hints: boolean;
  title_drafts: boolean;
}

export interface VideoSettings {
  transcode: string;
}

export interface ExportSettings {
  keep_last: number;
}

export interface IntBounds {
  minimum: number | null;
  maximum: number | null;
  default: number | null;
}

export interface SettingWords {
  field: string;
  label: string;
  help: string;
}

export interface SectionWords {
  key: string;
  title: string;
  help: string;
}

export interface ServerSettingsOptions {
  smtp_security: LabelledChoice[];
  media_transcode: LabelledChoice[];
  smtp_default_ports: Record<string, number>;
  password_min_length: IntBounds;
  smtp_port: IntBounds;
  export_keep_last: IntBounds;
  oidc_default_scopes: string[];
}

export interface ModelSettings {
  turned_off: string[];
}

export interface ServerSettingsSections {
  sign_in: SignInSettings;
  email: EmailSettings;
  phones: PhoneSettings;
  videos: VideoSettings;
  exports: ExportSettings;
  models: ModelSettings;
}

export interface ServerSettingsAnswer extends ServerSettingsSections {
  revision: number;
  sections: SectionWords[];
  settings: SettingWords[];
  options: ServerSettingsOptions;
}

/** The sections a change names; a field sent as `null` is cleared, one left out is kept. */
export interface ServerSettingsPatch extends Partial<ServerSettingsSections> {
  expected_revision: number;
}
