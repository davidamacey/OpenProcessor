/**
 * The logic of the Server settings screen, pure. The served answer holds every value, option, bound
 * and sentence; this turns it into form drafts and back into the one change a save sends, and says
 * which sections differ. It adds no word and no option list of its own.
 */
import { ApiError, structuredErrorCode } from '$lib/api_errors';
import type {
  ServerSettingsAnswer,
  ServerSettingsPatch,
  ServerSettingsSections,
} from '$lib/types_admin_settings';

/** The sections this screen edits; the models that are off are switched on the Models screen. */
export type SectionKey = Exclude<keyof ServerSettingsSections, 'models'>;

/** The form's values: blank text is `''`, the scopes one line, the port text. */
export interface Draft {
  sign_in: Omit<ServerSettingsSections['sign_in'], 'oidc_scopes'> & {
    oidc_scopes: string;
  };
  email: Omit<ServerSettingsSections['email'], 'port'> & { port: string };
  phones: ServerSettingsSections['phones'];
  videos: ServerSettingsSections['videos'];
  exports: ServerSettingsSections['exports'];
}

const text = (v: string | null): string => v ?? '';
const unset = (v: string): string | null => v.trim() || null;

export function toDraft(a: ServerSettingsAnswer): Draft {
  const s = a.sign_in;
  const e = a.email;
  return {
    sign_in: {
      ...s,
      oidc_issuer: text(s.oidc_issuer),
      oidc_client_id: text(s.oidc_client_id),
      oidc_role_claim: text(s.oidc_role_claim),
      oidc_quota_claim: text(s.oidc_quota_claim),
      oidc_scopes: s.oidc_scopes.join(' '),
    },
    email: {
      ...e,
      host: text(e.host),
      username: text(e.username),
      sender: text(e.sender),
      port: e.port === null ? '' : String(e.port),
    },
    phones: { ...a.phones },
    videos: { ...a.videos },
    exports: { ...a.exports },
  };
}

/** One section of a draft as the wire carries it: blank text is `null` (cleared). */
export function sectionBody<K extends SectionKey>(
  key: K,
  draft: Draft,
): ServerSettingsSections[K] {
  if (key === 'sign_in') {
    const s = draft.sign_in;
    return {
      ...s,
      oidc_issuer: unset(s.oidc_issuer ?? ''),
      oidc_client_id: unset(s.oidc_client_id ?? ''),
      oidc_role_claim: unset(s.oidc_role_claim ?? ''),
      oidc_quota_claim: unset(s.oidc_quota_claim ?? ''),
      oidc_scopes: s.oidc_scopes.split(/[\s,]+/).filter(Boolean),
    } as ServerSettingsSections[K];
  }
  if (key === 'email') {
    const e = draft.email;
    const port = e.port.trim();
    return {
      ...e,
      host: unset(e.host ?? ''),
      username: unset(e.username ?? ''),
      sender: unset(e.sender ?? ''),
      port: port === '' ? null : Number(port),
    } as ServerSettingsSections[K];
  }
  return { ...draft[key] } as unknown as ServerSettingsSections[K];
}

const same = (a: unknown, b: unknown): boolean => JSON.stringify(a) === JSON.stringify(b);

/** The sections whose draft differs from what the server holds. */
export function dirtySections(a: ServerSettingsAnswer, draft: Draft): SectionKey[] {
  const keys: SectionKey[] = ['sign_in', 'email', 'phones', 'videos', 'exports'];
  return keys.filter((k) => !same(sectionBody(k, draft), a[k]));
}

export function buildPatch(a: ServerSettingsAnswer, draft: Draft): ServerSettingsPatch {
  const patch: ServerSettingsPatch = { expected_revision: a.revision };
  for (const k of dirtySections(a, draft)) {
    (patch as unknown as Record<string, unknown>)[k] = sectionBody(k, draft);
  }
  return patch;
}

/** The served label and help of `section.field`; a field the server has no words for shows its name. */
export function wordsOf(
  a: ServerSettingsAnswer,
  field: string,
): { label: string; help: string } {
  const w = a.settings.find((x) => x.field === field);
  return { label: w?.label ?? field, help: w?.help ?? '' };
}

/** The sections in the served order, with their served title and help. */
export function sectionsOf(a: ServerSettingsAnswer) {
  return a.sections.filter((s) => s.key in a);
}

/** The port the server uses when the field is empty, for the security chosen. */
export function defaultPort(a: ServerSettingsAnswer, security: string): number | null {
  return a.options.smtp_default_ports[security] ?? null;
}

/** A save refused because another administrator saved first (409 `revision_conflict`). */
export function isStale(e: unknown): boolean {
  return (
    e instanceof ApiError &&
    e.status === 409 &&
    structuredErrorCode(e.body) === 'revision_conflict'
  );
}
