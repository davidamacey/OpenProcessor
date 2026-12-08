/**
 * What is running and under which terms: `GET {API_PREFIX}/about` (public, so the sign-in page
 * can offer the source) and the two plain-text routes beside it. The facts are served, never
 * written into the frontend.
 */
import { apiBase, apiFetch, globalApi } from '$lib/api';
import type { AboutInfo } from '$contracts/ts/libraryWire';

export function getAbout(signal?: AbortSignal): Promise<AboutInfo> {
  return apiFetch<AboutInfo>(`${globalApi()}/about`, {}, signal, { global: true });
}

/** The address of a served text (`license_path`, `notices_path`) as a link target. */
export function textUrl(path: string): string {
  return `${apiBase}${path}`;
}

/** The plain-text "what am I running" summary a person pastes into a bug report. */
export function aboutSummary(info: AboutInfo, appName: string): string {
  const lines = [
    `${info.product} ${info.release_version}`,
    `Web app: ${appName}`,
    `Commit: ${info.commit ?? 'not recorded'}`,
    `Built: ${info.build_date ?? 'not recorded'}`,
    `API version: ${info.api_version}`,
    `License: ${info.license_id}`,
    `Source: ${info.source_url}`,
    ...info.features.map((f) => `${f.label}: ${f.on ? 'on' : 'off'}`),
  ];
  return lines.join('\n');
}
