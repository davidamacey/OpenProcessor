/**
 * The return from Google's sign-in. Google sends the browser to the root page with `code` and
 * `state` (or `error` and `state` when the person cancelled); the server made the state as `<library slug>.<random>`, so the library comes from the
 * state itself and nothing is kept between leaving and coming back. The whole address is posted
 * to the library that the state names, and the person lands on its Calendars page.
 */
import { completeGoogle } from '$lib/api_libraryCalendar';
import { apiErrorText } from '$lib/api_errors';
import { libraryHref } from '$lib/library/libraryUrl';
import type { ProjectSummary } from '$lib/types_projects';
import { toastStore } from '$stores/toast.svelte';

export interface SignInReturn {
  slug: string;
  redirectedUrl: string;
}

/** The sign-in return an address carries, or null for any other visit to the root page. Google
 *  sends `code` and `state`, or `error` (a cancel is `access_denied`) and `state`; the server
 *  words the refusal of a cancel. */
export function signInReturnOf(url: URL): SignInReturn | null {
  const state = url.searchParams.get('state');
  const answered = url.searchParams.get('code') || url.searchParams.get('error');
  if (!answered || !state) return null;
  const slug = state.slice(0, Math.max(state.indexOf('.'), 0));
  return slug ? { slug, redirectedUrl: url.href } : null;
}

/** Finishes a sign-in return and answers the Calendars page to open; null when the address is
 *  not a return, or the state names no library that can be opened. A refusal is shown as the
 *  server worded it and the page still opens, so the person can start again. */
export async function calendarSignInTarget(
  url: URL,
  projects: readonly ProjectSummary[],
): Promise<string | null> {
  const back = signInReturnOf(url);
  const project = projects.find(
    (p) => p.slug === back?.slug && p.kind === 'library' && p.selectable,
  );
  if (!back || !project) return null;
  try {
    await completeGoogle(project, back.redirectedUrl);
    toastStore.success('Google Calendar is connected');
  } catch (e) {
    toastStore.error(apiErrorText(e));
  }
  return libraryHref('/library/calendars', project.slug);
}
