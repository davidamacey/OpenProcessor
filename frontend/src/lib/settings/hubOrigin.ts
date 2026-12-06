/**
 * Where the way out of the settings area goes. The area is the account page, the administrator's
 * pages and a project's settings (`isHubPath`): one place with one close control. That control
 * must return to the page the person came from, and the browser's own Back cannot say which that
 * was: a tab change inside the area is a history entry too, a reload forgets the app's history, a
 * sign-in redirect leaves the sign-in page behind it. So the one navigation that enters the area
 * from outside records its origin (`noteHubNavigation`, fed from the root layout's
 * `beforeNavigate`, so it is known before the new screen renders), kept in `sessionStorage` for the
 * tab like the other per-tab view state, and dropped once a navigation has finished outside the
 * area (`settleHubOrigin`, from `afterNavigate`: a navigation another handler cancels leaves it). With no origin the control goes to the home the caller passes
 * (the library home), never to `/`, which redirects to whichever project is the deployment's
 * default.
 */
import { sectionLabel, sectionOf } from '$lib/projectPaths';
import type { ProjectKind } from '$lib/types';

const KEY = 'cropwright.settingsOrigin';

/** Pages that are no place to come back to: a sign-in or setup step, or a redirect. */
const NOT_AN_ORIGIN = /^\/(login|setup|connect)(\/|\?|$)/;

/** Whether `pathname` is a screen of the settings area. */
export function isHubPath(pathname: string): boolean {
  return (
    pathname === '/account' ||
    pathname.startsWith('/account/') ||
    pathname.startsWith('/admin/') ||
    /^\/p\/[^/]+\/settings(\/|$)/.test(pathname)
  );
}

function read(): string | null {
  try {
    return sessionStorage.getItem(KEY);
  } catch {
    return null;
  }
}

function write(value: string | null): void {
  try {
    if (value === null) sessionStorage.removeItem(KEY);
    else sessionStorage.setItem(KEY, value);
  } catch {
    // storage unavailable: the control falls back to the library home
  }
}

function usable(url: URL): boolean {
  const path = url.pathname;
  return path !== '/' && !isHubPath(path) && !NOT_AN_ORIGIN.test(path);
}

/** Records the origin when a navigation (`from` and `to` as `beforeNavigate` gives them) enters
 *  the area from a page outside it; a move inside the area keeps the origin it has. */
export function noteHubNavigation(from: URL | null, to: URL | null): void {
  if (!to || !isHubPath(to.pathname)) return;
  if (from && !isHubPath(from.pathname) && usable(from)) {
    write(`${from.pathname}${from.search}`);
  }
}

/** Forgets the origin once a navigation has finished on a page outside the area. */
export function settleHubOrigin(to: URL | null): void {
  if (to && !isHubPath(to.pathname)) write(null);
}

/** The recorded origin, or `null` when the person did not come from a page of the app. */
export function hubOrigin(): string | null {
  return read();
}

/** Where the close control goes: the origin, else `home`. */
export function closeTarget(home: string): string {
  return read() ?? home;
}

/** The words of the close control for the page it goes to. */
export function originLabel(path: string | null, kind: ProjectKind): string {
  if (path?.startsWith('/projects')) return 'Projects';
  if (path?.startsWith('/shared')) return 'Shared with me';
  const section = path ? sectionOf(path.split(/[?#]/)[0]!) : null;
  if (section) return sectionLabel(section);
  return kind === 'library' ? 'Library' : 'Workspace';
}
