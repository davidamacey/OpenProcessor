import { apiBase, isPublicPath } from '$lib/api';
import { getSession, type SessionInfo } from '$lib/api_account';
import { ApiError, apiErrorText } from '$lib/api_errors';
import { loadDeploymentProfiles } from '$lib/annotations/deploymentProfiles';
import { projectsStore } from '$stores/projects.svelte';
import type { LayoutLoadEvent } from './$types';

// SPA — no SSR, no prerender. Every page depends on the curation API at
// runtime; static-rendered routes would not have a useful base URL anyway.
export const ssr = false;
export const prerender = false;
export const trailingSlash = 'never';

/** What the root load hands every page: the signed-in person (null on the public pages) and
 *  `signedOut` while the page is on its way to the sign-in page. */
export interface RootData {
  apiBase: string;
  projectsError: string | null;
  session: SessionInfo | null;
  signedOut: boolean;
}

export const load = async ({
  route,
  url,
  untrack,
}: Pick<LayoutLoadEvent, 'route' | 'url' | 'untrack'>): Promise<RootData> => {
  // A load that reads `url` runs again on every URL write, a query-only one included, and the
  // workspace writes its state to the query constantly. Reading `route.id` and the path inside
  // `untrack` reruns it when the page changes, not when its query does.
  void route.id;
  const pathname = untrack(() => url.pathname);
  // The sign-in, setup and share-link pages open with nobody signed in: no session read, no project list
  // (it would answer 401), nothing else.
  if (isPublicPath(pathname)) {
    return { apiBase, projectsError: null, session: null, signedOut: false };
  }
  // Who is signed in comes first. A 401 has already sent the page to `/login` (the 401 branch
  // of `apiFetch`); the page then renders nothing while it leaves.
  let session: SessionInfo;
  try {
    session = await getSession();
  } catch (e) {
    if (e instanceof ApiError && e.status === 401) {
      // `projectsError` makes every child load stop at once (they all read it from `parent()`);
      // the layout renders nothing while `signedOut`, so the text is never shown.
      return { apiBase, projectsError: 'signed out', session: null, signedOut: true };
    }
    return { apiBase, projectsError: apiErrorText(e), session: null, signedOut: false };
  }
  // Global reads only. The served project list comes first: every
  // `/p/[project]` route resolves its slug against it, and `/` plus the
  // legacy bare paths redirect to its default project. A failed load
  // leaves `projectsStore.error` set; the root layout renders a
  // blocking error state instead of the app. Project-scoped boot reads
  // (region profile, keymap) live in `p/[project]/+layout.ts`.
  await projectsStore.load();
  if (projectsStore.error) {
    return { apiBase, projectsError: projectsStore.error, session, signedOut: false };
  }
  // Tier-2 deployment annotation profiles: a static file next to
  // index.html, the same for every project. Never throws; bounded.
  await loadDeploymentProfiles();
  return { apiBase, projectsError: null, session, signedOut: false };
};

export type LayoutLoadData = Awaited<ReturnType<typeof load>>;
