import { redirect } from '@sveltejs/kit';
import {
  calendarSignInTarget,
  signInReturnOf,
} from '$components/library/calendar/signIn';
import { legacyRedirectTarget } from '$lib/projectPaths';
import { projectsStore } from '$stores/projects.svelte';
import type { PageLoad } from './$types';

// `/` is not a page: it redirects to the served default project's
// dashboard (`/p/<default_slug>/dashboard`), query string kept. With no
// selectable project at all, the project list is the only useful place.
// The one other visit: Google's sign-in return (`state` with a `code` or an `error`), which
// finishes in the library the state names and opens its Calendars page. A return no library can
// finish goes to the dashboard without its query, so the state and code never travel on in the
// address (nginx's error log would write them). The redirect replaces the history entry.
export const load: PageLoad = async ({ parent, url }) => {
  const { projectsError } = await parent();
  if (projectsError) return;
  // The list is one served page: the library the state names may sit past it.
  const back = signInReturnOf(url);
  if (back) await projectsStore.ensure(back.slug);
  const signedIn = await calendarSignInTarget(url, projectsStore.list);
  if (signedIn) redirect(307, signedIn);
  const target = projectsStore.defaultProject;
  if (!target) redirect(307, '/projects');
  const search = signInReturnOf(url) ? '' : url.search;
  redirect(307, legacyRedirectTarget('/', search, target.slug)!);
};
