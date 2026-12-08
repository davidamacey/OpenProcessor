import { redirect } from '@sveltejs/kit';
import { pageRedirect } from '$lib/projects/projectPanels';
import { kindOf } from '$lib/projects/projectKind';
import type { LayoutLoad } from './$types';

// A settings page whose routes refuse a library (the scores) sends it to the settings home. The
// project layout above already resolved the slug; an unknown one has no project to ask.
export const load: LayoutLoad = async ({ parent, url }) => {
  const { resolution } = await parent();
  if (resolution?.kind !== 'ok') return;
  const away = pageRedirect(url.pathname, kindOf(resolution.project));
  if (away) redirect(307, away);
};
