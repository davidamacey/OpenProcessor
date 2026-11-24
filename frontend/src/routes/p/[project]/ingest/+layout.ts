import { redirect } from '@sveltejs/kit';
import { pageRedirect } from '$lib/projects/projectPanels';
import { kindOf } from '$lib/projects/projectKind';
import type { LayoutLoad } from './$types';

// The dataset import job page reads routes that refuse a library: it lands on the Ingest tabs. The
// project layout above already resolved the slug; an unknown one has no project to ask.
export const load: LayoutLoad = async ({ parent, url }) => {
  const { resolution } = await parent();
  if (resolution?.kind !== 'ok') return;
  const away = pageRedirect(url.pathname, kindOf(resolution.project), url.search);
  if (away) redirect(307, away);
};
