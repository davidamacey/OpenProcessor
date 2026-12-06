import { loadHubProject } from '$lib/settings/hubProject';
import type { LayoutLoad } from './$types';

// Outside `/p/<slug>`, so the settings area picks the project its top bar and project sections speak for.
export const load: LayoutLoad = async ({ parent }) => loadHubProject(parent);
