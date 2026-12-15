import { error } from '@sveltejs/kit';
import type { PageLoad } from './$types';

// Every address no screen names is a 404. The route exists for the types too: with no catch-all,
// SvelteKit's generated `Path` type has no member for an address built at run time (`projectHref()`),
// and every `resolve(projectHref(...))` call fails to compile.
export const load: PageLoad = () => {
  error(404, 'Not found');
};
