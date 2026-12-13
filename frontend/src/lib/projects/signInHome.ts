/**
 * Where `/` sends a person who just signed in. The photo library is the personal side of the app, so
 * a person who has a library lands on it, not on the workspace the server lists as its default. The
 * project list is the person's own (the server serves only what they may open) and each project's
 * `kind` is served; this only chooses among them:
 *
 * 1. the served default project, when it is a library;
 * 2. else the only library;
 * 3. else, with several, the one this tab used last, or the project list (no library is guessed);
 * 4. else, with none, and the deployment serving the library alone (`workspaces` is off in the
 *    capabilities), the create-your-library page;
 * 5. else the served default project.
 *
 * "No library" is claimed only from a page the server says is the whole list.
 */
import { createProjectHref, spaceHomeHref } from '$lib/projects/spaceSwitch';
import { lastUsedSlug } from '$lib/projects/lastUsedProject';
import { kindOf } from '$lib/projects/projectKind';
import { capabilitiesStore } from '$stores/capabilities.svelte';
import { projectsStore } from '$stores/projects.svelte';

export type SignInHome = { to: 'path'; href: string } | { to: 'default' };

export async function planSignInHome(): Promise<SignInHome> {
  const libraries = projectsStore.list.filter(
    (p) => p.selectable && kindOf(p) === 'library',
  );
  const home = (slug: string): SignInHome => ({
    to: 'path',
    href: spaceHomeHref('library', slug),
  });
  const fallback = projectsStore.defaultProject;
  if (fallback && kindOf(fallback) === 'library') return home(fallback.slug);
  if (libraries.length === 1) return home(libraries[0]!.slug);
  if (libraries.length > 1) {
    const last = lastUsedSlug('library');
    const used = libraries.find((p) => p.slug === last);
    return used ? home(used.slug) : { to: 'path', href: '/projects' };
  }
  if (!projectsStore.listComplete) return { to: 'default' };
  await capabilitiesStore.ensure();
  return capabilitiesStore.off('workspaces')
    ? { to: 'path', href: createProjectHref('library') }
    : { to: 'default' };
}
