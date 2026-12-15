/**
 * The two links between a library and a workspace: "Show objects" (a library photo's detections
 * in the same project's workspace) and "Show in library" (a workspace image's photo in a library
 * that holds it, as the library's `by_content` answer says).
 */
import { getByContent } from '$lib/api_library';
import { kindOf } from '$lib/projects/projectKind';
import { libraryHref } from '$lib/library/libraryUrl';
import { projectHref, type ProjectHref } from '$lib/projectPaths';
import type { ProjectSummary } from '$lib/types_projects';
import { imageScopeSearch } from '$lib/workspace/workspaceUrl';

/** Libraries asked per workspace image: a bound on the reads, far above the libraries a person has. */
const MAX_LIBRARIES_ASKED = 8;

/** The app path of a library photo in its viewer. */
export function showInLibraryHref(slug: string, imageId: string): ProjectHref {
  return libraryHref(`/library/photo/${encodeURIComponent(imageId)}`, slug);
}

/** The app path of the workspace Detections view on one photo, in project `slug`. */
export function showObjectsHref(slug: string, imageId: string): ProjectHref {
  return projectHref(`/workspace${imageScopeSearch(imageId)}`, slug);
}

export interface HeldIn {
  slug: string;
  /** The photo's id inside that library (the served echo of the lookup). */
  imageId: string;
}

/**
 * The first of `projects` that is a library holding workspace image `imageId`, or null. A library
 * that cannot answer is skipped: the link is an extra way in, and its absence loses nothing.
 */
export async function libraryOfImage(
  imageId: string,
  projects: readonly ProjectSummary[],
  signal: AbortSignal,
): Promise<HeldIn | null> {
  const libraries = projects.filter((p) => kindOf(p) === 'library' && p.selectable);
  for (const library of libraries.slice(0, MAX_LIBRARIES_ASKED)) {
    try {
      const answer = await getByContent(library.prefix, imageId, signal);
      if (answer.present) return { slug: library.slug, imageId: answer.image_id };
    } catch {
      if (signal.aborted) return null;
    }
  }
  return null;
}
