/** The served rule of a project's slug, in words and as a check that only hints: the server decides. */
import type { ProjectLimits } from '$lib/types_projects';

export function slugRule(limits: ProjectLimits): string {
  return `${limits.slug_min} to ${limits.slug_max} characters: lowercase letters, numbers and single hyphens, starting with a letter`;
}

export function breaksSlugRule(slug: string, limits: ProjectLimits): boolean {
  if (slug.length < limits.slug_min || slug.length > limits.slug_max) return true;
  try {
    return !new RegExp(limits.slug_pattern).test(slug);
  } catch {
    return false;
  }
}
