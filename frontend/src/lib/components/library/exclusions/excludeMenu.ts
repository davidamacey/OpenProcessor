/**
 * The "Exclude…" entries of the person menu and the object chip menu (mount points
 * `person.menu` and `class.chip.menu`). A menu item cannot open a dialog, so each is a link to
 * the exclusions page with the subject filled in; the form opens there.
 */
import type { MenuItem } from '$components/ui/Menu.svelte';
import type { Person } from '$contracts/ts/libraryWire';
import { libraryHref } from '$lib/library/libraryUrl';

/** The exact page of the rule form that prefills a subject. */
export function newRulePath(
  kind: 'person' | 'class',
  subject: string,
): `/library/exclusions?${string}` {
  const params = new URLSearchParams({ new: kind, [kind]: subject });
  return `/library/exclusions?${params.toString()}`;
}

export function excludePersonItems(person: Person): MenuItem[] {
  return [
    {
      id: 'exclude',
      label: 'Exclude…',
      icon: 'ban',
      hint: 'Keeps this person out of your views, memories and projects. Your files are never changed.',
      href: libraryHref(newRulePath('person', person.person_id)),
      testid: 'person-menu-exclude',
    },
  ];
}

export function excludeClassItems(className: string): MenuItem[] {
  return [
    {
      id: 'exclude',
      label: 'Exclude…',
      icon: 'ban',
      href: libraryHref(newRulePath('class', className)),
      testid: 'class-menu-exclude',
    },
  ];
}
