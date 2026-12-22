/**
 * The settings area's one navigation: the person's account, their preferences, the project's
 * sections (from `settingsNav`, so what the backend does not serve is absent), and for an
 * administrator the people, the audit log and remote access. Pure: the layout passes what is served (the role,
 * the project, the sections on offer) and the search text, and draws what comes back.
 */
import type { SidebarGroup } from '$components/ui/SidebarNav.svelte';
import { projectHref } from '$lib/projectPaths';
import { ACCOUNT_TABS, accountTabOf } from '$lib/settings/accountTabs';
import {
  SETTINGS_GROUP_LABELS,
  sectionOfPath,
  searchSections,
  type SettingsGroupId,
  type SettingsSection,
} from '$lib/settings/settingsNav';

export interface HubNavInput {
  admin: boolean;
  /** The project the project sections belong to; `null` leaves them out. */
  slug: string | null;
  /** The sections on offer for it (the caller already dropped the ones not served). */
  sections: readonly SettingsSection[];
  query: string;
}

const ADMIN_ITEMS = [
  {
    id: 'admin:users',
    label: 'Users',
    href: '/admin/users',
    keywords: 'people accounts invite',
  },
  {
    id: 'admin:audit',
    label: 'Audit log',
    href: '/admin/audit',
    keywords: 'sign-ins history',
  },
  {
    id: 'admin:remote-access',
    label: 'Remote access',
    href: '/admin/remote-access',
    keywords: 'links outside home network reachable',
  },
  {
    id: 'admin:settings',
    label: 'Server settings',
    href: '/admin/settings',
    keywords: 'sign-in single sign-on email smtp phones videos exports password',
  },
  {
    id: 'admin:models',
    label: 'Models',
    href: '/admin/models',
    keywords:
      'add a detector upload yolo onnx pt load unload delete turn off memory card',
  },
] as const;

const matches = (words: string, terms: string[]): boolean =>
  terms.every((t) => words.toLowerCase().includes(t));

const GROUP_ORDER: SettingsGroupId[] = ['personal', 'project', 'labelling', 'deployment'];

export function hubGroups({ admin, slug, sections, query }: HubNavInput): SidebarGroup[] {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  const account = ACCOUNT_TABS.filter((t) =>
    matches(`${t.label} ${t.keywords} account`, terms),
  ).map((t) => ({
    id: `account:${t.id}`,
    label: t.label,
    href: t.id === 'profile' ? '/account' : `/account?tab=${t.id}`,
  }));
  const shown = slug ? searchSections(sections, query) : [];
  const project = GROUP_ORDER.map((g) => ({
    heading: SETTINGS_GROUP_LABELS[g],
    items: shown
      .filter((s) => s.group === g)
      .map((s) => ({ id: s.id, label: s.label, href: projectHref(s.path, slug!) })),
  }));
  const administration = admin
    ? ADMIN_ITEMS.filter((i) =>
        matches(`${i.label} ${i.keywords} administration`, terms),
      ).map(({ id, label, href }) => ({ id, label, href }))
    : [];
  const [preferences, ...rest] = project;
  return [
    { heading: 'Account', items: account },
    preferences!,
    { heading: 'Administration', items: administration },
    ...rest,
  ].filter((g) => g.items.length > 0);
}

/** The id of the nav entry the address belongs to (`search` is the query string, with its `?`). */
export function hubCurrent(pathname: string, search: string): string {
  if (pathname === '/account' || pathname.startsWith('/account/')) {
    return `account:${accountTabOf(new URLSearchParams(search).get('tab'))}`;
  }
  if (pathname === '/admin/users') return 'admin:users';
  if (pathname === '/admin/audit') return 'admin:audit';
  if (pathname === '/admin/remote-access') return 'admin:remote-access';
  if (pathname === '/admin/settings') return 'admin:settings';
  if (pathname === '/admin/models') return 'admin:models';
  return sectionOfPath(pathname)?.id ?? '';
}
