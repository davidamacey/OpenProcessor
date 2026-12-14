/**
 * Every in-app URL is built here (owner decision: the active project
 * lives in the URL path ONLY, `/p/<slug>/...`). Call sites never
 * hand-assemble `/p/...`: links and `goto()`s go through `projectHref()`
 * (wrapped in SvelteKit's `resolve()` at the call site, which the
 * `svelte/no-navigation-without-resolve` lint rule requires), the
 * switcher through `switchProjectHref()`, and the `/` + legacy bare-path
 * redirects through `legacyRedirectTarget()`.
 */

import { ProjectNotSelectedError } from '$lib/api';
import { NAV_ENTRIES } from '$lib/library/navEntries';
import type { ProjectKind } from '$lib/types';
import { projectsStore } from '$stores/projects.svelte';

/** The nav groups, in header order. A group with one section is a plain link; a group with
 *  several is a menu. */
const NAV_GROUP_LABELS = {
  library: 'Library',
  home: 'Dashboard',
  data: 'Data',
  work: 'Workspace',
  quality: 'Data quality',
  model: 'Training',
  settings: 'Settings',
} as const;
export type NavGroupId = keyof typeof NAV_GROUP_LABELS;

/**
 * The one navigation table: every page section under `/p/[project]/`, in the order the header
 * shows them, with its human label and its group. The header nav, the mobile drawer, the
 * breadcrumb and the project switcher all read this; nothing else spells a section label.
 * `hidden` sections have a page but no nav entry (reached from another page). `kinds` names the
 * project kinds a section is for: the pages of a workspace-only section read photos through
 * routes the server refuses a library (`409 project_is_library`), so a library neither shows
 * them nor opens them (see `sectionRedirect`).
 */
const WORKSPACE: readonly ProjectKind[] = ['workspace'];
const LIBRARY: readonly ProjectKind[] = ['library'];
const BOTH: readonly ProjectKind[] = ['workspace', 'library'];

const SECTION_TABLE = [
  { section: 'library', label: 'Library', group: 'library', kinds: LIBRARY },
  { section: 'dashboard', label: 'Dashboard', group: 'home', kinds: WORKSPACE },
  { section: 'ingest', label: 'Ingest', group: 'data', kinds: BOTH },
  { section: 'classes', label: 'Classes', group: 'data', kinds: WORKSPACE },
  { section: 'images', label: 'Images', group: 'data', hidden: true, kinds: WORKSPACE },
  { section: 'plate_text', label: 'Plate text', group: 'data', kinds: WORKSPACE },
  { section: 'workspace', label: 'Workspace', group: 'work', kinds: WORKSPACE },
  { section: 'quality', label: 'Data quality', group: 'quality', kinds: WORKSPACE },
  { section: 'export', label: 'Export', group: 'model', kinds: WORKSPACE },
  { section: 'train', label: 'Train', group: 'model', kinds: WORKSPACE },
  { section: 'bakeoff', label: 'Bake-off', group: 'model', kinds: WORKSPACE },
  { section: 'models', label: 'Models', group: 'model', kinds: BOTH },
  { section: 'settings', label: 'Settings', group: 'settings', kinds: BOTH },
] as const;

const PROJECT_SECTIONS = SECTION_TABLE.map((r) => r.section);
export type ProjectSection = (typeof SECTION_TABLE)[number]['section'];

type SectionRow = (typeof SECTION_TABLE)[number];

/** Whether a project of `kind` has `row`'s pages at all. */
function forKind(row: SectionRow, kind: ProjectKind): boolean {
  return row.kinds.includes(kind);
}

/** Whether `row` has a nav entry on a project of `kind`. */
function inNav(row: SectionRow, kind: ProjectKind): boolean {
  return !('hidden' in row) && forKind(row, kind);
}

/** Every section a project of `kind` has pages for, in table order (nav entry or not). */
export function sectionsOf(kind: ProjectKind): ProjectSection[] {
  return SECTION_TABLE.filter((r) => forKind(r, kind)).map((r) => r.section);
}

/** The section a project of `kind` lands on when none is named: a library opens on its photos. */
export function defaultSectionFor(kind: ProjectKind): ProjectSection {
  return kind === 'library' ? 'library' : DEFAULT_SECTION;
}

/** The header's primary navigation of a workspace project, in order: the sections that have a
 *  nav entry. The navigation spec pins the order.
 *  @internal */
export const PRIMARY_NAV: ReadonlyArray<{ section: ProjectSection; label: string }> =
  SECTION_TABLE.filter((r) => inNav(r, 'workspace')).map(({ section, label }) => ({
    section,
    label,
  }));

export interface NavGroup {
  id: NavGroupId;
  label: string;
  sections: ReadonlyArray<{ section: ProjectSection; label: string }>;
}

/** The nav of a project of `kind`, folded into its groups, for the grouped header. A group with
 *  no section on that kind is left out (the Library group shows only on a library). `off` lists
 *  sections whose feature this deployment leaves off (the capability document): no entry for them. */
export function navGroupsFor(
  kind: ProjectKind,
  off: ReadonlySet<ProjectSection> = new Set(),
): ReadonlyArray<NavGroup> {
  return (Object.keys(NAV_GROUP_LABELS) as NavGroupId[])
    .map((id) => ({
      id,
      label: NAV_GROUP_LABELS[id],
      sections: SECTION_TABLE.filter(
        (r) => r.group === id && inNav(r, kind) && !off.has(r.section),
      ).map(({ section, label }) => ({ section, label })),
    }))
    .filter((g) => g.sections.length > 0);
}

/** The human label of `section`. */
export function sectionLabel(section: ProjectSection): string {
  return SECTION_TABLE.find((r) => r.section === section)!.label;
}

/** The nav group a section sits in. */
export function navGroupOf(section: ProjectSection): NavGroupId {
  return SECTION_TABLE.find((r) => r.section === section)!.group;
}

/** Labels of the known sub-pages (the path segment after the section). A segment not listed
 *  here is an object's name or id and is shown as it is. */
const SUBPAGE_LABELS: Partial<Record<ProjectSection, Record<string, string>>> = {
  quality: {
    ready: 'Ready to train',
    audit: 'Accuracy audit',
    history: 'Label history',
  },
  settings: {
    'embedding-spaces': 'Embedding spaces',
    'ingest-policy': 'Ingest policy',
    processing: 'Processing',
    keyboard: 'Keyboard shortcuts',
    system: 'System status',
    'cluster-profiles': 'Cluster profiles',
    'assist-loop-presets': 'Assist-loop presets',
    'near-dup-profiles': 'Near-duplicate profiles',
    'serving-profiles': 'Serving profiles',
    scores: 'Curation scores',
    models: 'Models and VLM',
    'new-endpoint': 'New endpoint',
    'open-vocab': 'Open vocabulary',
    presets: 'Presets',
    'prompt-packs': 'Prompt packs',
    'region-profiles': 'Region profiles',
  },
};

/** Sub-page segments that have no page of their own: the objects under them are listed on the
 *  page named here, so their crumb says that page and links to it. */
/** Path segments that only group the pages under them and have no page of their own: they
 *  get no crumb (`/settings/models/vlm/<name>` is an endpoint, not a "vlm" page). */
const GROUPING_SEGMENTS: Partial<Record<ProjectSection, readonly string[]>> = {
  settings: ['presets', 'vlm'],
};

const SUBPAGE_HOMES: Partial<Record<ProjectSection, Record<string, string>>> = {
  settings: { 'ingest-profiles': 'ingest-policy' },
};

export interface Crumb {
  label: string;
  /** An app path for `resolve()`; absent for the group (no page) and for the current page. */
  href?: string;
}

/** Whether `rest` (the path after the section) is an object page, the only pages that show a
 *  breadcrumb: the import job, the image editor, a settings item editor. A section or a tab
 *  page is marked by the nav and the tab strip. */
function isObjectPage(section: ProjectSection, rest: string[]): boolean {
  if (section === 'ingest') return rest[0] === 'imports' && rest.length === 2;
  if (section === 'images') return rest.length === 1;
  if (section === 'settings') return rest.length >= 2;
  return false;
}

/**
 * The breadcrumb of an object page: the nav group (when it has several sections), the section,
 * then each sub-page and the object. `objectName` is the object's served name (a file name, an
 * import name); without it the path segment is shown. Empty on every other page and outside
 * `/p/<slug>/<section>`.
 */
export function breadcrumbOf(
  pathname: string,
  slug?: string,
  objectName?: string,
): Crumb[] {
  const parts = pathname.split('/').filter(Boolean);
  const section = parts[0] === 'p' && parts[2] && isSection(parts[2]) ? parts[2] : null;
  if (!section) return [];
  const rest = parts.slice(3);
  if (!isObjectPage(section, rest)) return [];
  const group = navGroupsFor(projectsStore.kind).find(
    (g) => g.id === navGroupOf(section),
  )!;
  const crumbs: Crumb[] = [];
  if (group.sections.length > 1) crumbs.push({ label: group.label });
  // The import job belongs to the Import tab of Ingest, so its trail goes back to that tab.
  const sectionPath = section === 'ingest' ? '/ingest?tab=import' : `/${section}`;
  crumbs.push({
    label: sectionLabel(section),
    href: projectHref(sectionPath as ProjectSubPath, slug),
  });
  const labels = SUBPAGE_LABELS[section] ?? {};
  const grouping = GROUPING_SEGMENTS[section] ?? [];
  const all = section === 'ingest' ? rest.slice(1) : rest;
  const segments = all;
  let path = `/${section}${section === 'ingest' ? '/imports' : ''}`;
  const homes = SUBPAGE_HOMES[section] ?? {};
  segments.forEach((seg, i) => {
    const last = i === segments.length - 1;
    const home = last ? undefined : homes[seg];
    path += `/${home ?? seg}`;
    const shown = home ?? seg;
    if (!last && grouping.includes(shown)) return;
    crumbs.push({
      label:
        last && objectName ? objectName : (labels[shown] ?? decodeURIComponent(shown)),
      ...(last ? {} : { href: projectHref(path as ProjectSubPath, slug) }),
    });
  });
  return crumbs;
}

/** A path inside a project: a known section, plus any sub-path, query
 *  or hash (`/workspace?view=review&queue=to_label`, `/workspace?view=clusters`, `/settings#keyboard`). */
export type ProjectSubPath = `/${ProjectSection}${string}`;

/** The section a project lands on when none is named. */
export const DEFAULT_SECTION: ProjectSection = 'dashboard';

function isSection(s: string): s is ProjectSection {
  return (PROJECT_SECTIONS as readonly string[]).includes(s);
}

/**
 * `/p/<slug><path>` for the active project (or an explicit `slug`).
 * Throws `ProjectNotSelectedError` when there is no active project —
 * only code rendered under `/p/[project]` builds project links.
 */
export function projectHref<P extends ProjectSubPath>(path: P, slug?: string): string {
  const s = slug ?? projectsStore.current?.slug;
  if (!s) throw new ProjectNotSelectedError();
  return `/p/${encodeURIComponent(s)}${path}`;
}

/** The Workspace Clusters results for the crops nearest to `cropId` ("More like this"). */
export function similarHref(cropId: string, slug?: string): string {
  return projectHref(
    `/workspace?view=clusters&similar_to=${encodeURIComponent(cropId)}`,
    slug,
  );
}

/** Query params that name something inside ONE project (a crop, a
 *  class id, the Workspace's focused item, open cluster or similarity anchor) and so never
 *  carry over to another project. */
const PROJECT_LOCAL_PARAMS = ['crop_id', 'class', 'focus', 'scope', 'similar_to'];

/**
 * Where the switcher goes: the same section under `toSlug`. Anything
 * that names an object inside the old project is dropped — the
 * `crop_id`/`class`/`focus`/`scope`/`similar_to` query params —
 * because ids don't carry across projects. Every other query param
 * (e.g. `view`, `queue`) is kept. Outside `/p/...` it lands on the default
 * section.
 */
export function switchProjectHref(
  url: Pick<URL, 'pathname' | 'search'>,
  toSlug: string,
): string {
  const parts = url.pathname.split('/').filter(Boolean);
  const section = parts[0] === 'p' && parts[2] && isSection(parts[2]) ? parts[2] : null;
  if (!section) return `/p/${encodeURIComponent(toSlug)}/${DEFAULT_SECTION}`;
  const params = new URLSearchParams(url.search);
  for (const k of PROJECT_LOCAL_PARAMS) params.delete(k);
  const q = params.toString();
  return `/p/${encodeURIComponent(toSlug)}/${section}${q ? `?${q}` : ''}`;
}

/**
 * The redirect for `/` and the legacy bare paths (`/classes?x=1`,
 * `/export`, ...): the same path under `/p/<defaultSlug>`, query
 * string kept. `/` goes to the default section. `null` when the first
 * segment isn't a project section (the caller answers 404).
 */
export function legacyRedirectTarget(
  pathname: string,
  search: string,
  defaultSlug: string,
): string | null {
  const parts = pathname.split('/').filter(Boolean);
  const slug = encodeURIComponent(defaultSlug);
  if (parts.length === 0) return `/p/${slug}/${DEFAULT_SECTION}${search}`;
  if (!isSection(parts[0]!)) return null;
  return `/p/${slug}/${parts.join('/')}${search}`;
}

/** The section of a `/p/<slug>/<section>/...` pathname, if any. */
export function sectionOf(pathname: string): ProjectSection | null {
  const parts = pathname.split('/').filter(Boolean);
  return parts[0] === 'p' && parts[2] && isSection(parts[2]) ? parts[2] : null;
}

/**
 * Where a library is sent when it opens a section that is not for it (a bookmarked
 * `/p/<slug>/workspace`): its own home, instead of a page of `409 project_is_library`. `null`
 * when the section is allowed, and for every other kind (a workspace opening `/library` is told
 * on that page).
 */
export function sectionRedirect(pathname: string, kind: ProjectKind): string | null {
  const section = sectionOf(pathname);
  if (kind !== 'library' || !section || sectionsOf(kind).includes(section)) return null;
  return `/p/${pathname.split('/').filter(Boolean)[1]}/${defaultSectionFor(kind)}`;
}

/** A page above the current one: its words and its address, what a page's back button shows. */
export interface BackTarget {
  label: string;
  href: string;
  /** The button always goes to `href`, never to the page before: for a page whose own tabs and
   *  viewer visits are in the history between it and the list. */
  exact?: boolean;
}

/** The pages outside a project a back button can name. */
const APP_BACK_LABELS = {
  '/': 'Home',
  '/projects': 'Projects',
  '/projects/combine': 'Combine projects',
  '/shared': 'Shared with me',
} as const;
export type AppBackPath = keyof typeof APP_BACK_LABELS;

/** Parents that are a view or a tab of a page, so their label is not a sidebar or nav entry's. */
const VIEW_BACK_LABELS: Readonly<Record<string, string>> = {
  '/library/places?view=tracks': 'Tracks',
  '/ingest?tab=import': 'Import dataset',
  '/workspace?view=clusters': 'Clusters',
};

/** Parents that are one object's page: named for what they are when the caller has no name. */
const DETAIL_BACK_LABELS: ReadonlyArray<readonly [RegExp, string]> = [
  [/^\/library\/tracks\/[^/]+$/, 'Track'],
  [/^\/library\/people\/[^/]+$/, 'Person'],
  [/^\/library\/exclusions\/[^/]+$/, 'Exclusion rule'],
];

/** The words of a back button that goes to `path`: for a button with no address of its own (a
 *  view inside a page), where `backTo` would build an address it does not need. */
export function backLabel(path: ProjectSubPath | AppBackPath): string {
  return path in APP_BACK_LABELS
    ? APP_BACK_LABELS[path as AppBackPath]
    : backLabelOf(path);
}

function backLabelOf(path: string): string {
  const view = VIEW_BACK_LABELS[path];
  if (view) return view;
  const bare = path.split(/[?#]/)[0]!;
  const detail = DETAIL_BACK_LABELS.find(([re]) => re.test(bare));
  if (detail) return detail[1];
  const entry = NAV_ENTRIES.find((e) => e.path === bare);
  if (entry) return entry.label;
  const parts = bare.split('/').filter(Boolean);
  const section = parts[0] && isSection(parts[0]) ? parts[0] : null;
  if (section && parts.length === 1) return sectionLabel(section);
  const sub = section ? SUBPAGE_LABELS[section]?.[parts[parts.length - 1]!] : undefined;
  if (sub) return sub;
  throw new Error(`backTo: no label is known for ${path}`);
}

/** What the photo viewer's back button calls the list it was opened from (`viewerBackKey` in
 *  `$lib/library/viewerContext` picks the row). */
const VIEWER_BACK_LABELS = {
  photos: 'Photos',
  search: 'Search results',
  album: 'Album',
  smart_album: 'Smart album',
  person: 'Person',
  keyword: 'Keyword',
  place: 'Place',
  event: 'Event',
  track: 'Track',
  colour: 'Color',
  vehicle: 'Vehicle',
  videos: 'Videos',
} as const;
export type ViewerBackKey = keyof typeof VIEWER_BACK_LABELS;

export function viewerBackLabel(key: ViewerBackKey): string {
  return VIEWER_BACK_LABELS[key];
}

/**
 * The target of a page's back button (`BackButton`, or `PageHeader`'s `back`): the page this one
 * hangs under. The words come from the navigation tables (the library sidebar's entries, the
 * section and sub-page labels), so a list is called the same on its own page and on every page
 * below it; a page never types them. `name` is the served name of the thing the target stands
 * for when that is what the button should say (a person's name, a project's name). A path inside
 * a project is built with `projectHref` for `slug` (the active project without one).
 */
export function backTo(
  path: ProjectSubPath | AppBackPath,
  options: { slug?: string; name?: string; exact?: boolean } = {},
): BackTarget {
  return {
    label: options.name ?? backLabel(path),
    href:
      path in APP_BACK_LABELS ? path : projectHref(path as ProjectSubPath, options.slug),
    ...(options.exact ? { exact: true } : {}),
  };
}
