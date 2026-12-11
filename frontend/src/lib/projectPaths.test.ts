/**
 * The one place in-app URLs are built (owner decision: the active
 * project lives in the URL path only, `/p/<slug>/...`).
 */
import { afterEach, describe, expect, it } from 'vitest';
import { API_PREFIX, ProjectNotSelectedError } from '$lib/api';
import {
  backLabel,
  backTo,
  defaultSectionFor,
  legacyRedirectTarget,
  sectionRedirect,
  sectionsOf,
  navGroupsFor,
  PRIMARY_NAV,
  breadcrumbOf,
  navGroupOf,
  projectHref,
  sectionLabel,
  similarHref,
  sectionOf,
  switchProjectHref,
} from '$lib/projectPaths';
import { projectsStore } from '$stores/projects.svelte';
import { testProject } from '$lib/test/fixtures/projects';

const DEFAULT = testProject({ slug: 'default', prefix: API_PREFIX, is_default: true });

afterEach(() => {
  projectsStore.current = DEFAULT;
});

describe('projectHref', () => {
  it('builds on the active project', () => {
    projectsStore.current = testProject({ slug: 'alpha' });
    expect(projectHref('/classes?x=1')).toBe('/p/alpha/classes?x=1');
    expect(projectHref('/workspace?view=clusters')).toBe(
      '/p/alpha/workspace?view=clusters',
    );
  });

  it('uses an explicit slug over the active one, URL-encoded', () => {
    expect(projectHref('/dashboard', 'beta')).toBe('/p/beta/dashboard');
    expect(projectHref('/dashboard', 'a b')).toBe('/p/a%20b/dashboard');
  });

  it('fails closed with no active project', () => {
    projectsStore.current = null;
    expect(() => projectHref('/classes')).toThrow(ProjectNotSelectedError);
  });
});

describe('switchProjectHref', () => {
  const url = (s: string) => new URL(s, 'http://x');

  it('keeps the section and ordinary query params', () => {
    expect(switchProjectHref(url('/p/alpha/workspace?view=detections'), 'beta')).toBe(
      '/p/beta/workspace?view=detections',
    );
  });

  it("drops ids that don't carry across projects", () => {
    expect(
      switchProjectHref(url('/p/alpha/workspace?view=review&crop_id=c1&sort=x'), 'beta'),
    ).toBe('/p/beta/workspace?view=review&sort=x');
    expect(
      switchProjectHref(url('/p/alpha/workspace?view=clusters&class=7'), 'beta'),
    ).toBe('/p/beta/workspace?view=clusters');
    expect(
      switchProjectHref(
        url(
          '/p/alpha/workspace?view=review&queue=to_label&focus=item:c1&scope=cluster:u1',
        ),
        'beta',
      ),
    ).toBe('/p/beta/workspace?view=review&queue=to_label');
  });

  it('lands on the default section outside a project', () => {
    expect(switchProjectHref(url('/projects'), 'beta')).toBe('/p/beta/dashboard');
    expect(switchProjectHref(url('/p/alpha'), 'beta')).toBe('/p/beta/dashboard');
  });
});

describe('legacyRedirectTarget', () => {
  it('sends / to the default section, query kept', () => {
    expect(legacyRedirectTarget('/', '', 'default')).toBe('/p/default/dashboard');
    expect(legacyRedirectTarget('/', '?x=1', 'd')).toBe('/p/d/dashboard?x=1');
  });

  it('moves a bare section path under the default project, query kept', () => {
    expect(legacyRedirectTarget('/classes', '?x=1&crop_id=c1', 'default')).toBe(
      '/p/default/classes?x=1&crop_id=c1',
    );
    expect(legacyRedirectTarget('/workspace', '?view=clusters', 'default')).toBe(
      '/p/default/workspace?view=clusters',
    );
  });

  it('answers null for anything that is not a project section', () => {
    expect(legacyRedirectTarget('/nope', '', 'default')).toBeNull();
    expect(legacyRedirectTarget('/p', '', 'default')).toBeNull();
  });
});

describe('sectionOf', () => {
  it('reads the section under /p/<slug>/', () => {
    expect(sectionOf('/p/alpha/workspace')).toBe('workspace');
    expect(sectionOf('/p/alpha')).toBeNull();
    expect(sectionOf('/workspace')).toBeNull();
    expect(sectionOf('/p/alpha/unknown')).toBeNull();
  });
});

describe('similarHref', () => {
  it('encodes the crop id into the workspace query', () => {
    expect(similarHref('a/b c', 'alpha')).toBe(
      '/p/alpha/workspace?view=clusters&similar_to=a%2Fb%20c',
    );
  });
});

describe('the primary navigation', () => {
  it('lists each section once, in the order the header shows them, with a label', () => {
    const sections = PRIMARY_NAV.map((n) => n.section);
    expect(new Set(sections).size).toBe(sections.length);
    expect(sections).toEqual([
      'dashboard',
      'ingest',
      'classes',
      'identity_text',
      'workspace',
      'quality',
      'export',
      'train',
      'bakeoff',
      'models',
      'settings',
    ]);
    expect(PRIMARY_NAV.every((n) => n.label.length > 0)).toBe(true);
  });

  it('gives the breadcrumb the label of the nav link, and the id for a section with no link', () => {
    expect(sectionLabel('bakeoff')).toBe('Bake-off');
    expect(sectionLabel('quality')).toBe('Data quality');
    expect(sectionLabel('images')).toBe('Images');
  });

  it('groups the links in the order of the loop, hidden sections in no menu', () => {
    const NAV_GROUPS = navGroupsFor('workspace');
    expect(NAV_GROUPS.map((g) => [g.id, g.sections.map((s) => s.section)])).toEqual([
      ['home', ['dashboard']],
      ['data', ['ingest', 'classes', 'identity_text']],
      ['work', ['workspace']],
      ['quality', ['quality']],
      ['model', ['export', 'train', 'bakeoff', 'models']],
      ['settings', ['settings']],
    ]);
    expect(navGroupOf('images')).toBe('data');
    expect(NAV_GROUPS.flatMap((g) => g.sections).map((s) => s.section)).toEqual(
      PRIMARY_NAV.map((n) => n.section),
    );
  });
});

describe('the nav of a deployment that leaves a feature off', () => {
  it('has no entry for a section in `off`, and the other entries stay', () => {
    const sections = navGroupsFor('workspace', new Set(['train'])).flatMap((g) =>
      g.sections.map((s) => s.section),
    );
    expect(sections).not.toContain('train');
    expect(sections).toContain('bakeoff');
    expect(sections).toContain('export');
  });
});

describe('the nav of a library', () => {
  it('puts the Library group first, and only on a project the server marks a library', () => {
    expect(navGroupsFor('library')[0]!.id).toBe('library');
    expect(navGroupsFor('library')[0]!.sections).toEqual([
      { section: 'library', label: 'Library' },
    ]);
    expect(navGroupsFor('workspace').some((g) => g.id === 'library')).toBe(false);
    expect(sectionOf('/p/alpha/library/albums')).toBe('library');
  });

  it('shows only the sections whose pages call routes a library may use', () => {
    expect(
      navGroupsFor('library').map((g) => [g.id, g.sections.map((s) => s.section)]),
    ).toEqual([
      ['library', ['library']],
      ['data', ['ingest']],
      ['model', ['models']],
      ['settings', ['settings']],
    ]);
  });

  it('decides each section by the project kind, in the one table', () => {
    expect(sectionsOf('library')).toEqual(['library', 'ingest', 'models', 'settings']);
    expect(sectionsOf('workspace')).toEqual([
      'dashboard',
      'ingest',
      'classes',
      'images',
      'identity_text',
      'workspace',
      'quality',
      'export',
      'train',
      'bakeoff',
      'models',
      'settings',
    ]);
  });

  it('lands a library on its own home and a workspace on the dashboard', () => {
    expect(defaultSectionFor('library')).toBe('library');
    expect(defaultSectionFor('workspace')).toBe('dashboard');
  });

  it('sends a library asking for a workspace-only section home, and no one else', () => {
    expect(sectionRedirect('/p/lib/workspace', 'library')).toBe('/p/lib/library');
    expect(sectionRedirect('/p/lib/dashboard', 'library')).toBe('/p/lib/library');
    expect(sectionRedirect('/p/lib/images/abc', 'library')).toBe('/p/lib/library');
    expect(sectionRedirect('/p/lib/settings/models', 'library')).toBeNull();
    expect(sectionRedirect('/p/lib/library/albums', 'library')).toBeNull();
    expect(sectionRedirect('/p/lib/ingest', 'library')).toBeNull();
    expect(sectionRedirect('/p/ws/workspace', 'workspace')).toBeNull();
    expect(sectionRedirect('/p/ws/library', 'workspace')).toBeNull();
    expect(sectionRedirect('/projects', 'library')).toBeNull();
  });
});

describe('Text on objects', () => {
  it('is a Data page of a workspace project and on no library nav', () => {
    expect(
      navGroupsFor('workspace').find((g) => g.id === 'data')!.sections,
    ).toContainEqual({
      section: 'identity_text',
      label: 'Text on objects',
    });
    expect(
      navGroupsFor('library').flatMap((g) => g.sections.map((s) => s.section)),
    ).not.toContain('identity_text');
    expect(sectionOf('/p/alpha/identity_text/search')).toBe('identity_text');
    expect(projectHref('/identity_text/privacy', 'alpha')).toBe(
      '/p/alpha/identity_text/privacy',
    );
  });
});

describe('breadcrumbOf', () => {
  const trail = (path: string, name?: string) =>
    breadcrumbOf(path, 'alpha', name).map((c) => [c.label, c.href ?? null]);

  it('has no trail on a section or a tab page: the nav and the tab strip mark them', () => {
    expect(trail('/p/alpha/dashboard')).toEqual([]);
    expect(trail('/p/alpha/quality')).toEqual([]);
    expect(trail('/p/alpha/quality/audit')).toEqual([]);
    expect(trail('/p/alpha/settings')).toEqual([]);
    expect(trail('/p/alpha/settings/prompt-packs')).toEqual([]);
    expect(trail('/p/alpha/classes')).toEqual([]);
    expect(trail('/p/alpha/export')).toEqual([]);
    expect(trail('/projects')).toEqual([]);
  });

  it('shows the trail of the import job page, back to the Import tab', () => {
    expect(trail('/p/alpha/ingest/imports/imp_1', 'COCO val')).toEqual([
      ['Data', null],
      ['Ingest', '/p/alpha/ingest?tab=import'],
      ['COCO val', null],
    ]);
  });

  it('links the middle crumb of an ingest profile to the Ingest policy page, which lists the profiles', () => {
    expect(trail('/p/alpha/settings/ingest-profiles/yolo-large', 'yolo-large')).toEqual([
      ['Settings', '/p/alpha/settings'],
      ['Ingest policy', '/p/alpha/settings/ingest-policy'],
      ['yolo-large', null],
    ]);
  });

  it('names the VLM pages in words and leaves out a path segment that has no page', () => {
    expect(trail('/p/alpha/settings/models/new-endpoint')).toEqual([
      ['Settings', '/p/alpha/settings'],
      ['Models and VLM', '/p/alpha/settings/models'],
      ['New endpoint', null],
    ]);
    expect(trail('/p/alpha/settings/models/vlm/env', 'Built-in VLM')).toEqual([
      ['Settings', '/p/alpha/settings'],
      ['Models and VLM', '/p/alpha/settings/models'],
      ['Built-in VLM', null],
    ]);
    expect(trail('/p/alpha/settings/presets/cluster-profiles')).toEqual([
      ['Settings', '/p/alpha/settings'],
      ['Cluster profiles', null],
    ]);
  });

  it('uses the served name of an object, falling back to the segment', () => {
    expect(trail('/p/alpha/images/img_1', 'street.jpg')).toEqual([
      ['Data', null],
      ['Images', '/p/alpha/images'],
      ['street.jpg', null],
    ]);
    expect(trail('/p/alpha/images/img_1')[2]).toEqual(['img_1', null]);
    expect(trail('/p/alpha/settings/prompt-packs/my%20pack')).toEqual([
      ['Settings', '/p/alpha/settings'],
      ['Prompt packs', '/p/alpha/settings/prompt-packs'],
      ['my pack', null],
    ]);
  });
});

describe('backTo', () => {
  it('names a library list as its sidebar entry does, and builds its address in the active project', () => {
    projectsStore.current = testProject({ slug: 'alpha' });
    expect(backTo('/library/albums')).toEqual({
      label: 'Albums',
      href: '/p/alpha/library/albums',
    });
    expect(backTo('/library/people').label).toBe('People');
    expect(backTo('/library/events').label).toBe('Events and trips');
    expect(backTo('/library/prints').label).toBe('Prints and books');
  });

  it('names a view or a tab of a page, a sub-page and a section from the one table', () => {
    projectsStore.current = testProject({ slug: 'alpha' });
    expect(backTo('/library/places?view=tracks')).toEqual({
      label: 'Tracks',
      href: '/p/alpha/library/places?view=tracks',
    });
    expect(backTo('/ingest?tab=import').label).toBe('Import dataset');
    expect(backTo('/settings').label).toBe('Settings');
    expect(backTo('/settings/models').label).toBe('Models and VLM');
    expect(backTo('/settings/processing').label).toBe('Processing');
    expect(backTo('/settings/region-profiles').label).toBe('Region profiles');
    expect(backTo('/identity_text').label).toBe('Text on objects');
  });

  it('names the page of one object, and lets the caller say a served name', () => {
    projectsStore.current = testProject({ slug: 'alpha' });
    expect(backTo('/library/tracks/t1').label).toBe('Track');
    expect(backTo('/library/people/p1', { name: 'Maria' }).label).toBe('Maria');
    expect(backTo('/dashboard', { slug: 'beta', name: 'Beta' })).toEqual({
      label: 'Beta',
      href: '/p/beta/dashboard',
    });
  });

  it('names a page outside a project and leaves its address as it is', () => {
    expect(backTo('/')).toEqual({ label: 'Home', href: '/' });
    expect(backTo('/projects/combine')).toEqual({
      label: 'Combine projects',
      href: '/projects/combine',
    });
    expect(backTo('/shared').label).toBe('Shared with me');
  });

  it('refuses a path no table names rather than showing a made-up word', () => {
    expect(() => backLabel('/library/nowhere' as `/library${string}`)).toThrow(
      /no label/,
    );
  });

  it('backLabel needs no active project', () => {
    projectsStore.current = null;
    expect(backLabel('/workspace?view=clusters')).toBe('Clusters');
  });
});
