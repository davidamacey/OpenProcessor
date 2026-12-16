import { describe, expect, it } from 'vitest';
import {
  SETTINGS_SECTIONS,
  sectionOfPath,
  searchSections,
  sectionsFor,
} from './settingsNav';

describe('settingsNav for a library', () => {
  it('leaves out the section whose page reads photos through a refused route', () => {
    expect(sectionsFor('workspace').map((s) => s.id)).toContain('scores');
    expect(sectionsFor('library').map((s) => s.id)).not.toContain('scores');
    expect(sectionsFor('library').map((s) => s.id)).not.toContain('features');
    expect(sectionsFor('workspace').map((s) => s.id)).toContain('features');
    expect(sectionsFor('library').map((s) => s.id)).toContain('general');
  });
});

describe('settingsNav', () => {
  it('lists every section once with a unique id and path', () => {
    const ids = SETTINGS_SECTIONS.map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(new Set(SETTINGS_SECTIONS.map((s) => s.path)).size).toBe(ids.length);
  });

  it('covers the sections the owner named, in their groups', () => {
    const by = (g: string) =>
      SETTINGS_SECTIONS.filter((s) => s.group === g).map((s) => s.label);
    expect(by('project')).toEqual([
      'Processing',
      'Features',
      'Ingest policy',
      'Open vocabulary',
      'Embedding spaces',
      'Cluster profiles',
      'Assist-loop presets',
      'Near-duplicate profiles',
    ]);
    expect(by('labelling')).toEqual([
      'Prompt packs',
      'Region profiles',
      'Models and VLM',
      'Curation scores',
    ]);
    expect(by('deployment')).toEqual(['General', 'Serving profiles', 'System status']);
    expect(by('personal')).toEqual(['Keyboard shortcuts']);
  });

  it('System status is in every kind of project: a library needs to see why it is offline too', () => {
    expect(sectionsFor('library').map((s) => s.id)).toContain('system');
    expect(sectionsFor('workspace').map((s) => s.id)).toContain('system');
    expect(SETTINGS_SECTIONS.find((s) => s.id === 'system')!.needs).toBeUndefined();
  });

  it('Keyboard shortcuts is a client preference and never needs a served feature', () => {
    expect(SETTINGS_SECTIONS.find((s) => s.id === 'keyboard')!.needs).toBeUndefined();
  });

  it('a sub-page belongs to its section, the longest path wins', () => {
    expect(sectionOfPath('/p/x/settings')?.id).toBe('general');
    expect(sectionOfPath('/p/x/settings/models/vlm/a')?.id).toBe('models');
    expect(sectionOfPath('/p/x/settings/presets/cluster-profiles/p1')?.id).toBe(
      'cluster-profiles',
    );
    expect(sectionOfPath('/p/x/dashboard')).toBeNull();
  });

  it('the ingest profile editor belongs to Ingest policy, not General', () => {
    expect(sectionOfPath('/p/x/settings/ingest-profiles/yolo-large')?.id).toBe(
      'ingest-policy',
    );
  });

  it('Processing is a project section a library has too', () => {
    expect(sectionsFor('library').map((s) => s.id)).toContain('processing');
    expect(sectionsFor('workspace').map((s) => s.id)).toContain('processing');
    expect(sectionOfPath('/p/x/settings/processing')?.id).toBe('processing');
  });

  it('search matches every term over the label, keywords and scope', () => {
    expect(searchSections(SETTINGS_SECTIONS, 'hotkeys').map((s) => s.id)).toEqual([
      'keyboard',
    ]);
    expect(
      searchSections(SETTINGS_SECTIONS, 'all projects serving').map((s) => s.id),
    ).toEqual(['serving-profiles']);
    expect(searchSections(SETTINGS_SECTIONS, '')).toHaveLength(SETTINGS_SECTIONS.length);
    expect(searchSections(SETTINGS_SECTIONS, 'zzzz')).toEqual([]);
  });
});
