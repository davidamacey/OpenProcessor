import { describe, expect, it } from 'vitest';
import { pageFor, pageRedirect, panelFor, type ProjectPanel } from './projectPanels';

describe('the panels of a library', () => {
  const panels: ProjectPanel[] = [
    'pack-test',
    'profile-test',
    'open-vocab-test',
    'dataset-import',
    'clustering',
    'dashboard',
    'ingest-internals',
  ];

  it('has none of the panels whose routes read stored photos or crops', () => {
    for (const panel of panels) {
      expect(panelFor('workspace', panel)).toBe(true);
      expect(panelFor('library', panel)).toBe(false);
    }
  });
});

describe('the pages of a library', () => {
  it('lacks the scores and the dataset import job pages', () => {
    expect(pageFor('library', '/settings/scores')).toBe(false);
    expect(pageFor('library', '/ingest/imports/imp_1')).toBe(false);
    expect(pageFor('workspace', '/settings/scores')).toBe(true);
  });

  it('lacks the Features page: every reader of its switches is a project of crops', () => {
    expect(pageFor('library', '/settings/features')).toBe(false);
    expect(pageFor('workspace', '/settings/features')).toBe(true);
    expect(pageRedirect('/p/lib/settings/features', 'library')).toBe('/p/lib/settings');
  });

  it('keeps the other settings and ingest pages', () => {
    expect(pageFor('library', '/settings')).toBe(true);
    expect(pageFor('library', '/settings/keyboard')).toBe(true);
    expect(pageFor('library', '/settings/scoresheet')).toBe(true);
    expect(pageFor('library', '/ingest')).toBe(true);
  });

  it('sends a library that opens one to the page that has its place', () => {
    expect(pageRedirect('/p/lib/settings/scores', 'library')).toBe('/p/lib/settings');
    expect(pageRedirect('/p/lib/ingest/imports/imp_1', 'library')).toBe('/p/lib/ingest');
  });

  it('sends a library that asks for the import tab to the upload tab', () => {
    expect(pageRedirect('/p/lib/ingest', 'library', '?tab=import')).toBe('/p/lib/ingest');
    expect(pageRedirect('/p/lib/ingest', 'library', '?tab=sources')).toBeNull();
    expect(pageRedirect('/p/lib/ingest', 'library')).toBeNull();
    expect(pageRedirect('/p/ws/ingest', 'workspace', '?tab=import')).toBeNull();
  });

  it('sends no one else', () => {
    expect(pageRedirect('/p/ws/settings/scores', 'workspace')).toBeNull();
    expect(pageRedirect('/p/lib/settings/keyboard', 'library')).toBeNull();
    expect(pageRedirect('/p/lib/library', 'library')).toBeNull();
    expect(pageRedirect('/projects', 'library')).toBeNull();
  });
});
