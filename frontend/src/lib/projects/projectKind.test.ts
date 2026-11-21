import { describe, expect, it } from 'vitest';
import { kindOf } from '$lib/projects/projectKind';
import { testProject } from '$lib/test/fixtures/projects';

describe('kindOf', () => {
  it('is library only when the served summary says so', () => {
    expect(kindOf({ ...testProject({ slug: 'photos' }), kind: 'library' })).toBe(
      'library',
    );
    expect(kindOf(testProject({ slug: 'alpha' }))).toBe('workspace');
    expect(kindOf({ ...testProject({ slug: 'odd' }), kind: 'folder' })).toBe('workspace');
    expect(kindOf(null)).toBe('workspace');
  });
});
