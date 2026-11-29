/**
 * The files of a photo in the info panel: the photo's own file and every member of its bundle
 * each show the served kind and size and a link that downloads the file as stored.
 */
import { describe, expect, it } from 'vitest';

import FileFacts from '$components/library/bundles/FileFacts.svelte';
import MemberFiles from '$components/library/bundles/MemberFiles.svelte';
import { mountUi } from '$lib/test/mountUi';

describe('FileFacts', () => {
  it('shows the kind, the size and a download link', () => {
    const host = mountUi(FileFacts, {
      format: 'CR2',
      sizeBytes: 25_000_000,
      href: '/curation/projects/p/library/photos/a/files/raw',
      name: 'IMG_1.CR2',
    });
    expect(host.textContent).toContain('CR2 · 25.0 MB');
    const link = host.querySelector('[data-testid=file-download]');
    expect(link?.getAttribute('href')).toBe(
      '/curation/projects/p/library/photos/a/files/raw',
    );
    expect(link?.getAttribute('download')).toBe('IMG_1.CR2');
    expect(link?.getAttribute('aria-label')).toBe('Download IMG_1.CR2');
  });

  it('says File when the name has no kind', () => {
    const host = mountUi(FileFacts, {
      format: '',
      sizeBytes: 0,
      href: '/x',
      name: 'noext',
    });
    expect(host.textContent).toContain('File · 0 B');
  });
});

describe('MemberFiles', () => {
  it('lists every file of the bundle with its name, kind, size and download', () => {
    const photo = {
      files: [
        {
          role: 'raw',
          display_name: 'IMG_1.CR2',
          size_bytes: 25_000_000,
          format: 'CR2',
          path: '/f/raw',
        },
        {
          role: 'edited',
          display_name: 'IMG_E1.JPG',
          size_bytes: 2048,
          format: 'JPEG',
          path: '/f/edited',
        },
      ],
    };
    const host = mountUi(MemberFiles, { photo });
    const rows = [...host.querySelectorAll('[data-testid=member-files] li')];
    expect(rows.map((r) => r.getAttribute('data-role'))).toEqual(['raw', 'edited']);
    expect(rows[0].textContent).toContain('IMG_1.CR2');
    expect(rows[0].textContent).toContain('CR2 · 25.0 MB');
    expect(rows[1].textContent).toContain('JPEG · 2.0 KB');
    expect(
      rows.map((r) =>
        r.querySelector('[data-testid=file-download]')?.getAttribute('href'),
      ),
    ).toEqual(['/f/raw', '/f/edited']);
  });
});
