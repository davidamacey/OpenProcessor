import { describe, expect, it } from 'vitest';
import { aboutSummary } from './api_about';
import type { AboutInfo } from '$contracts/ts/libraryWire';

const info: AboutInfo = {
  product: 'OpenProcessor',
  release_version: '0.7.0',
  commit: null,
  build_date: null,
  api_version: 'v1',
  license_id: 'AGPL-3.0-or-later',
  license_name: 'x',
  copyright: 'x',
  source_url: 'https://example.test/source',
  docs_url: 'x',
  license_path: '/a',
  notices_path: '/b',
  features: [{ key: 'faces', label: 'Face recognition', on: true }],
};

describe('aboutSummary', () => {
  it('is plain text built from the served facts, and says what was not recorded', () => {
    expect(aboutSummary(info, 'Cropwright')).toBe(
      [
        'OpenProcessor 0.7.0',
        'Web app: Cropwright',
        'Commit: not recorded',
        'Built: not recorded',
        'API version: v1',
        'License: AGPL-3.0-or-later',
        'Source: https://example.test/source',
        'Face recognition: on',
      ].join('\n'),
    );
  });
});
