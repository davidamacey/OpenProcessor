/**
 * The maintenance screen is mounted once, in the root layout, so it covers every route; the
 * layout keeps every child it rendered before.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const layout = readFileSync(
  path.join(path.dirname(fileURLToPath(import.meta.url)), '+layout.svelte'),
  'utf-8',
);

describe('the root layout', () => {
  it('mounts the maintenance screen once, outside the project-list error branch', () => {
    expect(layout).toContain(
      "import MaintenanceScreen from '$lib/components/backup/MaintenanceScreen.svelte';",
    );
    expect(layout.match(/<MaintenanceScreen \/>/g)).toHaveLength(1);
    expect(layout.slice(layout.lastIndexOf('{/if}'))).toContain('<MaintenanceScreen />');
  });

  it('keeps the page, the new-version notice and the toasts', () => {
    expect(layout).toContain('{@render children?.()}');
    expect(layout).toContain('data-testid="new-version-banner"');
    expect(layout).toContain('<Toast />');
    expect(layout).toContain('data-testid="projects-blocking-error"');
  });
});
