/**
 * The shared active panel with the region-profile words: "off" for a null
 * active ref, the applied runtimes' PROFILE ref, Turn off only when
 * something is active and the resource has the route, behind a confirm
 * that names both states, and an extra action rendered in the header.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { createRawSnippet, flushSync, mount, unmount } from 'svelte';
import { formatInstant } from '$lib/format/date';
import { ConfigActive } from '$lib/config/configActive.svelte';
import { VLM_ACTIVE_COPY } from '$lib/vlm/vlmCopy';
import { PROFILE_ACTIVE_COPY } from '$lib/profiles/profileCopy';
import { profileActiveFixture } from '$lib/test/fixtures/regionProfiles';
import type { ActiveConfigResponse } from '$lib/types_config';
import ConfigActivePanel, { type ActivePanelCopy } from './ConfigActivePanel.svelte';

let target: HTMLDivElement;
let instance: Record<string, unknown> | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
  document.querySelectorAll('[role="dialog"]').forEach((d) => d.remove());
});

async function render(
  active: ActiveConfigResponse,
  opts: {
    deactivate?: boolean;
    ondeactivate?: () => Promise<boolean>;
    copy?: ActivePanelCopy;
  } = {},
) {
  const ctl = new ConfigActive({
    getActive: vi.fn().mockResolvedValue(active),
    activate: vi.fn(),
    rollback: vi.fn(),
  });
  await ctl.load();
  const ondeactivate = opts.ondeactivate ?? vi.fn().mockResolvedValue(true);
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(ConfigActivePanel, {
    target,
    props: {
      ctl,
      copy:
        opts.copy ??
        (opts.deactivate === false
          ? { ...PROFILE_ACTIVE_COPY, deactivate: undefined }
          : PROFILE_ACTIVE_COPY),
      onrollback: vi.fn().mockResolvedValue(true),
      ondeactivate,
      actions: createRawSnippet(() => ({
        render: () => '<button data-testid="extra-action">Impact</button>',
      })),
    },
  });
  flushSync();
  return { ctl, ondeactivate };
}

const q = (id: string) => document.querySelector(`[data-testid="${id}"]`);

describe('ConfigActivePanel names what is active by its served words', () => {
  it('shows the display name of the active, previous and applied refs, never the id', async () => {
    await render(
      profileActiveFixture({
        active: { name: 'generic_item_v1', revision: 2, display_name: 'Generic item v1' },
        previous: { name: 'env', revision: null, display_name: 'Built-in VLM' },
      }),
    );
    expect(q('active-ref')?.textContent).toBe('Generic item v1 r2');
    expect(target.textContent).toContain('Roll back to Built-in VLM');
    expect(target.textContent).not.toContain('generic_item_v1');
  });
});

describe('ConfigActivePanel (region-profile words)', () => {
  it('shows the active ref, the applied profile ref and the extra action', async () => {
    await render(profileActiveFixture());
    expect(target.querySelector('section')?.getAttribute('aria-label')).toBe(
      'Active region profile',
    );
    expect(q('active-ref')?.textContent).toBe('widget_tag r2');
    expect(q('active-applied')?.textContent).toContain('Profile');
    expect(q('active-applied')?.textContent).toContain('widget_tag r2');
    // The served worker host and when it applied (both blank before f14f4ddc).
    expect(q('active-applied')?.textContent).toContain('worker-1');
    expect(q('applied-at')?.textContent).toBe(formatInstant('2026-09-26T12:05:02+00:00'));
    expect(q('extra-action')).not.toBeNull();
  });

  it('nothing active reads as off, and there is nothing to turn off', async () => {
    await render(
      profileActiveFixture({ active: { name: null, revision: null }, previous: null }),
    );
    expect(q('active-ref')?.textContent).toBe('Region detection is off');
    expect(q('active-deactivate')).toBeNull();
  });

  it('a nameless active reads by the served source', async () => {
    const nameless = { name: null, revision: null };
    await render(
      profileActiveFixture({ active: nameless, previous: null, source: 'off' }),
    );
    expect(q('active-ref')?.textContent).toBe('Region detection is off');
    unmount(instance!);
    instance = undefined;
    target.remove();
    await render(
      profileActiveFixture({ active: nameless, previous: null, source: 'env' }),
    );
    expect(q('active-ref')?.textContent).toBe(
      'Region detection is off. Clone a template below to turn it on.',
    );
    expect(q('active-source')).toBeNull();
    unmount(instance!);
    instance = undefined;
    target.remove();
    await render(
      profileActiveFixture({ active: nameless, previous: null, source: 'stored' }),
    );
    expect(q('active-ref')?.textContent).toBe('Region detection is off');
    unmount(instance!);
    instance = undefined;
    target.remove();
    await render(
      profileActiveFixture({
        active: { name: 'env_tags', revision: null },
        previous: null,
        source: 'env',
      }),
    );
    expect(q('active-ref')?.textContent).toBe('env_tags');
  });

  it('a copy with no noneEnvText reads noneText for every source', async () => {
    await render(
      profileActiveFixture({
        active: { name: null, revision: null },
        previous: null,
        source: 'env',
      }),
      { copy: VLM_ACTIVE_COPY },
    );
    expect(q('active-ref')?.textContent).toBe('No VLM runs for this project');
  });

  it('an applied vlm ref: null is "not reported", a null name is "no VLM"', async () => {
    const base = profileActiveFixture();
    const row = base.applied[0]!;
    await render(
      profileActiveFixture({
        applied: [
          { ...row, process: 'detection_worker', vlm: null },
          { ...row, process: 'vlm_worker', vlm: { name: null, revision: null } },
          { ...row, process: 'other_worker', vlm: { name: 'local_vlm', revision: 3 } },
        ],
      }),
      { copy: VLM_ACTIVE_COPY },
    );
    const rows = [
      ...document.querySelectorAll('[data-testid="active-applied"] tbody tr'),
    ];
    const cell = (i: number) => rows[i]!.querySelectorAll('td')[2]!.textContent;
    expect(cell(0)).toBe('not reported');
    expect(cell(1)).toBe('no VLM');
    expect(cell(2)).toBe('local_vlm r3');
  });

  it('an env default with no activation doc is named, with its source', async () => {
    await render(
      profileActiveFixture({
        active: { name: 'widget_tag', revision: null },
        source: 'env',
        activated_at: null,
        previous: null,
      }),
    );
    expect(q('active-ref')?.textContent).toBe('widget_tag');
    expect(q('active-source')?.textContent).toBe('(default for this installation)');
  });

  it('no deactivate copy (a pack) means no Turn off', async () => {
    await render(profileActiveFixture(), { deactivate: false });
    expect(q('active-deactivate')).toBeNull();
  });

  it('Turn off opens a confirm naming both states; only the confirm runs it', async () => {
    const { ondeactivate } = await render(profileActiveFixture());
    (q('active-deactivate') as HTMLButtonElement).click();
    flushSync();
    const dialog = document.querySelector('[role="dialog"]')!;
    expect(dialog.getAttribute('aria-label')).toBe('Turn off region detection');
    expect(dialog.textContent).toContain('widget_tag r2');
    expect(dialog.textContent).toContain('Region detection is off');
    expect(ondeactivate).not.toHaveBeenCalled();
    [...dialog.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Turn off')!
      .click();
    await vi.waitFor(() => expect(ondeactivate).toHaveBeenCalledTimes(1));
    await vi.waitFor(() => expect(document.querySelector('[role="dialog"]')).toBeNull());
  });

  it('a refused Turn off keeps the dialog with the served message', async () => {
    let ctlRef: ConfigActive | null = null;
    const { ctl } = await render(profileActiveFixture(), {
      ondeactivate: vi.fn().mockImplementation(async () => {
        ctlRef!.actionError = 'Another operator changed it.';
        return false;
      }),
    });
    ctlRef = ctl;
    (q('active-deactivate') as HTMLButtonElement).click();
    flushSync();
    const dialog = document.querySelector('[role="dialog"]')!;
    [...dialog.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Turn off')!
      .click();
    await vi.waitFor(() =>
      expect(q('deactivate-error')?.textContent).toContain(
        'Another operator changed it.',
      ),
    );
  });

  describe('ConfigActivePanel applied runtimes', () => {
    it('lists two runtimes whose process+host concatenate to the same text', async () => {
      const base = profileActiveFixture();
      const row = base.applied[0]!;
      await render({
        ...base,
        applied: [
          { ...row, process: 'ab', host: 'c' },
          { ...row, process: 'a', host: 'bc' },
        ],
      });
      expect(target.querySelectorAll('[data-testid="applied-at"]').length).toBe(2);
    });
  });
});
