/**
 * Before Start, an Auto-label run that uses the AI model shows the server's count of what it would
 * send (`GET /pipeline/auto_label/plan`); a run without the AI model asks for nothing.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import AutoLabelPanel from './AutoLabelPanel.svelte';
import { getAutoLabelPlan, getAutoLabelStatus } from '$lib/api_autoLabel';

vi.mock('$lib/api_autoLabel', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_autoLabel')>('$lib/api_autoLabel');
  return { ...actual, getAutoLabelStatus: vi.fn(), getAutoLabelPlan: vi.fn() };
});

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | undefined;

beforeEach(() => {
  target = document.createElement('div');
  document.body.appendChild(target);
  vi.mocked(getAutoLabelStatus).mockResolvedValue({ status: 'idle', stage: '' } as never);
});

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  document.body.innerHTML = '';
  vi.restoreAllMocks();
});

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const button = (text: string) =>
  [...document.querySelectorAll('button')].find((b) => b.textContent?.trim() === text);

function open(useModel: boolean) {
  instance = mount(AutoLabelPanel, { target, props: {} });
  flushSync();
  if (useModel) {
    const box = [
      ...document.querySelectorAll<HTMLInputElement>('input[type=checkbox]'),
    ].find((b) => b.closest('label')?.textContent?.includes('Use the AI model'))!;
    box.checked = true;
    box.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
  }
  button('Auto-label now')!.click();
  flushSync();
}

describe('AutoLabelPanel plan', () => {
  it('shows the served count before Start', async () => {
    vi.mocked(getAutoLabelPlan).mockResolvedValue({
      scope: 'all',
      selected: 1513,
      cap: null,
      empty_reason: null,
    });
    open(true);
    await vi.waitFor(() => expect(q('auto-label-plan')).not.toBeNull());
    expect(q('auto-label-plan')!.textContent).toContain('1,513 objects will be sent');
  });

  it('says why when nothing would be sent', async () => {
    vi.mocked(getAutoLabelPlan).mockResolvedValue({
      scope: 'all',
      selected: 0,
      cap: null,
      empty_reason: 'no unvalidated items in scope',
    });
    open(true);
    await vi.waitFor(() => expect(q('auto-label-plan')).not.toBeNull());
    expect(q('auto-label-plan')!.textContent).toContain('no unvalidated items in scope');
  });

  it('asks for no count when the run does not use the AI model', () => {
    open(false);
    expect(getAutoLabelPlan).not.toHaveBeenCalled();
    expect(q('auto-label-plan')).toBeNull();
  });
});
