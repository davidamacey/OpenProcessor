import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import UseRecentCrop from './UseRecentCrop.svelte';

const getCrops = vi.fn();
vi.mock('$lib/api_cropRead', () => ({ getCrops: (...a: unknown[]) => getCrops(...a) }));

let target: HTMLDivElement;
let instance: Record<string, unknown> | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
  getCrops.mockReset();
});

function render(count: number, onpick: (ids: string[]) => void) {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(UseRecentCrop, { target, props: { count, onpick } });
  flushSync();
}

const click = async () => {
  (target.querySelector('[data-testid="use-recent-crop"]') as HTMLButtonElement).click();
  await vi.waitFor(() => expect(getCrops).toHaveBeenCalled());
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

describe('UseRecentCrop', () => {
  it('hands the served ids of the first crops to the panel', async () => {
    getCrops.mockResolvedValue({ items: [{ id: 'c_1' }, { id: 'c_2' }] });
    const onpick = vi.fn();
    render(2, onpick);
    await click();
    expect(getCrops).toHaveBeenCalledWith({ limit: 2 });
    expect(onpick).toHaveBeenCalledWith(['c_1', 'c_2']);
  });

  it('says so when the project has no crops, and picks nothing', async () => {
    getCrops.mockResolvedValue({ items: [] });
    const onpick = vi.fn();
    render(1, onpick);
    await click();
    expect(onpick).not.toHaveBeenCalled();
    expect(
      target.querySelector('[data-testid="use-recent-crop-error"]')?.textContent,
    ).toBe('This project has no crops yet.');
  });
});
