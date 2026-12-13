import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';

vi.mock('$lib/api_libraryCameras', () => ({
  getCameras: vi.fn(),
  putCameraClock: vi.fn(),
  postClockFromPair: vi.fn(),
}));
vi.mock('$lib/api_library', () => ({ undoLibraryOperation: vi.fn() }));
import { getCameras, putCameraClock } from '$lib/api_libraryCameras';
import CameraClocksPanel from './CameraClocksPanel.svelte';

const camera = (over: Record<string, unknown> = {}) => ({
  camera_id: '0b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa',
  name: 'Canon EOS R5 (serial ending 4821)',
  serial_suffix: '4821',
  segments: [],
  revision: 0,
  ...over,
});

async function settle(): Promise<void> {
  for (let i = 0; i < 5; i++) {
    await Promise.resolve();
    flushSync();
  }
}

afterEach(() => {
  vi.mocked(getCameras).mockReset();
  vi.mocked(putCameraClock).mockReset();
});

describe('CameraClocksPanel', () => {
  it('lists the served cameras and the served words of their clocks', async () => {
    vi.mocked(getCameras).mockResolvedValue({
      cameras: [
        camera(),
        camera({
          camera_id: '1b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa',
          name: 'iPhone 15',
          segments: [
            {
              raw_from: null,
              raw_to: null,
              offset_seconds: 192,
              words: 'All photos, 3 min 12 s later',
            },
          ],
          revision: 4,
        }),
      ],
      next_cursor: null,
    } as never);
    const el = mountUi(CameraClocksPanel);
    await settle();
    expect(el.querySelectorAll('[data-testid="camera-clock-row"]').length).toBe(2);
    expect(el.textContent).toContain('Canon EOS R5 (serial ending 4821)');
    expect(el.textContent).toContain('All photos, 3 min 12 s later');
  });

  it('says there are no cameras when the library names none', async () => {
    vi.mocked(getCameras).mockResolvedValue({ cameras: [], next_cursor: null } as never);
    const el = mountUi(CameraClocksPanel);
    await settle();
    expect(el.textContent).toContain('No cameras yet');
  });

  it('previews a clock with a dry run naming the camera revision, and Apply stays off until then', async () => {
    vi.mocked(getCameras).mockResolvedValue({
      cameras: [camera({ revision: 9 })],
      next_cursor: null,
    } as never);
    vi.mocked(putCameraClock).mockResolvedValue({
      dry_run: true,
      camera: camera(),
      n_photos: 12,
      own_time_photos: 1,
      reach:
        '12 photos of this camera; 1 keeps a time you set yourself and does not move.',
      sentence: 'Set the clock of Canon EOS R5 1 min later',
      op_id: null,
      job_id: null,
    } as never);
    const el = mountUi(CameraClocksPanel);
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="camera-clock-edit"]')!.click();
    flushSync();
    const apply = el.querySelector<HTMLButtonElement>(
      '[data-testid="camera-clock-apply"]',
    )!;
    expect(apply.disabled).toBe(true);
    const minutes = el.querySelectorAll<HTMLInputElement>(
      '[data-testid="camera-clock-editor"] input',
    )[1];
    minutes.value = '1';
    minutes.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    el.querySelector<HTMLFormElement>(
      '[data-testid="camera-clock-editor"]',
    )!.requestSubmit();
    await settle();
    expect(putCameraClock).toHaveBeenCalledWith('0b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa', {
      segments: [{ raw_from: null, raw_to: null, offset_seconds: 60 }],
      expected_revision: 9,
      dry_run: true,
    });
    expect(el.querySelector('[data-testid="camera-clock-reach"]')!.textContent).toContain(
      '1 keeps a time you set yourself',
    );
    expect(
      el.querySelector<HTMLButtonElement>('[data-testid="camera-clock-apply"]')!.disabled,
    ).toBe(false);
  });
});
