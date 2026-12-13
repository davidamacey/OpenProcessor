/**
 * The Phones page's list follows the server: a `library.changed` frame and a slow poll read the
 * first page again (a phone's counts, last seen and last error change while the page is open),
 * with the rows already on screen kept if the read fails.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { PhoneDevice, PhoneDevices } from '$contracts/ts/libraryWire';
import { announceLibraryChanged } from '$lib/library/libraryChanges';
import type { CurationEvent, CurationEventSubscribeOptions } from '$lib/sse';
import { PhoneDevicesController } from './phoneDevices.svelte';

/** A fake stream: `send` plays a frame to the controller as the server would. */
function fakeStream() {
  let opts: CurationEventSubscribeOptions | null = null;
  const close = vi.fn();
  const subscribe = (o: CurationEventSubscribeOptions) => {
    opts = o;
    return { close };
  };
  const send = (type: string, payload: Record<string, unknown>) =>
    opts!.onEvent({ type, ...payload } as unknown as CurationEvent);
  return { subscribe, send, close, options: () => opts };
}

const device = (id: string, over: Partial<PhoneDevice> = {}): PhoneDevice => ({
  device_id: id,
  name: `Phone ${id}`,
  platform: 'ios',
  os_version: '18.2',
  app_version: '1.0.0',
  created_at: '2026-11-01T08:00:00Z',
  last_seen_at: '2026-11-30T21:40:12Z',
  last_backup_at: null,
  backed_up: 0,
  waiting: 0,
  failed: 0,
  processing: 0,
  processing_note: null,
  not_stored: 0,
  not_stored_note: null,
  last_error: null,
  settings: {},
  state: 'waiting',
  state_label: 'Waiting',
  in_flight: 0,
  pass_total: 0,
  pass_state: 'idle',
  pass_started_at: null,
  ...over,
});
const answer = (list: PhoneDevice[], next: string | null = null): PhoneDevices => ({
  devices: list,
  next_cursor: next,
  total: list.length,
  total_capped: false,
  total_unknown: false,
  feed_lag_s: 0,
  feed_sentence: null,
  words: { forget_body: '', connect_help: '', connect_copy_help: '' },
});

let visibility: DocumentVisibilityState = 'visible';
beforeEach(() => {
  vi.useFakeTimers();
  visibility = 'visible';
  vi.spyOn(document, 'visibilityState', 'get').mockImplementation(() => visibility);
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe('PhoneDevicesController', () => {
  it('shows new counts and the new last error when the library changes', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce(answer([device('a', { waiting: 28 })]))
      .mockResolvedValueOnce(
        answer([device('a', { waiting: 13, failed: 2, last_error: 'Server said no' })]),
      );
    const ctrl = new PhoneDevicesController({ read, subscribe: fakeStream().subscribe });
    await ctrl.load();
    const stop = ctrl.start();
    expect(ctrl.devices[0]!.waiting).toBe(28);

    announceLibraryChanged();
    await vi.advanceTimersByTimeAsync(2_000);

    expect(ctrl.devices[0]).toMatchObject({
      waiting: 13,
      failed: 2,
      last_error: 'Server said no',
    });
    stop();
  });

  it('reads again on its own while the page is open and visible, not while hidden', async () => {
    const read = vi.fn().mockResolvedValue(answer([device('a')]));
    const ctrl = new PhoneDevicesController({
      read,
      pollMs: 10_000,
      subscribe: fakeStream().subscribe,
    });
    await ctrl.load();
    const stop = ctrl.start();
    read.mockClear();

    await vi.advanceTimersByTimeAsync(10_000);
    expect(read).toHaveBeenCalledTimes(1);

    visibility = 'hidden';
    await vi.advanceTimersByTimeAsync(30_000);
    expect(read).toHaveBeenCalledTimes(1);
    stop();
    visibility = 'visible';
    await vi.advanceTimersByTimeAsync(30_000);
    expect(read).toHaveBeenCalledTimes(1);
  });

  it('keeps the phones on screen and says why when a refresh fails', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce(answer([device('a')]))
      .mockRejectedValueOnce(new Error('down'));
    const ctrl = new PhoneDevicesController({ read, subscribe: fakeStream().subscribe });
    await ctrl.load();
    await ctrl.refresh();
    expect(ctrl.status).toBe('ready');
    expect(ctrl.devices.map((d) => d.device_id)).toEqual(['a']);
    expect(ctrl.refreshError).not.toBeNull();
    read.mockResolvedValueOnce(answer([device('a')]));
    await ctrl.refresh();
    expect(ctrl.refreshError).toBeNull();
  });

  it('refreshes the first page in place and keeps the pages read after it', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce(answer([device('a'), device('b')], 'c2'))
      .mockResolvedValueOnce(answer([device('c')], null))
      .mockResolvedValueOnce(answer([device('b', { waiting: 1 }), device('a')], 'c2'));
    const ctrl = new PhoneDevicesController({ read, subscribe: fakeStream().subscribe });
    await ctrl.load();
    await ctrl.more();
    expect(ctrl.devices.map((d) => d.device_id)).toEqual(['a', 'b', 'c']);

    await ctrl.refresh();

    expect(ctrl.devices.map((d) => d.device_id)).toEqual(['b', 'a', 'c']);
    expect(ctrl.devices[0]!.waiting).toBe(1);
  });

  it('reads again on a phone upload job frame, not on another kind', async () => {
    const read = vi.fn().mockResolvedValue(answer([device('a')]));
    const stream = fakeStream();
    const ctrl = new PhoneDevicesController({ read, subscribe: stream.subscribe });
    await ctrl.load();
    const stop = ctrl.start();
    expect(stream.options()?.types).toEqual(['job.state', 'job.progress']);
    read.mockClear();

    stream.send('job.state', { kind: 'dataset_import', job_id: 'j1' });
    await vi.advanceTimersByTimeAsync(2_000);
    expect(read).not.toHaveBeenCalled();

    stream.send('job.progress', { kind: 'phone_upload_process', job_id: 'j2' });
    stream.send('job.state', { kind: 'phone_upload_process', job_id: 'j2' });
    await vi.advanceTimersByTimeAsync(2_000);
    expect(read).toHaveBeenCalledTimes(1);

    stop();
    expect(stream.close).toHaveBeenCalled();
  });

  it('reads again when the tab becomes visible, not when it hides', async () => {
    const read = vi.fn().mockResolvedValue(answer([device('a')]));
    const ctrl = new PhoneDevicesController({ read, subscribe: fakeStream().subscribe });
    await ctrl.load();
    const stop = ctrl.start();
    read.mockClear();

    visibility = 'hidden';
    document.dispatchEvent(new Event('visibilitychange'));
    await vi.advanceTimersByTimeAsync(2_000);
    expect(read).not.toHaveBeenCalled();

    visibility = 'visible';
    document.dispatchEvent(new Event('visibilitychange'));
    await vi.advanceTimersByTimeAsync(2_000);
    expect(read).toHaveBeenCalledTimes(1);
    stop();
    document.dispatchEvent(new Event('visibilitychange'));
    await vi.advanceTimersByTimeAsync(2_000);
    expect(read).toHaveBeenCalledTimes(1);
  });
});
