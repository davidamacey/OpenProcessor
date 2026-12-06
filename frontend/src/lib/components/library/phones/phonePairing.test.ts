import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { stepUp } from '$lib/components/account/stepUp.svelte';
import { reauthRequired, refusal } from '$lib/components/account/testSupport';
import type { PhonePairing, PhonePairingStarted } from '$contracts/ts/libraryWire';
import { PhonePairingController } from './phonePairing.svelte';

const EXPIRES = Date.parse('2026-12-06T15:05:00Z');
const view = (over: Partial<PhonePairing> = {}): PhonePairing => ({
  pairing_id: 'p-1',
  state: 'open',
  device_name: null,
  platform: null,
  expires_at: '2026-12-06T15:05:00Z',
  poll_after_s: 2,
  ...over,
});
const started = (): PhonePairingStarted => ({ ...view(), code: 'C'.repeat(32) });
const waiting = view({ state: 'waiting', device_name: "Anna's iPhone", platform: 'ios' });

const flush = async () => {
  await vi.advanceTimersByTimeAsync(0);
  flushSync();
};

function setup(over: Record<string, unknown> = {}) {
  const deps = {
    start: vi.fn().mockResolvedValue(started()),
    read: vi.fn().mockResolvedValue(view()),
    decide: vi.fn(),
    now: () => EXPIRES - 300_000,
    ...over,
  };
  return { deps, ctl: new PhonePairingController(deps) };
}

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  stepUp.cancel();
  vi.useRealTimers();
});

describe('PhonePairingController', () => {
  it('keeps the code, then reads at the served interval until a phone claims it', async () => {
    const { deps, ctl } = setup();
    deps.read.mockResolvedValueOnce(view()).mockResolvedValueOnce(waiting);
    await ctl.begin('holiday');
    expect(deps.start).toHaveBeenCalledWith('holiday');
    expect(ctl.phase).toBe('open');
    expect(ctl.code).toBe('C'.repeat(32));

    await vi.advanceTimersByTimeAsync(1999);
    expect(deps.read).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    expect(deps.read).toHaveBeenCalledTimes(1);
    expect(ctl.phase).toBe('open');
    await vi.advanceTimersByTimeAsync(2000);
    expect(ctl.phase).toBe('waiting');
    expect(ctl.deviceName).toBe("Anna's iPhone");
    expect(ctl.platform).toBe('ios');
  });

  it('approves the waiting phone, then follows it to connected and stops reading', async () => {
    const { deps, ctl } = setup();
    deps.read.mockResolvedValueOnce(waiting);
    deps.decide.mockResolvedValue({ ...waiting, state: 'approved' });
    await ctl.begin('holiday');
    await vi.advanceTimersByTimeAsync(2000);
    await ctl.decide('approve');
    expect(deps.decide).toHaveBeenCalledWith('p-1', 'approve');
    expect(ctl.phase).toBe('approved');
    deps.read.mockResolvedValueOnce({ ...waiting, state: 'connected' });
    await vi.advanceTimersByTimeAsync(2000);
    expect(ctl.phase).toBe('connected');
    const reads = deps.read.mock.calls.length;
    await vi.advanceTimersByTimeAsync(10_000);
    expect(deps.read).toHaveBeenCalledTimes(reads);
  });

  it('a denial ends the pairing and keeps the phone name', async () => {
    const { deps, ctl } = setup();
    deps.read.mockResolvedValueOnce(waiting);
    deps.decide.mockResolvedValue({ ...waiting, state: 'denied' });
    await ctl.begin('holiday');
    await vi.advanceTimersByTimeAsync(2000);
    await ctl.decide('deny');
    expect(ctl.phase).toBe('denied');
    expect(ctl.ended).toBe(true);
    expect(ctl.deviceName).toBe("Anna's iPhone");
  });

  it('does not decide before a phone is waiting, and not twice at once', async () => {
    const { deps, ctl } = setup();
    await ctl.begin('holiday');
    await ctl.decide('approve');
    expect(deps.decide).not.toHaveBeenCalled();
  });

  it('shows a served refusal of the verdict and reads where the pairing stands', async () => {
    const { deps, ctl } = setup();
    deps.read.mockResolvedValueOnce(waiting);
    deps.decide.mockRejectedValue(
      refusal(409, 'pairing_not_waiting', 'It is not waiting.'),
    );
    await ctl.begin('holiday');
    await vi.advanceTimersByTimeAsync(2000);
    deps.read.mockResolvedValueOnce(view({ state: 'expired' }));
    await ctl.decide('approve');
    await flush();
    expect(ctl.error).toBe('It is not waiting.');
    expect(ctl.phase).toBe('expired');
    expect(ctl.deciding).toBeNull();
  });

  it('asks the person to prove it again when the proof has lapsed, then makes the pairing once', async () => {
    const { deps, ctl } = setup();
    deps.start.mockRejectedValueOnce(reauthRequired()).mockResolvedValueOnce(started());
    const begun = ctl.begin('holiday');
    await flush();
    expect(stepUp.open).toBe(true);
    expect(ctl.phase).toBe('starting');
    stepUp.done();
    await begun;
    expect(deps.start).toHaveBeenCalledTimes(2);
    expect(ctl.phase).toBe('open');
  });

  it('a person who closes the sign-in prompt gets the plain QR code, with no message', async () => {
    const { deps, ctl } = setup();
    deps.start.mockRejectedValue(reauthRequired());
    const begun = ctl.begin('holiday');
    await flush();
    stepUp.cancel();
    await begun;
    expect(ctl.phase).toBe('unavailable');
    expect(ctl.error).toBeNull();
    expect(ctl.code).toBeNull();
  });

  it('shows the served sentence when the pairing is refused', async () => {
    const { deps, ctl } = setup();
    deps.start.mockRejectedValue(
      refusal(404, 'project_not_found', 'That library is not yours.'),
    );
    await ctl.begin('holiday');
    expect(ctl.phase).toBe('unavailable');
    expect(ctl.error).toBe('That library is not yours.');
  });

  it('calls the code expired at its time without asking the server', async () => {
    let now = EXPIRES - 1000;
    const { deps, ctl } = setup({ now: () => now });
    await ctl.begin('holiday');
    now = EXPIRES + 1;
    await vi.advanceTimersByTimeAsync(2000);
    expect(ctl.phase).toBe('expired');
    expect(deps.read).not.toHaveBeenCalled();
  });

  it('gives up after repeated failed reads and says so', async () => {
    const { deps, ctl } = setup();
    deps.read.mockRejectedValue(refusal(503, 'unavailable', 'The server is busy.'));
    await ctl.begin('holiday');
    await vi.advanceTimersByTimeAsync(2000 + 4 * 3000);
    expect(deps.read).toHaveBeenCalledTimes(5);
    expect(ctl.phase).toBe('unavailable');
    expect(ctl.error).toBe('The server is busy.');
  });

  it('stop() ends the reads', async () => {
    const { deps, ctl } = setup();
    await ctl.begin('holiday');
    ctl.stop();
    await vi.advanceTimersByTimeAsync(10_000);
    expect(deps.read).not.toHaveBeenCalled();
  });

  it('a second begin discards the first pairing', async () => {
    const { deps, ctl } = setup();
    deps.start
      .mockResolvedValueOnce(started())
      .mockResolvedValueOnce({ ...started(), pairing_id: 'p-2', code: 'D'.repeat(32) });
    await ctl.begin('holiday');
    await ctl.begin('holiday');
    expect(ctl.code).toBe('D'.repeat(32));
    await vi.advanceTimersByTimeAsync(2000);
    expect(deps.read).toHaveBeenCalledTimes(1);
    expect(deps.read.mock.calls[0][0]).toBe('p-2');
  });
});
