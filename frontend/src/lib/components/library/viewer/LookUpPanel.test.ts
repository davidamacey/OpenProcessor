/**
 * The look-up panel: a busy state while the served job runs, then the served answer, the model's
 * name and the served caveat word for word; a failed or unavailable look-up shows the served
 * sentence; it can be asked again and never offers to save.
 */
import { flushSync, mount as mountSvelte, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { LookUpAnswer } from '$contracts/ts/libraryWire';
import LookUpPanel from '$components/library/viewer/LookUpPanel.svelte';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ startLookUp: vi.fn(), getLookUp: vi.fn() }));
vi.mock('$lib/api_libraryLookup', () => api);

const CAVEAT =
  'Answered by Sample Vision on this server. It may be wrong and is not saved.';
const answer = (over: Partial<LookUpAnswer> = {}): LookUpAnswer => ({
  state: 'done',
  answer: 'A red-billed gull standing on a harbour wall.',
  caveat: CAVEAT,
  model_label: 'Sample Vision',
  ...over,
});
const text = (id: string) =>
  document.querySelector(`[data-testid=${id}]`)?.textContent?.trim();

beforeEach(() => {
  vi.useFakeTimers();
  api.startLookUp.mockReset().mockResolvedValue({ id: 'job-1' });
  api.getLookUp.mockReset();
});
afterEach(() => vi.useRealTimers());

const settle = async (ms = 0) => {
  await vi.advanceTimersByTimeAsync(ms);
  flushSync();
};
const mount = (onclose = vi.fn(), beside = false) => {
  mountUi(LookUpPanel, { imageId: 'p1', onclose, beside });
  return onclose;
};

describe('LookUpPanel', () => {
  it('beside the photo it is a plain pane, not a dialog over the toolbar, and Escape closes it', async () => {
    api.getLookUp.mockResolvedValueOnce(answer());
    const onclose = mount(vi.fn(), true);
    await settle();
    expect(document.querySelector('[role=dialog]')).toBeNull();
    const pane = document.querySelector('aside[aria-label="What is this?"]');
    expect(pane).not.toBeNull();
    expect(pane!.querySelector('[data-testid=lookup-answer]')).not.toBeNull();
    const esc = new KeyboardEvent('keydown', {
      key: 'Escape',
      bubbles: true,
      cancelable: true,
    });
    pane!.dispatchEvent(esc);
    expect(onclose).toHaveBeenCalledTimes(1);
    expect(esc.defaultPrevented).toBe(true);
  });

  it('as a drawer it is the labelled dialog', async () => {
    api.getLookUp.mockResolvedValueOnce(answer());
    mount();
    await settle();
    expect(
      document.querySelector('[role=dialog][aria-label="What is this?"]'),
    ).not.toBeNull();
    expect(document.querySelector('aside[aria-label="What is this?"]')).toBeNull();
  });

  it('shows a busy state while the look-up runs, then the served answer, model and caveat', async () => {
    api.getLookUp
      .mockResolvedValueOnce(answer({ state: 'running', answer: null }))
      .mockResolvedValueOnce(answer());
    mount();
    await settle();
    expect(document.querySelector('[data-testid=lookup-busy]')).not.toBeNull();
    expect(document.querySelector('[data-testid=lookup-answer]')).toBeNull();
    await settle(1500);
    expect(document.querySelector('[data-testid=lookup-busy]')).toBeNull();
    expect(text('lookup-answer')).toBe('A red-billed gull standing on a harbour wall.');
    expect(text('lookup-model')).toBe('Sample Vision');
    expect(text('lookup-caveat')).toBe(CAVEAT);
    expect(api.getLookUp).toHaveBeenCalledWith('p1', 'job-1', expect.anything());
  });

  it('shows the served sentence of a failed look-up and asks again from the button', async () => {
    api.getLookUp.mockResolvedValueOnce(
      answer({ state: 'failed', answer: null, caveat: 'Busy, try again.' }),
    );
    mount();
    await settle();
    expect(text('lookup-caveat')).toBe('Busy, try again.');
    expect(document.querySelector('[data-testid=lookup-answer]')).toBeNull();
    api.getLookUp.mockResolvedValueOnce(answer());
    document.querySelector<HTMLElement>('[data-testid=lookup-again]')!.click();
    await settle();
    expect(api.startLookUp).toHaveBeenCalledTimes(2);
    expect(text('lookup-answer')).toContain('red-billed gull');
  });

  it('shows an unavailable look-up in its served sentence without a way to ask again', async () => {
    api.getLookUp.mockResolvedValueOnce(
      answer({ state: 'unavailable', answer: null, caveat: 'No model on this server.' }),
    );
    mount();
    await settle();
    expect(text('lookup-caveat')).toBe('No model on this server.');
    expect(document.querySelector('[data-testid=lookup-again]')).toBeNull();
  });

  it('shows the refusal of a start in its served words with a retry', async () => {
    api.startLookUp.mockRejectedValueOnce(new Error('The model is not on this host.'));
    mount();
    await settle();
    expect(document.body.textContent).toContain('The model is not on this host.');
    expect(api.getLookUp).not.toHaveBeenCalled();
  });

  it('ends in an error with a retry when the job is still running after the bounded poll', async () => {
    api.getLookUp.mockResolvedValue(answer({ state: 'running', answer: null }));
    mount();
    await settle(200_000);
    expect(document.querySelector('[data-testid=lookup-busy]')).toBeNull();
    expect(document.body.textContent).toContain('The look-up did not finish');
    const reads = api.getLookUp.mock.calls.length;
    expect(reads).toBeLessThanOrEqual(180);
    api.getLookUp.mockResolvedValueOnce(answer());
    [...document.querySelectorAll('button')]
      .find((b) => /retry/i.test(b.textContent ?? ''))!
      .click();
    await settle();
    expect(api.startLookUp).toHaveBeenCalledTimes(2);
    expect(text('lookup-answer')).toContain('red-billed gull');
  });

  it('says the look-up did not finish, not that it did not start, when a read fails', async () => {
    api.getLookUp.mockRejectedValueOnce(new Error('The server is busy.'));
    mount();
    await settle();
    expect(document.body.textContent).toContain('The look-up did not finish');
    expect(document.body.textContent).not.toContain('did not start');
    expect(document.body.textContent).toContain('The server is busy.');
  });

  it('stops reading when the panel closes', async () => {
    api.getLookUp.mockResolvedValue(answer({ state: 'running', answer: null }));
    const target = document.createElement('div');
    document.body.appendChild(target);
    const view = mountSvelte(LookUpPanel, {
      target,
      props: { imageId: 'p1', onclose: vi.fn() },
    });
    flushSync();
    await settle(2500);
    const reads = api.getLookUp.mock.calls.length;
    const signal = api.getLookUp.mock.calls[0][2] as AbortSignal;
    await unmount(view);
    target.remove();
    await settle(10_000);
    expect(signal.aborted).toBe(true);
    expect(api.getLookUp.mock.calls.length).toBe(reads);
  });

  it('never offers to save the answer', async () => {
    api.getLookUp.mockResolvedValueOnce(answer());
    mount();
    await settle();
    const buttons = [...document.querySelectorAll('button')].map((b) => b.textContent);
    expect(buttons.join(' ')).not.toMatch(/save|keep|add to/i);
  });
});
