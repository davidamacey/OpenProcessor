import { describe, expect, it, vi } from 'vitest';
import { claimSolo } from './soloAudio';

describe('one preview at a time', () => {
  it('stops the one that played when another starts', () => {
    const first = vi.fn();
    const second = vi.fn();
    claimSolo(first);
    claimSolo(second);
    expect(first).toHaveBeenCalledOnce();
    expect(second).not.toHaveBeenCalled();
  });

  it('does not stop one that already let go', () => {
    const first = vi.fn();
    const release = claimSolo(first);
    release();
    claimSolo(vi.fn());
    expect(first).not.toHaveBeenCalled();
  });

  it('a late release of an old player leaves the new one holding the slot', () => {
    const first = vi.fn();
    const second = vi.fn();
    const releaseFirst = claimSolo(first);
    claimSolo(second);
    releaseFirst();
    claimSolo(vi.fn());
    expect(second).toHaveBeenCalledOnce();
  });
});
