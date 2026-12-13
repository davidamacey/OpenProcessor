import { describe, expect, it, vi } from 'vitest';
import { onLibraryChanged } from '$lib/library/libraryChanges';
import { startLibraryLive } from '$lib/library/libraryLive';
import type { LibraryChangedEvent } from '$lib/sse';

function fakeStream() {
  const close = vi.fn();
  let changed: (e: LibraryChangedEvent) => void = () => {};
  let resync: () => void = () => {};
  const subscribe = vi.fn(
    (onChanged: (e: LibraryChangedEvent) => void, onResync?: () => void) => {
      changed = onChanged;
      resync = onResync ?? (() => {});
      return { close };
    },
  );
  return {
    subscribe,
    close,
    frame: () => changed({ revision: 1, added: 1, kind: 'photos' }),
    reset: () => resync(),
  };
}

describe('startLibraryLive', () => {
  it('announces a frame and a resync to the listening screens, and closes its stream', () => {
    const stream = fakeStream();
    const heard = vi.fn();
    const off = onLibraryChanged(heard);
    const stop = startLibraryLive(stream.subscribe);
    expect(stream.subscribe).toHaveBeenCalledTimes(1);
    stream.frame();
    stream.reset();
    expect(heard).toHaveBeenCalledTimes(2);
    stop();
    expect(stream.close).toHaveBeenCalledTimes(1);
    off();
  });

  it('stops announcing to a screen that has left', () => {
    const stream = fakeStream();
    const heard = vi.fn();
    onLibraryChanged(heard)();
    startLibraryLive(stream.subscribe);
    stream.frame();
    expect(heard).not.toHaveBeenCalled();
  });
});
