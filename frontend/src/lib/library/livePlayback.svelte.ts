/**
 * Whether a Live Photo's motion plays from a hover or a press (the viewer and the grid tile).
 * Live is on until the person turns it off; the Live button of the viewer still plays the clip on
 * request while it is off. Less motion asked for (`prefers-reduced-motion`) has the same effect
 * without changing the choice.
 *
 * `sessionStorage` on purpose: a per-tab, UI-only choice, nothing the server needs to know.
 */
export const KEY = 'op.livePlayback';

function read(): boolean {
  try {
    return sessionStorage.getItem(KEY) !== 'off';
  } catch {
    return true;
  }
}

export class LivePlayback {
  on = $state(read());

  set(on: boolean): void {
    this.on = on;
    try {
      if (on) sessionStorage.removeItem(KEY);
      else sessionStorage.setItem(KEY, 'off');
    } catch {
      // storage unavailable: the choice holds until the tab is closed
    }
  }

  /** Whether a hover or a press may start a clip now (read at each gesture). */
  gestureMayPlay(): boolean {
    return this.on && !matchMedia('(prefers-reduced-motion: reduce)').matches;
  }
}

export const livePlayback = new LivePlayback();
