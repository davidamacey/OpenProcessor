import type { GpuHold } from '$contracts/ts/libraryWire';
import { formatInstant } from '$lib/format/date';

/** The line under a queue's state when the GPU sequencer holds it: the served reason, then since when. */
export function gpuHoldLine(hold: GpuHold): string {
  return hold.since ? `${hold.reason} Since ${formatInstant(hold.since)}.` : hold.reason;
}
