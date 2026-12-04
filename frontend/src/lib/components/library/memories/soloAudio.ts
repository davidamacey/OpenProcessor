/**
 * One preview plays at a time: a player that starts claims the slot, and the one that held it is
 * told to stop. The slot is a module value, so every track preview on the page shares it.
 */
let current: (() => void) | null = null;

/** Takes the slot for a player that is starting; `stop` pauses it when another one starts. Returns
 *  the release the player calls when it stops by itself. */
export function claimSolo(stop: () => void): () => void {
  if (current && current !== stop) current();
  current = stop;
  return () => {
    if (current === stop) current = null;
  };
}
