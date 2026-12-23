/**
 * Waits before each new ask for a thumbnail that failed to load, then the tile says it has none.
 * An `<img>` error carries no status, so the waits are fixed: the first is the `Retry-After` of a
 * busy database (2 s), the second leaves a cut the image engine has queued time to be made. A
 * grid does not ask why for each tile: that would double the load that made them fail.
 */
export const THUMB_RETRY_DELAYS_MS: readonly number[] = [2_000, 5_000];
