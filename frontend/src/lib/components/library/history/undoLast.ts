/**
 * Undo the caller's newest library operation that is not undone and not still being written: the
 * one move behind the `library.undo_last` key. The list is read newest first with `mine`, a page at
 * a time, until such a row is found; a caller that is no signed-in person is refused by the server
 * (400), and that refusal is passed on as it is.
 */
import { getLibraryOperations, undoLibraryOperation } from '$lib/api_library';
import type { MetadataOpResponse, OperationRow } from '$contracts/ts/libraryWire';

const PAGE = 100;

export interface UndoneLast {
  operation: OperationRow;
  result: MetadataOpResponse;
}

/** The caller's newest operation that can be undone, or null when there is none. */
export async function newestUndoable(signal?: AbortSignal): Promise<OperationRow | null> {
  let cursor: string | null = null;
  do {
    const page = await getLibraryOperations({ cursor, limit: PAGE, mine: true }, signal);
    const found = page.operations.find((o) => !o.undone && o.state !== 'writing');
    if (found) return found;
    cursor = page.next_cursor;
  } while (cursor !== null);
  return null;
}

/** Undoes it and answers what was undone with the server's reply; null when nothing is left to undo. */
export async function undoLast(): Promise<UndoneLast | null> {
  const operation = await newestUndoable();
  if (!operation) return null;
  return { operation, result: await undoLibraryOperation(operation.op_id) };
}
