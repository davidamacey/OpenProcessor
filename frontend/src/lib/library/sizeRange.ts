/**
 * The file-size filter is typed in megabytes (1 MB is 1,048,576 bytes, the unit `formatBytes`
 * writes) and sent as whole bytes.
 */
const MEGABYTE = 1024 * 1024;

/** The bytes of a number of megabytes typed in a box: null for an empty box, `'invalid'` for
 *  anything that is not a plain number of zero or more. */
export function megabytesToBytes(text: string): number | null | 'invalid' {
  const trimmed = text.trim();
  if (trimmed === '') return null;
  if (!/^\d+(\.\d+)?$/.test(trimmed)) return 'invalid';
  return Math.round(Number(trimmed) * MEGABYTE);
}

/** A byte count as the megabytes the box shows ("2.5"); empty for no limit. */
export function bytesToMegabytes(bytes: number | null): string {
  return bytes === null ? '' : String(Number((bytes / MEGABYTE).toFixed(2)));
}
