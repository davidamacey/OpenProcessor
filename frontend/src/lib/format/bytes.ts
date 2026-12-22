const UNITS = ['KB', 'MB', 'GB', 'TB'];
const STEP = 1000;

/** Bytes in one gigabyte as `formatBytes` counts them (decimal), for a quota typed in GB. */
export const BYTES_PER_GB = STEP ** 3;

/**
 * Bytes as B, KB, MB, GB or TB in thousands (decimal, the SI step), so a size on a card is the
 * size a served sentence writes ("frees 3.0 GB"). `null` (not served) is "—".
 */
export function formatBytes(n: number | null | undefined): string {
  if (n == null) return '—';
  if (n < STEP) return `${n} B`;
  let v = n;
  let i = -1;
  while (v >= STEP && i < UNITS.length - 1) {
    v /= STEP;
    i += 1;
  }
  // 999,950 bytes rounds to "1000.0 KB": the next unit says it as it is.
  if (Number(v.toFixed(1)) >= STEP && i < UNITS.length - 1) {
    v /= STEP;
    i += 1;
  }
  return `${v.toFixed(1)} ${UNITS[i]}`;
}

/**
 * A size in MiB, as the server words a model's memory: MiB under 1024, else GB (1024 MiB) with one
 * decimal. `null` (not known) is "not known", never 0.
 */
export function formatMib(n: number | null): string {
  if (n === null) return 'not known';
  return n < 1024 ? `${n} MiB` : `${(n / 1024).toFixed(1)} GB`;
}
