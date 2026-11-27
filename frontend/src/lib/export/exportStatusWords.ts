const WORDS: Record<string, string> = {
  idle: 'none yet',
  unknown: 'not known',
  running: 'running',
  success: 'finished',
  error: 'failed',
  failed: 'failed',
};

/** The plain words for the served `status` of the last export. */
export function exportStatusWords(status: string): string {
  return WORDS[status] ?? status;
}
