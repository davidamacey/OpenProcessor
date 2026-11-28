/** The words of the wire's closed import lists (`ImportSource`, `ImportSubject` in `library_tidy.py`). */
const SOURCES: Record<string, string> = {
  takeout: 'Google Takeout',
  immich: 'Immich',
};
const SUBJECTS: Record<string, string> = {
  photo: 'Photo',
  album: 'Album',
  person: 'Person',
};

export const sourceLabel = (kind: string): string => SOURCES[kind] ?? kind;
export const subjectLabel = (kind: string): string => SUBJECTS[kind] ?? kind;
