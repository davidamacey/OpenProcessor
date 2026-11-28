/**
 * The closed lists a rule is built from, named for a person: the moments a rule looks at a photo
 * and the things it can do. The lists are the wire's own (`AutomationTrigger.kind` and
 * `AutomationAction.kind` in `library_tidy.py`); the server refuses anything else.
 */
export const TRIGGERS = [
  { kind: 'ingested', label: 'When a photo is added' },
  { kind: 'text_read', label: 'When text is read' },
  { kind: 'meanings_done', label: 'When the things in a photo are found' },
  { kind: 'person_confirmed', label: 'When a person is confirmed in a photo' },
] as const;

export const ACTIONS = [
  { kind: 'add_to_album', label: 'Add to an album' },
  { kind: 'add_keyword', label: 'Add a keyword' },
  { kind: 'set_favourite', label: 'Make a favourite' },
  { kind: 'archive', label: 'Archive' },
] as const;

export const triggerLabel = (kind: string): string =>
  TRIGGERS.find((t) => t.kind === kind)?.label ?? kind;

export const actionLabel = (kind: string): string =>
  ACTIONS.find((a) => a.kind === kind)?.label ?? kind;
