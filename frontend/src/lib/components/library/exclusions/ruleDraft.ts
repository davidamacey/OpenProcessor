/**
 * The rule form's draft: what the person has typed or chosen so far, and the request it makes
 * once the subject is complete. One draft serves the preview (what the rule would do) and the
 * save, so the two always describe the same rule. The checks here only keep an incomplete
 * subject from being sent; the server's own rules (and its sentences) have the last word.
 */
import type {
  ExclusionPreviewRequest,
  ExclusionRuleCreate,
} from '$contracts/ts/libraryWire';
import type {
  Level,
  SubjectKind,
} from '$lib/components/library/exclusions/exclusionWords.svelte';

export interface Draft {
  kind: SubjectKind;
  level: Level;
  note: string;
  personId: string;
  className: string;
  text: string;
  from: string;
  to: string;
  /** An annual date is a date of every year, or a holiday of the library's country. */
  mode: 'date' | 'holiday';
  month: string;
  day: string;
  span: string;
  holiday: string;
  countryCode: string;
  albumId: string;
}

type Subject = ExclusionRuleCreate['subject'];

/** The longest day each month can have (February counts its leap day: the year is any year). */
const DAYS_IN_MONTH = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
const MAX_TEXT = 200;
const MAX_SPAN = 30;

export function emptyDraft(kind: SubjectKind = 'person'): Draft {
  return {
    kind,
    level: 'hide',
    note: '',
    personId: '',
    className: '',
    text: '',
    from: '',
    to: '',
    mode: 'date',
    month: '',
    day: '',
    span: '0',
    holiday: '',
    countryCode: '',
    albumId: '',
  };
}

function whole(text: string): number | null {
  return /^\d+$/.test(text.trim()) ? Number(text) : null;
}

function annualDate(d: Draft): Subject | null {
  if (d.mode === 'holiday') {
    return d.holiday
      ? { month: null, day: null, span_days: 0, holiday: d.holiday }
      : null;
  }
  const month = whole(d.month);
  const day = whole(d.day);
  const span = whole(d.span);
  if (month === null || day === null || span === null) return null;
  if (month < 1 || month > 12 || day < 1 || day > DAYS_IN_MONTH[month - 1]) return null;
  if (span > MAX_SPAN) return null;
  return { month, day, span_days: span, holiday: null };
}

function text(d: Draft): Subject | null {
  const phrase = d.text.trim();
  return phrase && phrase.length <= MAX_TEXT ? { text: phrase } : null;
}

function dateRange(d: Draft): Subject | null {
  return d.from && d.to && d.from <= d.to ? { from: d.from, to: d.to } : null;
}

function place(d: Draft): Subject | null {
  return /^[A-Z]{2}$/.test(d.countryCode)
    ? { country_code: d.countryCode, admin1: null, locality: null, bbox: null }
    : null;
}

/** The subject of the draft as the wire names it; null while it is not complete. */
export function subjectOf(d: Draft): Subject | null {
  switch (d.kind) {
    case 'person':
      return d.personId ? { person_id: d.personId } : null;
    case 'class':
      return d.className ? { class_name: d.className } : null;
    case 'text':
      return text(d);
    case 'date_range':
      return dateRange(d);
    case 'annual_date':
      return annualDate(d);
    case 'place':
      return place(d);
    case 'album':
      return d.albumId ? { album_id: d.albumId } : null;
  }
}

/** The request of the draft (the preview and the save share it); null while incomplete. */
export function requestOf(d: Draft): ExclusionPreviewRequest | null {
  const subject = subjectOf(d);
  return subject ? { subject_kind: d.kind, subject, level: d.level } : null;
}
