/**
 * Stand-ins for the wire models of the memories release that are not yet in
 * `contracts/ts/libraryWire.ts` (`BirthDate`, `Person.birth_date`, `age_years`, `CollectionHit`,
 * `RankingStatus`, the settings' `time_zone`). Each is imported from the generated contract and
 * this file is deleted once the contract carries it. Field names follow the interface note of
 * the release; the shape of `CollectionHit` and `RankingStatus` is a reading of it and is
 * checked against the generated types at that point.
 */

/** A birth date as served: all three null means none; the year may be null on its own. */
export interface BirthDate {
  month: number | null;
  day: number | null;
  year: number | null;
}

/** What a person card gains. */
export interface PersonBirth {
  /** Optional only at stage 0, while the served card of today has neither. */
  birth_date?: BirthDate | null;
  age_years?: number | null;
}

/** What a person on a photo gains: their age when the photo was taken. */
export interface PersonAge {
  age_years?: number | null;
}

/** What the library settings gain. */
export interface TimeZoneSettings {
  time_zone: string | null;
  time_zone_options: string[];
}

/** A collection (an event, trip, album or memory) found by the words of its note. */
export interface CollectionHit {
  kind: string;
  /** The served word for the kind ("Trip", "Memory"). */
  kind_word: string;
  collection_id: string;
  title: string;
  /** The line of the note that matched, or null. */
  match_line: string | null;
}

export interface RankingNumber {
  label: string;
  value: string;
}

/** The state of the ranking that learns: `off`, `offered` or `on`, with the served sentences. */
export interface RankingStatus {
  state: 'off' | 'offered' | 'on';
  state_word: string;
  reason: string;
  numbers: RankingNumber[];
  revision: number;
}

export interface RankingPatch {
  action: 'turn_on' | 'reset';
  expected_revision: number;
}
