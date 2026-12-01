/**
 * The state of the "make a book or calendar" form and the request it builds. Which kinds,
 * profiles, page sizes and print sizes exist, and which of them go together, is what
 * `GET {L}/prints/profiles` served; this holds the person's choices among them and refuses a
 * request that has nothing to start from. The server checks the rest and says why in its words.
 */
import type {
  PrintCreate,
  PrintProfile,
  PrintProfiles,
  PrintSource,
  PageSize,
} from '$contracts/ts/libraryWire';

export type SourceMode = 'memory' | 'album' | 'range';

export interface PrintCreateInit {
  /** The kind to start on; the first served kind when left out or not served. */
  kind: string | null;
  /** A source the caller already chose (a memory, an album, a selection); null: the person chooses. */
  source: PrintSource | null;
  /** The year a calendar starts on. */
  year: number;
}

export class PrintCreateForm {
  readonly profiles: PrintProfiles;
  readonly given: PrintSource | null;

  kind = $state('');
  profileId = $state('');
  pageSizeId = $state('');
  title = $state('');

  sourceMode = $state<SourceMode>('memory');
  memoryId = $state<string | null>(null);
  albumId = $state<string | null>(null);
  rangeStart = $state('');
  rangeEnd = $state('');

  captions = $state(true);
  year = $state(0);
  startMonth = $state(1);
  /** `monday`, `sunday`, `saturday`, or null for the library's own usual day. */
  weekStarts = $state<string | null>(null);
  holidays = $state(true);
  birthdays = $state(true);
  sizeIds = $state.raw<string[]>([]);
  borderMm = $state(0);
  columns = $state(5);
  fileNames = $state(true);
  dates = $state(true);

  /** Set in the constructor: a derived field written as a class field would read `profiles`
   *  before it is assigned. */
  profilesForKind!: PrintProfile[];
  profile!: PrintProfile | null;
  pageSizesForProfile!: PageSize[];
  source!: PrintSource | null;
  /** Why the form cannot start yet, in words; null when it can. */
  problem!: string | null;
  body!: PrintCreate | null;

  constructor(profiles: PrintProfiles, init: PrintCreateInit) {
    this.profiles = profiles;
    this.given = init.source;
    this.year = init.year;
    this.profilesForKind = $derived(
      this.profiles.profiles.filter((p) => p.kinds.includes(this.kind)),
    );
    this.profile = $derived(
      this.profiles.profiles.find((p) => p.profile_id === this.profileId) ?? null,
    );
    this.pageSizesForProfile = $derived(
      (this.profile?.page_size_ids ?? []).flatMap((id) =>
        this.profiles.page_sizes.filter((s) => s.page_size_id === id),
      ),
    );
    this.source = $derived(this.#source());
    this.problem = $derived(this.#problem());
    this.body = $derived(this.#body());
    const served = profiles.kinds.map((k) => k.kind);
    this.kind = init.kind && served.includes(init.kind) ? init.kind : (served[0] ?? '');
    this.#pickProfile(profiles.default_profile_id);
  }

  setKind(kind: string): void {
    this.kind = kind;
    this.#pickProfile(this.profileId);
  }

  setProfile(profileId: string): void {
    this.#pickProfile(profileId);
  }

  toggleSize(sizeId: string): void {
    this.sizeIds = this.sizeIds.includes(sizeId)
      ? this.sizeIds.filter((s) => s !== sizeId)
      : [...this.sizeIds, sizeId];
  }

  /** Keeps `wanted` when it serves the kind, else the served default, else the first that does. */
  #pickProfile(wanted: string): void {
    const serving = this.profilesForKind;
    const chosen =
      serving.find((p) => p.profile_id === wanted) ??
      serving.find((p) => p.profile_id === this.profiles.default_profile_id) ??
      serving[0];
    this.profileId = chosen?.profile_id ?? '';
    const sizes = chosen?.page_size_ids ?? [];
    this.pageSizeId = sizes.includes(this.profiles.default_page_size_id)
      ? this.profiles.default_page_size_id
      : (sizes[0] ?? '');
  }

  #source(): PrintSource | null {
    if (this.given) return this.given;
    const none = { memory_id: null, album_id: null, range: null, selection: null };
    if (this.sourceMode === 'memory')
      return this.memoryId ? { ...none, memory_id: this.memoryId } : null;
    if (this.sourceMode === 'album')
      return this.albumId ? { ...none, album_id: this.albumId } : null;
    if (!this.rangeStart || !this.rangeEnd || this.rangeEnd < this.rangeStart)
      return null;
    return { ...none, range: { start: this.rangeStart, end: this.rangeEnd } };
  }

  #problem(): string | null {
    if (!this.source) {
      if (this.sourceMode === 'memory') return 'Choose a memory';
      if (this.sourceMode === 'album') return 'Choose an album';
      if (this.rangeStart && this.rangeEnd) return 'The last day is before the first day';
      return 'Choose the first and the last day';
    }
    if (this.profileId === '' || this.pageSizeId === '') return 'Choose a profile';
    if (this.kind === 'prints' && this.sizeIds.length === 0)
      return 'Choose at least one print size';
    return null;
  }

  #options(): PrintCreate['options'] {
    switch (this.kind) {
      case 'calendar':
        return {
          kind: 'calendar',
          year: this.year,
          start_month: this.startMonth,
          week_starts: this.weekStarts,
          holidays: this.holidays,
          birthdays: this.birthdays,
        };
      case 'prints':
        return { kind: 'prints', size_ids: this.sizeIds, border_mm: this.borderMm };
      case 'collage':
        return { kind: 'collage' };
      case 'contact_sheet':
        return {
          kind: 'contact_sheet',
          columns: this.columns,
          file_names: this.fileNames,
          dates: this.dates,
        };
      default:
        return { kind: 'book', captions: this.captions };
    }
  }

  #body(): PrintCreate | null {
    if (this.problem !== null || this.source === null) return null;
    return {
      kind: this.kind,
      source: this.source,
      profile_id: this.profileId,
      page_size_id: this.pageSizeId,
      title: this.title.trim() === '' ? null : this.title.trim(),
      options: this.#options(),
    };
  }
}
