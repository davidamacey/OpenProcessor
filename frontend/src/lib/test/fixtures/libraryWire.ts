import type {
  LibrarySettings,
  MomentTile,
  Person,
  PhotoTile,
  ReviewCounts,
} from '$contracts/ts/libraryWire';

/** A served photo tile with every field present at its default; override what a test cares
 *  about. The one place the tile's defaulted fields are listed, so a new field is added here. */
export function photoTile(id: string, over: Partial<PhotoTile> = {}): PhotoTile {
  return {
    image_id: id,
    aspect: 1.5,
    thumbhash: null,
    thumbnail_url: `/t/${id}`,
    taken_local: null,
    favourite: false,
    pick: 'none',
    badges: [],
    alt: id,
    stack_size: null,
    motion_url: null,
    panorama: null,
    media_kind: 'photo',
    analysis_words: null,
    duration_s: null,
    duration_words: null,
    preview_url: null,
    redact: [],
    redact_pending: false,
    ...over,
  };
}

/** A served tile of a list that names a video's moment: no moment unless a test gives one. */
export function momentTile(id: string, over: Partial<MomentTile> = {}): MomentTile {
  return { ...photoTile(id), moment: null, ...over };
}

/** A served person with every field present at its default; override what a test cares about. */
export function person(over: Partial<Person> = {}): Person {
  return {
    person_id: 'p1',
    name: null,
    hidden: false,
    photo_count: 1,
    cover_url: null,
    pinned: false,
    face_count: 1,
    suggested_count: 0,
    state: 'unnamed',
    revision: 1,
    birth_date: null,
    age_years: null,
    often_with: [],
    groups: [],
    ...over,
  };
}

/** The served library settings with every field at its default; override what a test cares about. */
export function librarySettings(over: Partial<LibrarySettings> = {}): LibrarySettings {
  return {
    language: 'en',
    language_options: ['en'],
    home_place: null,
    home_inferred: null,
    home_inferred_since: null,
    holiday_country: null,
    holiday_subdivision: null,
    memories_enabled: true,
    vlm_titles: 'templates',
    questions: 'off',
    search_languages: ['es', 'fr', 'de', 'pt', 'zh'],
    search_language_options: ['de', 'es', 'fr', 'pt', 'zh'],
    search_translation: 'local',
    lookup_available: false,
    calendar_store_descriptions: false,
    hide_low_quality: false,
    body_link: false,
    time_zone: null,
    time_zone_options: [],
    faces_enabled: true,
    faces_available: true,
    quarantine: false,
    quarantine_days: 30,
    face_regions_import: false,
    face_regions_export: false,
    storage_tree: false,
    storage_tree_template: '{yyyy}/{yyyy}-{MM}-{dd}/{filename}',
    health_check_minutes: 60,
    health_check_share: 0.05,
    video_transcript: false,
    machine_captions: true,
    plate_text_mode: 'raw',
    plate_text_available: true,
    plate_text_unavailable_reason: null,
    plate_text_reader: 'pair',
    revision: 1,
    ...over,
  };
}

/** The served review counts with every field present at its default; override what a test cares about. */
export function reviewCounts(over: Partial<ReviewCounts> = {}): ReviewCounts {
  return {
    unnamed_people: 18,
    unnamed_people_capped: false,
    unnamed_people_unknown: false,
    review_faces: 25,
    review_faces_capped: false,
    review_faces_unknown: false,
    review_person_id: null,
    unassigned_faces: 140,
    unassigned_faces_capped: false,
    unassigned_faces_unknown: false,
    ...over,
  };
}
