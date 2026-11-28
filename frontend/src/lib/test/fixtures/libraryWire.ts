import type { Person, PhotoTile } from '$contracts/ts/libraryWire';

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
    ...over,
  };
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
    ...over,
  };
}
