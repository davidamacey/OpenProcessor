/**
 * The place drill-down in the address: Places opens on countries, and a place opens the places
 * inside it. The steps taken so far live in the address as repeated `in=<key>~<name>` so the
 * breadcrumb survives a reload and a shared link; the keys and names are the ones the server
 * served (the frontend makes none up). The deepest level is a locality, which has nothing
 * inside it. Landmarks (`point`) are not below a locality but a second list of the same place: the
 * address says `list=landmarks` and the server lists the landmarks inside the last step. Their
 * keys are the server's opaque strings and are never read here.
 */

/** The levels the server serves, outermost first (`PlaceLevel`). */
export const PLACE_LEVELS = ['country', 'admin1', 'locality'] as const;
/** The level of a landmark: beside a locality, not below it. */
export const LANDMARK_LEVEL = 'point';
export type PlaceLevel = (typeof PLACE_LEVELS)[number] | typeof LANDMARK_LEVEL;

/** A place the person opened: the served key and name. */
export interface TrailStep {
  key: string;
  name: string;
}

const TRAIL_KEY = 'in';
const LIST_KEY = 'list';
const LANDMARKS = 'landmarks';
const SEPARATOR = '~';
/** A trail ends at the level above the deepest: a locality's own places do not exist. */
const MAX_STEPS = PLACE_LEVELS.length - 1;

/** The steps of the trail in an address; a step without a key or a name is dropped. */
export function trailOf(params: Pick<URLSearchParams, 'getAll'>): TrailStep[] {
  const steps: TrailStep[] = [];
  for (const raw of params.getAll(TRAIL_KEY)) {
    const at = raw.indexOf(SEPARATOR);
    if (at <= 0 || at === raw.length - 1) continue;
    steps.push({ key: raw.slice(0, at), name: raw.slice(at + 1) });
  }
  return steps.slice(0, MAX_STEPS);
}

/** Whether the address asks for the landmark list of the trail's last step. */
export function landmarksOf(params: Pick<URLSearchParams, 'get'>): boolean {
  return params.get(LIST_KEY) === LANDMARKS;
}

/** What to ask the server for: the next level inside the last step, or the countries; with
 *  `landmarks`, the landmarks inside the last step (all of them with no step). */
export function placesQueryOf(
  trail: readonly TrailStep[],
  landmarks = false,
): {
  level: PlaceLevel;
  parent: string | null;
} {
  return {
    level: landmarks ? LANDMARK_LEVEL : PLACE_LEVELS[Math.min(trail.length, MAX_STEPS)]!,
    parent: trail.at(-1)?.key ?? null,
  };
}

/** The trail after opening `place`; null when it is a locality or a landmark and has nothing
 *  inside. */
export function drillInto(
  trail: readonly TrailStep[],
  place: TrailStep,
  landmarks = false,
): TrailStep[] | null {
  return landmarks || trail.length >= MAX_STEPS ? null : [...trail, place];
}

/** The query string of a trail and of the list shown for it (without the `?`). */
export function trailSearch(trail: readonly TrailStep[], landmarks = false): string {
  const params = new URLSearchParams();
  for (const step of trail)
    params.append(TRAIL_KEY, `${step.key}${SEPARATOR}${step.name}`);
  if (landmarks) params.set(LIST_KEY, LANDMARKS);
  return params.toString().replaceAll('%7E', SEPARATOR);
}
