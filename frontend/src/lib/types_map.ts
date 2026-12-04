// Wire types of the project map. Pinned to the generated contract by
// `contract/mapContract.test.ts`.

export interface GeoBox {
  west: number;
  south: number;
  east: number;
  north: number;
}

/** `GET /map`: whether the page exists for this project, and what it draws with. */
export interface MapMeta {
  available: boolean;
  location_policy: 'drop' | 'store_coarse' | 'store';
  n_located: number;
  /** Images with no stored position, or one the location policy does not serve. */
  n_without_location: number;
  /** GPS tracks the library map draws as lines; always 0 on the workspace map. */
  n_tracks: number;
  bounds: GeoBox | null;
  tile_url: string;
  tile_attribution: string;
  max_zoom: number;
}

export interface MapCellProperties {
  count: number;
  /** The cell as `z/x/y`. */
  tile: string;
  /** The cell as a degrees box, rounded outward under a coarse policy. */
  bounds: GeoBox;
  /** The photo, when the cell holds exactly one at the finest zoom the policy allows. */
  image_id: string | null;
  thumbnail_url: string | null;
}

/** One grid cell: a GeoJSON Point at the centroid of its images (RFC 7946). */
export interface MapCellFeature {
  type: 'Feature';
  geometry: { type: 'Point'; coordinates: [number, number] };
  properties: MapCellProperties;
}

/** `GET /map/cells` (`application/geo+json`). */
export interface MapCellCollection {
  type: 'FeatureCollection';
  features: MapCellFeature[];
  precision: number;
  truncated: boolean;
  /** Photos with a position that match the filter, across the whole map. */
  n_located_matching: number;
  /** Photos without a position that match the filter. */
  n_unlocated_matching: number;
}

/** The filter the map shares with the lists: the shared item filter plus the capture days. */
export interface MapViewQuery {
  zoom: number;
  bbox?: string;
}

/** One route feature of `GET {L}/map/routes`: a track's line or a video's marker. */
export interface MapRouteFeature {
  type: 'Feature';
  geometry:
    | { type: 'LineString'; coordinates: [number, number][] }
    | { type: 'Point'; coordinates: [number, number] };
  properties: MapRouteProperties;
}

export interface MapRouteProperties {
  /** `track`: the line of a track; `video`: the marker of a video that has a track. */
  kind: 'track' | 'video';
  track_id: string;
  title: string;
  start_utc: string;
  end_utc: string;
  /** The video of the track; null for a GPX track. */
  image_id: string | null;
}

/** `GET {L}/map/routes` (`application/geo+json`). */
export interface MapRouteCollection {
  type: 'FeatureCollection';
  features: MapRouteFeature[];
  /** More tracks matched than are served: zoom in or narrow the dates. */
  truncated: boolean;
}
