"""Wire models of the project map: `GET .../map` and `.../map/cells`."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.domain.geo_box import GeoBox
from src.schemas.curation.library_organise import LibraryFilter, example


class MapMeta(BaseModel):
    """What the Map page needs before it draws. `available` is false (and the page is hidden)
    when the project's location policy is `drop` or no image has a stored position. A library map
    is also available when a video's or a GPX file's GPS track is stored; `n_located` still counts
    images only and `bounds` covers the tracks too."""

    available: bool
    location_policy: Literal['drop', 'store_coarse', 'store']
    n_located: int = Field(description='Images with a stored position.')
    n_without_location: int = Field(
        description='Images with no stored position, or one the location policy does not serve.'
    )
    n_tracks: int = Field(
        default=0,
        description="GPS tracks (a video's own or a GPX file's) the library map draws as lines; "
        'always 0 on the workspace map.',
    )
    bounds: GeoBox | None = Field(
        default=None, description='The box around every stored position; null when there is none.'
    )
    tile_url: str = Field(
        description='Raster tile template ({z}/{x}/{y}); the browser fetches tiles from it. '
        '`OP_MAP_TILE_URL`.'
    )
    tile_attribution: str
    max_zoom: int = Field(
        description='The deepest map zoom with finer cells than the policy allows nowhere.'
    )


class MapCellGeometry(BaseModel):
    type: Literal['Point'] = 'Point'
    coordinates: tuple[float, float] = Field(description='[longitude, latitude] (RFC 7946).')


class MapCellProperties(BaseModel):
    count: int = Field(description='Images in the cell.')
    tile: str = Field(description='The cell as `z/x/y` (web mercator tile).')
    bounds: GeoBox = Field(
        description='The cell as a degrees box, rounded outward under a coarse location policy.'
    )
    image_id: str | None = Field(
        default=None,
        description='The photo, when the cell holds exactly one at the finest zoom the policy allows.',
    )
    thumbnail_url: str | None = Field(
        default=None,
        description='Thumbnail of `image_id`. Null on the library map while the in-app display action of faces '
        'or plates is `blur` or `hide`: a map pin has no boxes of its own.',
    )


class MapCellFeature(BaseModel):
    type: Literal['Feature'] = 'Feature'
    geometry: MapCellGeometry
    properties: MapCellProperties


class MapCellCollection(BaseModel):
    """A GeoJSON FeatureCollection (RFC 7946): one Point per grid cell, at the centroid of the
    images in it. `truncated` is true when more cells matched than the response carries (zoom
    in)."""

    type: Literal['FeatureCollection'] = 'FeatureCollection'
    features: list[MapCellFeature]
    precision: int = Field(description='The grid precision (tile zoom) the cells are at.')
    truncated: bool = False
    n_located_matching: int = Field(
        default=0,
        description='Photos with a served position that match the request filter, across the '
        'whole map (the viewport box does not narrow it).',
    )
    n_unlocated_matching: int = Field(
        default=0,
        description='Photos without a position that match the request filter: they are not on '
        'the map.',
    )


class LibraryMapCellsQuery(LibraryFilter):
    """`GET {L}/map/cells`: the library filter, the zoom and the viewport."""

    model_config = example(
        taken_from='2019-06-01',
        class_name=['car'],
        place=['country:PT'],
        zoom=8,
        bbox='-9.6,36.9,-6.1,42.2',
    )

    zoom: int = Field(ge=0, le=22, description='The map zoom; cells are finer at higher zoom.')
    bbox: str | None = Field(
        default=None,
        description='west,south,east,north in degrees; west > east crosses the antimeridian.',
    )


class MapRouteLine(BaseModel):
    type: Literal['LineString'] = 'LineString'
    coordinates: list[tuple[float, float]] = Field(
        description='[longitude, latitude] positions (RFC 7946), the stored simplified line.'
    )


class MapRoutePoint(BaseModel):
    type: Literal['Point'] = 'Point'
    coordinates: tuple[float, float] = Field(description='[longitude, latitude] (RFC 7946).')


class MapRouteProperties(BaseModel):
    kind: Literal['track', 'video'] = Field(
        description='`track`: the line of a track; `video`: the marker of a video that has a track, '
        'at the first position of that track.'
    )
    track_id: str
    title: str = Field(description='What to call the track, as the track list does.')
    start_utc: str
    end_utc: str
    image_id: str | None = Field(
        description='The video of the track; null for a GPX track. The page of that video plays it '
        'beside its route.'
    )


class MapRouteFeature(BaseModel):
    type: Literal['Feature'] = 'Feature'
    geometry: MapRouteLine | MapRoutePoint
    properties: MapRouteProperties


class MapRouteCollection(BaseModel):
    """A GeoJSON FeatureCollection (RFC 7946): the line of each track in view, newest first, and
    one Point for each video that has a track. `truncated` is true when more tracks matched than the
    response carries (zoom in or narrow the dates)."""

    type: Literal['FeatureCollection'] = 'FeatureCollection'
    features: list[MapRouteFeature]
    truncated: bool = False


class LibraryMapRoutesQuery(BaseModel):
    """`GET {L}/map/routes`: the viewport and, optionally, the dates the tracks ran in."""

    model_config = ConfigDict(populate_by_name=True, extra='forbid')

    bbox: str | None = Field(
        default=None,
        description='west,south,east,north in degrees; west > east crosses the antimeridian. '
        'Tracks whose box meets it are served.',
    )
    time_from: str | None = Field(default=None, alias='from', description='UTC date or date-time.')
    to: str | None = Field(default=None, description='UTC date or date-time.')
