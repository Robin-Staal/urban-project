import argparse
import time

import numpy as np

MAJOR_HIGHWAYS = {
    'motorway', 'motorway_link', 'trunk', 'trunk_link',
    'primary', 'primary_link', 'secondary', 'secondary_link',
}
EARTH_RADIUS = 6371008.8  # [m]
STEP = 20.0  # [m] distance between sampled road points


def _to_xy(lon, lat, lat0):
    """Local equirectangular projection (metres). Accurate enough at city scale."""
    k = np.pi / 180 * EARTH_RADIUS
    return np.asarray(lon) * k * np.cos(np.radians(lat0)), np.asarray(lat) * k


def _to_lonlat(x, y, lat0):
    k = np.pi / 180 * EARTH_RADIUS
    return x / (k * np.cos(np.radians(lat0))), y / k


def densify(coords: np.ndarray, lat0: float, step: float = STEP) -> np.ndarray:
    """Return (lon, lat) points every `step` metres along a polyline given as (lon, lat) coordinates."""
    x, y = _to_xy(coords[:, 0], coords[:, 1], lat0)
    xy = np.stack([x, y], axis=1)
    seg = np.diff(xy, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    n = np.maximum(1, np.ceil(seg_len / step)).astype(int)
    # For each segment, fractions 0, 1/n, ..., (n-1)/n
    seg_idx = np.repeat(np.arange(len(seg)), n)
    frac = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    pts = xy[seg_idx] + seg[seg_idx] * frac[:, None]
    pts = np.vstack([pts, xy[-1:]])
    lon, lat = _to_lonlat(pts[:, 0], pts[:, 1], lat0)
    return np.stack([lon, lat], axis=1)


def main():
    parser = argparse.ArgumentParser(description='Extract roads and POIs from an .osm.pbf file.')
    parser.add_argument('pbf', help='Input .osm.pbf file')
    parser.add_argument('out', help='Output .npz file')
    parser.add_argument('--bbox', type=float, nargs=4, metavar=('MINLON', 'MINLAT', 'MAXLON', 'MAXLAT'),
                        default=None, help='Optional bounding box to clip the extract to')
    args = parser.parse_args()

    from pyrosm import OSM  # Imported here so --help works without pyrosm

    t0 = time.time()
    osm = OSM(args.pbf, bounding_box=args.bbox)

    # Roads ---------------------------------------------------------------------
    print('Reading drivable road network (this can take a few minutes)...')
    roads = osm.get_network(network_type='driving')
    roads = roads[roads.geometry.notna()].explode(index_parts=False)
    lat0 = float(roads.geometry.centroid.y.mean())
    lons, lats, major = [], [], []
    for hw, geom in zip(roads['highway'], roads.geometry):
        if geom is None or geom.is_empty or geom.geom_type != 'LineString':
            continue
        pts = densify(np.asarray(geom.coords)[:, :2], lat0)
        lons.append(pts[:, 0])
        lats.append(pts[:, 1])
        major.append(np.full(len(pts), int(str(hw) in MAJOR_HIGHWAYS), dtype=np.int8))
    road_lon, road_lat, road_major = np.concatenate(lons), np.concatenate(lats), np.concatenate(major)
    print(f'  {len(roads)} road segments -> {len(road_lon)} sample points '
          f'({road_major.sum()} on major roads), ~{len(road_lon) * STEP / 1000:.0f} km of road.')

    # POIs ----------------------------------------------------------------------
    print('Reading POIs...')
    pois = osm.get_pois()
    if pois is None or len(pois) == 0:
        poi_lon, poi_lat = np.zeros(0), np.zeros(0)
    else:
        pois = pois[pois.geometry.notna()]
        c = pois.geometry.centroid
        poi_lon, poi_lat = c.x.to_numpy(), c.y.to_numpy()
    print(f'  {len(poi_lon)} POIs.')

    np.savez_compressed(
        args.out,
        road_lat=road_lat, road_lon=road_lon, road_major=road_major,
        poi_lat=poi_lat, poi_lon=poi_lon, step=STEP,
    )
    print(f'Wrote {args.out} in {time.time() - t0:.0f}s.')


if __name__ == '__main__':
    main()
