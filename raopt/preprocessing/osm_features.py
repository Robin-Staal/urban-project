import argparse
from pathlib import Path
from timeit import default_timer as timer

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

OSM_FEATURES = [
    'road_km_500',  
    'road_km_1000', 
    'road_km_2000', 
    'dist_road',    
    'dist_major',   
    'poi_1000',     
    'in_map',       
]
OSM_SUFFIX = '_osm'

EARTH_RADIUS = 6371008.8
CELL = 100.0
RADII = (500, 1000, 2000)
CAP_ROAD, CAP_MAJOR = 2000.0, 5000.0
ROAD_LOG_SCALE = 6.0
POI_LOG_SCALE = 8.0


class OSMFeatureExtractor:

    def __init__(self, npz_file: str):
        d = np.load(npz_file)
        self.step = float(d['step'])
        road_lat, road_lon, major = d['road_lat'], d['road_lon'], d['road_major'].astype(bool)
        poi_lat, poi_lon = d['poi_lat'], d['poi_lon']
        self.lat0, self.lon0 = float(road_lat.mean()), float(road_lon.mean())

        road_xy = self.project(road_lat, road_lon)
        poi_xy = self.project(poi_lat, poi_lon)

        # Nearest road
        self.road_tree = cKDTree(road_xy)
        self.major_tree = cKDTree(road_xy[major]) if major.any() else None

        margin = max(RADII)
        self.xmin, self.ymin = road_xy.min(axis=0) - margin
        xmax, ymax = road_xy.max(axis=0) + margin
        self.nx = int(np.ceil((xmax - self.xmin) / CELL))
        self.ny = int(np.ceil((ymax - self.ymin) / CELL))
        self.map_bounds = (*road_xy.min(axis=0), *road_xy.max(axis=0))

        road_grid = self._rasterize(road_xy) * self.step / 1000.  # km of road per cell
        poi_grid = self._rasterize(poi_xy)
        self.road_density = {r: self._disk_sum(road_grid, r) for r in RADII}
        self.poi_density = self._disk_sum(poi_grid, 1000)

    def project(self, lat, lon) -> np.ndarray:
        k = np.pi / 180 * EARTH_RADIUS
        x = (np.asarray(lon, dtype=float) - self.lon0) * k * np.cos(np.radians(self.lat0))
        y = (np.asarray(lat, dtype=float) - self.lat0) * k
        return np.stack([x, y], axis=1)

    def _cells(self, xy: np.ndarray):
        ix = np.floor((xy[:, 0] - self.xmin) / CELL).astype(int)
        iy = np.floor((xy[:, 1] - self.ymin) / CELL).astype(int)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return ix, iy, inside

    def _rasterize(self, xy: np.ndarray) -> np.ndarray:
        grid = np.zeros((self.ny, self.nx))
        if len(xy) == 0:
            return grid
        ix, iy, inside = self._cells(xy)
        np.add.at(grid, (iy[inside], ix[inside]), 1.)
        return grid

    @staticmethod
    def _disk_sum(grid: np.ndarray, radius: float) -> np.ndarray:
        r = int(np.ceil(radius / CELL))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        kernel = ((xx ** 2 + yy ** 2) * CELL ** 2 <= radius ** 2).astype(float)
        out = fftconvolve(grid, kernel, mode='same')
        out[out < 0] = 0.  # FFT round-off
        return out

    def compute(self, lat, lon) -> pd.DataFrame:
        xy = self.project(lat, lon)
        ix, iy, inside = self._cells(xy)
        feats = {}
        for r in RADII:
            km = np.zeros(len(xy))
            km[inside] = self.road_density[r][iy[inside], ix[inside]]
            feats[f'road_km_{r}'] = np.log1p(km) / ROAD_LOG_SCALE
        d_road, _ = self.road_tree.query(xy, k=1, distance_upper_bound=CAP_ROAD)
        feats['dist_road'] = np.minimum(d_road, CAP_ROAD) / CAP_ROAD  # inf -> cap
        if self.major_tree is not None:
            d_major, _ = self.major_tree.query(xy, k=1, distance_upper_bound=CAP_MAJOR)
        else:
            d_major = np.full(len(xy), np.inf)
        feats['dist_major'] = np.minimum(d_major, CAP_MAJOR) / CAP_MAJOR
        poi = np.zeros(len(xy))
        poi[inside] = self.poi_density[iy[inside], ix[inside]]
        feats['poi_1000'] = np.log1p(poi) / POI_LOG_SCALE
        x0, y0, x1, y1 = self.map_bounds
        feats['in_map'] = ((xy[:, 0] >= x0) & (xy[:, 0] <= x1) &
                           (xy[:, 1] >= y0) & (xy[:, 1] <= y1)).astype(float)
        df = pd.DataFrame(feats)[OSM_FEATURES]
        assert not df.isna().any().any(), "NaN in OSM features (encode_trajectory would drop rows!)"
        return df


def add_features_to_csv(extractor: OSMFeatureExtractor, infile: str) -> str:
    if Path(infile).stem.endswith(OSM_SUFFIX):
        raise ValueError(f"{infile} already contains OSM features.")
    if 'originals' in Path(infile).name:
        raise ValueError("Refusing to compute features on ORIGINAL trajectories (would leak ground truth).")
    start = timer()
    df = pd.read_csv(infile)
    feats = extractor.compute(df['latitude'].to_numpy(), df['longitude'].to_numpy())
    out = pd.concat([df.reset_index(drop=True), feats], axis=1)
    outfile = str(Path(infile).with_name(Path(infile).stem + OSM_SUFFIX + '.csv'))
    out.to_csv(outfile, index=False)
    print(f"{infile}: {len(df)} points, {feats['in_map'].mean() * 100:.1f}% inside map "
          f"-> {outfile} ({timer() - start:.0f}s)")
    print(feats.describe().loc[['mean', 'min', 'max']].round(3).to_string())
    return outfile


def main():
    parser = argparse.ArgumentParser(description='Add OSM map features to protected trajectory CSVs.')
    parser.add_argument('npz', help='Output of raopt.preprocessing.osm_extract')
    parser.add_argument('csv', nargs='+', help='Protected trajectory CSV file(s)')
    args = parser.parse_args()
    start = timer()
    extractor = OSMFeatureExtractor(args.npz)
    print(f"Built OSM index in {timer() - start:.0f}s (grid {extractor.nx}x{extractor.ny}).")
    for f in args.csv:
        add_features_to_csv(extractor, f)


if __name__ == '__main__':
    main()
