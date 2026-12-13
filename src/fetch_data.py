import os
from datetime import date

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio import warp, windows

os.makedirs("data/raw", exist_ok=True)

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)

BBOX = [76.5586, 15.0559, 76.5866, 15.0829]  # lon_min, lat_min, lon_max, lat_max
def download_tile(date_range, out_path):
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=BBOX,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": 10}},
    )
    items = list(search.items())
    if not items:
        raise SystemExit(f"No low-cloud scenes found for {date_range}")
    best = min(items, key=lambda x: x.properties.get("eo:cloud_cover", 100))

    # Scenes after 25 Jan 2022 have a +1000 offset that must be removed
    offset = 1000 if best.datetime.date() >= date(2022, 1, 25) else 0

    arrays, meta = [], None
    for band in ["B04", "B03", "B02", "B08"]:  # R, G, B, NIR (10 m)
        with rasterio.open(best.assets[band].href) as ds:
            bounds = warp.transform_bounds("EPSG:4326", ds.crs, *BBOX)
            win = windows.from_bounds(*bounds, transform=ds.transform)
            win = win.round_offsets().round_lengths()
            data = ds.read(1, window=win).astype(np.int32)
            data = np.clip(data - offset, 0, 10000).astype(np.uint16)
            arrays.append(data)
            if meta is None:
                meta = dict(
                    driver="GTiff", dtype="uint16", count=4,
                    height=data.shape[0], width=data.shape[1],
                    crs=ds.crs, transform=ds.window_transform(win),
                    compress="deflate",
                )

    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(np.stack(arrays, axis=0))
    print(f"Saved {out_path}  (scene date {best.datetime.date()}, "
          f"cloud {best.properties.get('eo:cloud_cover'):.1f}%)")


download_tile("2022-01-01/2022-03-31", "data/raw/t1_2022.tif")
download_tile("2026-01-01/2026-03-31", "data/raw/t2_2026.tif")