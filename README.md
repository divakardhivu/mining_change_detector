# Satellite Land Disturbance Detector (Mining)

A student project that compares two Sentinel-2 satellite images of the same area (2022 vs. 2026) and flags land that changed, to help prioritise places for a field inspection near mining areas in Karnataka, India.

> **This is a decision-support prototype, not a legal tool.** It flags *candidate* land disturbance. It does not prove illegal mining. The lease boundary in the demo is a **sample rectangle**, not a real mining lease.

## What it does

- Downloads cloud-filtered Sentinel-2 L2A imagery (bands B04, B03, B02, B08, 10 m) from Microsoft Planetary Computer. No account is needed.
- Runs a Siamese U-Net that compares the 2022 and 2026 images and outputs a change probability for each pixel.
- Shows a Streamlit dashboard with:
  - a before/after swipe slider
  - a red overlay of detected change on the 2026 image
  - disturbed area in hectares, split into inside / outside a (sample) lease boundary
  - a count of disturbed sites with largest and average site size
  - controls for threshold, minimum speck size, minimum site size, and a bare-ground / no-water filter (NDVI and NDWI)

## Screenshots

Add your own screenshots here, for example:

```
![Dashboard](docs/dashboard.png)
![Swipe slider](docs/swipe.png)
```

## Project structure

```
app.py                 Streamlit dashboard
src/model.py           Siamese U-Net
src/fetch_data.py      Sentinel-2 download (Planetary Computer)
models/siamese_unet.pth  Trained weights (OSCD)
data/raw/              Downloaded GeoTIFFs (t1_2022.tif, t2_2026.tif)
```

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install streamlit torch rasterio numpy pillow shapely scipy
pip install streamlit-image-comparison pystac-client planetary-computer
pip install geopandas   # only needed to load a real lease boundary file
```

## Run

1. Set the area of interest in `src/fetch_data.py` (`BBOX = [lon_min, lat_min, lon_max, lat_max]`).
2. Download the images: `python src/fetch_data.py`
3. Start the app: `streamlit run app.py`
4. Click **Run Change Analysis**. Start with a threshold of about 0.5 to 0.7.

To use a real lease boundary, put a GeoJSON or shapefile in `data/` and set `LEASE_FILE` in `app.py`.

## Method

- **Model:** a Siamese U-Net with a shared 3-level encoder. Features from both dates are compared with an absolute difference at each level, then decoded with skip connections into a one-channel change map. Input is 4 channels (R, G, B, NIR).
- **Training:** OSCD (Onera Satellite Change Detection), 128 x 128 patches with rotation and flip augmentation, BCE (with positive weight) + Dice loss, 30 epochs on a Colab T4. Cities were split so that validation cities were never used for training.
- **Post-processing:** threshold, remove small specks, optional bare-ground filter (NDVI < 0.2 in 2026, no water in either year), and a minimum connected-site size.
- **Radiometric note:** Sentinel-2 scenes processed after 25 Jan 2022 carry a +1000 offset. The download script removes it so 2022 and 2026 are comparable.

## Results

| Experiment | Result |
|---|---|
| OSCD, held-out validation cities | Best F1 = **0.37** (precision about 0.2, recall about 0.8 at threshold 0.5) |
| Mining site 2, held-out region (hand-picked boxes) | Precision 0.56, recall 0.31 at threshold 0.5. Precision 0.66, recall 0.22 at 0.7 |
| Fine-tuning on a few hand-labelled boxes (two attempts) | **Did not help** on held-out boxes, so the original OSCD weights are used |

The site 2 numbers come from only three hand-picked test boxes, so treat them as indicative, not as a benchmark.

## Limitations

- **OSCD is mostly urban change**, so the model learned buildings and roads better than pits and spoil heaps. Expect false alarms and missed mining change.
- **10 m resolution** can only see large disturbances, not small operations.
- **It detects any change**, not mining specifically: crops, haze, shadows, water level and new buildings can all be flagged. The bare-ground filter and site-size filter reduce this but do not remove it.
- **Different Sentinel-2 products:** OSCD uses L1C and this app uses L2A.
- **Existing mines are not "change".** A large pit that looks the same in both years is not flagged; only growth or new exposure is.
- **Labels for the custom test boxes were drawn by me by eye** and were not verified on the ground.
- The lease boundary is a demo rectangle.

## Future work

- Hand-drawn polygons of real mine expansion, verified with historical imagery, to fine-tune the model properly.
- Several months per year instead of one scene, to reduce haze and crop-cycle effects.
- Higher-resolution imagery for small operations.
- A real, authorised lease boundary and a multi-site selector.

## Data and credits

- Sentinel-2 imagery: Copernicus programme, accessed through Microsoft Planetary Computer.
- OSCD: Daudt et al., "Urban Change Detection for Multispectral Earth Observation Using Convolutional Neural Networks", IGARSS 2018.
