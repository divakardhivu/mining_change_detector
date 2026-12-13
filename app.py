import os

import numpy as np
import rasterio
import streamlit as st
import torch
from PIL import Image
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping
from streamlit_image_comparison import image_comparison

from src.model import SiameseUNet

st.set_page_config(page_title="TerraWatch AI - Mining Detector", layout="wide")
st.title("Satellite Land Disturbance & Illegal Mining Detector")

WEIGHTS_PATH = "models/siamese_unet.pth"
T1_PATH = "data/raw/t1_2022.tif"
T2_PATH = "data/raw/t2_2026.tif"

# To use a real boundary, set e.g. LEASE_FILE = "data/lease.geojson"
LEASE_FILE = None
# Sample lease (lon_min, lat_min, lon_max, lat_max) - DEMONSTRATION ONLY
SAMPLE_LEASE = box(76.5656, 15.0624, 76.5796, 15.0764)
PIXEL_HA = 100 / 10000.0  # one 10 m x 10 m pixel = 0.01 ha


@st.cache_resource
def load_model():
    if not os.path.exists(WEIGHTS_PATH):
        return None
    model = SiameseUNet(in_channels=4)
    state = torch.load(WEIGHTS_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def read_tile(path):
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32) / 10000.0
        arr = np.clip(arr, 0, 1)
        return arr, src.transform, src.crs


def to_rgb(arr, gain=3.0):
    rgb = np.transpose(arr[:3], (1, 2, 0)) * gain
    rgb = np.clip(rgb, 0, 1) * 255
    return rgb.astype(np.uint8)


def remove_small(mask, min_px):
    if min_px <= 1:
        return mask
    try:
        from scipy import ndimage
    except ImportError:
        return mask
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    big = np.where(sizes >= min_px)[0] + 1
    keep = np.isin(labels, big)
    return keep.astype(np.uint8)


def build_lease_mask(shape_hw, transform, crs):
    if LEASE_FILE and os.path.exists(LEASE_FILE):
        import geopandas as gpd
        gdf = gpd.read_file(LEASE_FILE).to_crs("EPSG:4326")
        geoms = [mapping(g) for g in gdf.geometry]
        label = "Lease boundary (from file)"
    else:
        geoms = [mapping(SAMPLE_LEASE)]
        label = "SAMPLE lease boundary (demonstration only)"
    geoms = [transform_geom("EPSG:4326", crs, g) for g in geoms]
    inside = geometry_mask(
        geoms, out_shape=shape_hw, transform=transform, invert=True
    )
    return inside, label

def filter_sites(mask, min_ha):
    try:
        from scipy import ndimage
    except ImportError:
        return mask, np.zeros(0)
    min_px = int(round(min_ha / PIXEL_HA))
    link = np.ones((3, 3))
    labels, n = ndimage.label(mask, structure=link)
    if n == 0:
        return mask, np.zeros(0)
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    keep_ids = np.where(sizes >= min_px)[0] + 1
    keep = np.isin(labels, keep_ids)
    return keep.astype(np.uint8), sizes[sizes >= min_px]
# ---- Sidebar ----
def apply_land_filter(mask, t1, t2):
    eps = 1e-6
    ndvi2 = (t2[3] - t2[0]) / (t2[3] + t2[0] + eps)
    ndwi1 = (t1[1] - t1[3]) / (t1[1] + t1[3] + eps)
    ndwi2 = (t2[1] - t2[3]) / (t2[1] + t2[3] + eps)
    water = (ndwi1 > 0.1) | (ndwi2 > 0.1)
    bare_now = ndvi2 < 0.2
    keep = bare_now & ~water
    return (mask.astype(bool) & keep).astype(np.uint8)
st.sidebar.header("Settings")
threshold = st.sidebar.number_input(
    "Change Detection Threshold",
    min_value=0.05,
    max_value=0.99,
    value=0.70,
    step=0.05,
)
min_px = st.sidebar.slider("Ignore specks smaller than (pixels)", 1, 20, 4)
use_filter = st.sidebar.checkbox("Mining filter (bare ground only, ignore water)", value=True)
min_site_ha = st.sidebar.slider("Minimum site size (hectares)", 0.0, 5.0, 0.5, 0.1)
st.sidebar.caption(
    "Higher threshold = fewer, stronger changes. "
    "Larger speck size removes small farmland noise."
)

if "ran" not in st.session_state:
    st.session_state.ran = False
if st.button("Run Change Analysis"):
    st.session_state.ran = True

if st.session_state.ran:
    if not (os.path.exists(T1_PATH) and os.path.exists(T2_PATH)):
        st.error("Satellite files not found in data/raw/. Run fetch_data.py first.")
        st.stop()

    t1_full, transform, crs = read_tile(T1_PATH)
    t2_full, _, _ = read_tile(T2_PATH)

    h = (min(t1_full.shape[1], t2_full.shape[1]) // 4) * 4
    w = (min(t1_full.shape[2], t2_full.shape[2]) // 4) * 4
    t1 = t1_full[:, :h, :w]
    t2 = t2_full[:, :h, :w]

    model = load_model()
    if model is not None:
        with torch.no_grad():
            x1 = torch.tensor(t1).unsqueeze(0)
            x2 = torch.tensor(t2).unsqueeze(0)
            out = model(x1, x2)
            probs = torch.sigmoid(out).squeeze().numpy()
        st.success("Inference completed using trained Siamese U-Net weights.")
    else:
        diff = np.clip(np.abs(t2 - t1), 0, 0.2)
        probs = np.clip(diff.mean(axis=0) * 5.0, 0, 1)
        st.info("Running spectral change preview (add models/siamese_unet.pth for deep learning inference).")

    mask = (probs > threshold).astype(np.uint8)
    if use_filter:
            mask = apply_land_filter(mask, t1, t2)
    mask = remove_small(mask, min_px)
    mask, site_sizes = filter_sites(mask, min_site_ha)

    inside_lease, lease_label = build_lease_mask((h, w), transform, crs)
    changed = mask == 1
    in_px = int((changed & inside_lease).sum())
    out_px = int((changed & ~inside_lease).sum())
    total_px = in_px + out_px
    pct_out = (out_px / total_px * 100) if total_px else 0

    # ---- Metrics ----
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Disturbed Area", f"{total_px * PIXEL_HA:.2f} ha")
    m2.metric("Inside Lease", f"{in_px * PIXEL_HA:.2f} ha")
    m3.metric("Suspected Outside Lease", f"{out_px * PIXEL_HA:.2f} ha")
    m4.metric("Share Outside Lease", f"{pct_out:.0f}%")
    st.caption(
        f"{lease_label}. Figures are indicative model output, "
        "not verified legal findings."
    )
    s1, s2, s3 = st.columns(3)
    n_sites = len(site_sizes)
    biggest = (site_sizes.max() * PIXEL_HA) if n_sites else 0
    s1.metric("Disturbed Sites", f"{n_sites}")
    s2.metric("Largest Site", f"{biggest:.2f} ha")
    avg = (site_sizes.mean() * PIXEL_HA) if n_sites else 0
    s3.metric("Average Site Size", f"{avg:.2f} ha")
    rgb1 = to_rgb(t1)
    rgb2 = to_rgb(t2)

    # ---- Swipe slider ----
    st.subheader("Before / After swipe")
    image_comparison(
        img1=Image.fromarray(rgb1),
        img2=Image.fromarray(rgb2),
        label1="2022",
        label2="2026",
        width=900,
        starting_position=50,
        show_labels=True,
        make_responsive=True,
    )

    # ---- Overlays ----
    red_overlay = rgb2.copy()
    red = np.array([255, 0, 0])
    red_overlay[changed] = (0.4 * red_overlay[changed] + 0.6 * red).astype(np.uint8)

    lease_view = (rgb2 * 0.6).astype(np.uint8)
    blue = np.array([60, 120, 255])
    lease_view[inside_lease] = (
        0.7 * lease_view[inside_lease] + 0.3 * blue
    ).astype(np.uint8)
    lease_view[changed & inside_lease] = [255, 215, 0]
    lease_view[changed & ~inside_lease] = [255, 0, 0]

    c1, c2, c3 = st.columns(3)
    c1.image(red_overlay, caption="Detected change (red) on 2026 image")
    c2.image(mask * 255, caption="Change mask")
    c3.image(lease_view, caption="Blue = lease | Yellow = change inside | Red = outside lease")
else:
    st.write("Click **Run Change Analysis** to compare 2022 and 2026.")