import os
import threading
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from ml.inference.engine import inspect

os.environ.setdefault("PATCHCORE_WEIGHTS", "weights/patchcore.pt")

@st.cache_resource
def inference_lock():
    return threading.Lock()

st.set_page_config(page_title="VISION-X inspection")
st.title("VISION-X")
st.subheader("Inspect a commutator surface")
upload = st.file_uploader("Upload a surface photo, or try the sample below", type=["jpg", "jpeg", "png", "webp"])
if upload is not None and upload.size > 10 * 1024**2:
    st.error("Choose an image under 10 MiB.")
    st.stop()
source = upload if upload is not None else Path("examples/surface.jpg")
try:
    with Image.open(source, formats=["JPEG", "PNG", "WEBP"]) as opened:
        if opened.width * opened.height > 16_000_000:
            st.error("Choose an image under 16 megapixels.")
            st.stop()
        image = ImageOps.exif_transpose(opened).convert("RGB")
except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
    st.error("Choose a readable JPEG, PNG or WebP.")
    st.stop()

st.image(image, caption="Original surface")
heatmap = st.checkbox("Include PatchCore anomaly heatmap")
if st.button("Run inspection", type="primary"):
    with st.spinner("Inspecting the surface…"), inference_lock():
        result, marked, heat = inspect(image, use_anomaly=heatmap)
    st.subheader(f"Inspection result: {result['status']}")
    st.write(f"YOLO11n flagged {len(result['defects'])} region(s).")
    st.image(marked, caption="YOLO11n detection")
    if heat is not None:
        st.image(heat, caption="PatchCore anomaly heatmap")
