"""Eichhornia (water hyacinth) detection website.

Upload a lake photo -> predicted class, confidence, mask or box, pixel measurements,
coverage, plus a water-quality reference dashboard and an optional correlation tab.
"""
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

MODEL_PATH = "best.pt"
WATER_FILE = "water_quality.xlsx"
PAIRED_FILE = "paired_data.xlsx"
PARAMS = ["DO", "pH", "BOD", "COD", "Nitrate_N", "Phosphate", "Turbidity", "Temperature"]


# ----------------------------------------------------------------------------
# Image analysis
# ----------------------------------------------------------------------------
def analyse(img_rgb, result, cm_per_px=0.0):
    """Return (union_mask, overlay_image, rows, mode).

    mode is "segmentation" when the model returned masks, "boxes" when it returned
    boxes only, and "none" when nothing was detected. Measurements are in pixels.
    """
    H, W = img_rgb.shape[:2]
    union = np.zeros((H, W), np.uint8)
    rows = []
    n = 0 if result.boxes is None else len(result.boxes)
    if n == 0:
        return union, img_rgb.copy(), rows, "none"

    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy().astype(int)
    xyxy = result.boxes.xyxy.cpu().numpy()
    has_masks = result.masks is not None and len(result.masks.xy) == n
    mode = "segmentation" if has_masks else "boxes"

    colored = img_rgb.copy()
    to_draw = []
    for i in range(n):
        name = result.names[int(clss[i])]
        conf_pct = float(confs[i]) * 100
        m = np.zeros((H, W), np.uint8)
        if has_masks:
            poly = result.masks.xy[i]
            if len(poly) < 3:
                continue
            pts = np.round(poly).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
        else:
            x1, y1, x2, y2 = np.round(xyxy[i]).astype(int)
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
            m[y1:y2, x1:x2] = 1
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.int32)
        area = int(m.sum())
        if area == 0:
            continue
        union = np.maximum(union, m)
        colored[m == 1] = (0, 255, 0)

        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter = float(sum(cv2.arcLength(c, True) for c in cnts))
        x, y, w, h = cv2.boundingRect(pts)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        to_draw.append((x, y, w, h, f"{name} {conf_pct:.1f}%"))

        row = {
            "plant_no": len(rows) + 1,
            "predicted_class": name,
            "confidence_percent": round(conf_pct, 1),
            "width_px": int(w),
            "height_px": int(h),
            "rotated_length_px": round(max(rw, rh), 1),
            "rotated_width_px": round(min(rw, rh), 1),
            "area_px2": area,
            "perimeter_px": round(perimeter, 1),
            "percent_of_image": round(area / (W * H) * 100, 2),
            "area_type": "mask" if has_masks else "box (upper bound)",
        }
        if cm_per_px and cm_per_px > 0:
            row["width_cm"] = round(w * cm_per_px, 1)
            row["height_cm"] = round(h * cm_per_px, 1)
            row["area_cm2"] = round(area * cm_per_px ** 2, 1)
        rows.append(row)

    overlay = cv2.addWeighted(img_rgb, 0.55, colored, 0.45, 0)
    scale = max(0.5, W / 1500)
    thick = max(1, int(W / 600))
    for (x, y, w, h, label) in to_draw:
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 0, 0), thick)
        cv2.putText(overlay, label, (x, max(y - 8, int(20 * scale))),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 0), thick)
    if not rows:
        mode = "none"
    return union, overlay, rows, mode


# ----------------------------------------------------------------------------
# Water-quality data
# ----------------------------------------------------------------------------
@st.cache_data
def load_water(path):
    """Read the KSPCB extract. BDL / NA text is kept for display; *_num columns are numbers."""
    xl = pd.ExcelFile(path)
    sheet = "Numeric_For_Analysis" if "Numeric_For_Analysis" in xl.sheet_names else xl.sheet_names[0]
    wq = xl.parse(sheet)
    wq = wq.drop(columns=[c for c in ["index", "Unnamed: 0"] if c in wq.columns])
    return add_date_and_numbers(wq)


def add_date_and_numbers(wq):
    wq = wq.copy()
    year = pd.to_numeric(wq["Year"], errors="coerce").astype("Int64").astype(str)
    text = wq["Month"].astype(str).str.strip() + " " + year
    d_long = pd.to_datetime(text, format="%B %Y", errors="coerce")
    d_short = pd.to_datetime(text, format="%b %Y", errors="coerce")
    wq["Date"] = d_long.fillna(d_short)
    for p in PARAMS:
        if p in wq.columns:
            # "BDL", "NA" and values like "0.2(BDL)" become empty, never zero.
            wq[p + "_num"] = pd.to_numeric(wq[p], errors="coerce")
    return wq


def spearman_table(df, target, params, min_pairs=5):
    from scipy.stats import spearmanr
    out = []
    for p in params:
        s = df[[target, p]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(s) >= min_pairs and s[p].nunique() > 1 and s[target].nunique() > 1:
            r, pv = spearmanr(s[target], s[p])
            out.append({"parameter": p, "n_pairs": len(s),
                        "spearman_rho": round(float(r), 3), "p_value": round(float(pv), 4)})
        else:
            out.append({"parameter": p, "n_pairs": len(s),
                        "spearman_rho": None, "p_value": None})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# Streamlit pages
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    from ultralytics import YOLO
    return YOLO(MODEL_PATH)


def water_context(coverage_pct):
    if not os.path.exists(WATER_FILE):
        return
    wq = load_water(WATER_FILE)
    ok = wq.dropna(subset=["Date"])
    if ok.empty:
        return
    with st.expander("Environmental context: KSPCB reference data (NOT measured at this photo)"):
        st.warning("This lake-water record was not taken where or when your photo was taken. "
                   "It is shown only as reference, and one photo cannot establish a relationship "
                   "between water quality and hyacinth cover.")
        lake = st.selectbox("Lake", sorted(ok["Lake"].dropna().unique()), key="ctx_lake")
        sub = ok[ok["Lake"] == lake].sort_values("Date")
        label = sub["Date"].dt.strftime("%B %Y").tolist()
        pick = st.selectbox("Month", label, key="ctx_month")
        row = sub[sub["Date"].dt.strftime("%B %Y") == pick].iloc[0]
        show = {p: row[p] for p in PARAMS if p in sub.columns}
        show["Detected hyacinth coverage in your photo (%)"] = round(coverage_pct, 2)
        st.table(pd.DataFrame(show, index=["value"]).T.astype(str))


def page_detect():
    if not os.path.exists(MODEL_PATH):
        st.error("Model file best.pt was not found. Put it in the same folder as app.py.")
        return
    model = load_model()

    left, right = st.columns([2, 1])
    with right:
        conf = st.slider("Minimum confidence", 0.05, 0.95, 0.25, 0.05)
        cm_per_px = st.number_input("Optional: centimetres per pixel (0 = not calibrated)",
                                    min_value=0.0, value=0.0, step=0.01, format="%.4f")
    with left:
        up = st.file_uploader("Upload a lake photograph", type=["jpg", "jpeg", "png"])
    if up is None:
        return

    pil = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
    img_rgb = np.array(pil)
    H, W = img_rgb.shape[:2]
    with st.spinner("Detecting Eichhornia..."):
        result = model.predict(pil, conf=conf, verbose=False)[0]
    union, overlay, rows, mode = analyse(img_rgb, result, cm_per_px)

    if mode == "none":
        st.warning("No Eichhornia detected at this confidence level. "
                   "Lower the minimum confidence, or the photo may not contain the plant.")
        st.image(img_rgb, caption="Uploaded image")
        return

    total = int(union.sum())
    coverage = total / (W * H) * 100
    best = max(r["confidence_percent"] for r in rows)
    cov_label = "Coverage" if mode == "segmentation" else "Coverage (box upper bound)"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Predicted class", rows[0]["predicted_class"])
    c2.metric("Highest confidence", f"{best:.1f}%")
    c3.metric("Detections", len(rows))
    c4.metric(cov_label, f"{coverage:.2f}%")
    c5.metric("Area (px2)", f"{total:,}")
    st.caption(f"Image size: {W} x {H} px | Image area: {W * H:,} px2")
    st.caption("Confidence is the model's score for each detection. It is not a calibrated "
               "probability, so treat it as a ranking of how sure the model is.")

    if mode == "boxes":
        st.info("This model outputs bounding boxes only. Areas and coverage are therefore an "
                "UPPER BOUND, because a box also contains water and gaps. Train on polygon "
                "masks to get true masks.")

    a, b, c = st.columns(3)
    a.image(img_rgb, caption="Uploaded image")
    b.image(overlay, caption="Detection overlay")
    c.image(union * 255, caption="Segmentation mask" if mode == "segmentation"
            else "Box coverage (upper bound)", clamp=True)

    df = pd.DataFrame(rows)
    st.subheader("Measurements (pixels)")
    st.dataframe(df)
    st.download_button("Download measurements (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "measurements.csv", "text/csv")
    if not (cm_per_px and cm_per_px > 0):
        st.info("Values are in pixels. Centimetres are only valid with a real calibration at "
                "the same distance as the plants.")
    water_context(coverage)


def page_water():
    st.subheader("Bengaluru lake water-quality reference data (KSPCB)")
    st.warning("Source: Karnataka State Pollution Control Board monthly lake reports. "
               "This is Bengaluru data and is not paired with uploaded photos.")
    if not os.path.exists(WATER_FILE):
        st.info("Put water_quality.xlsx next to app.py to show this dashboard.")
        return
    wq = load_water(WATER_FILE)
    if not {"Month", "Year", "Lake"}.issubset(wq.columns):
        st.error("water_quality.xlsx needs the columns Month, Year and Lake.")
        return
    lake = st.selectbox("Lake", sorted(wq["Lake"].dropna().unique()))
    sub = wq[wq["Lake"] == lake].sort_values("Date")
    avail = [p for p in PARAMS if p + "_num" in sub.columns and sub[p + "_num"].notna().any()]
    chosen = st.multiselect("Parameters", avail, default=avail[:3])
    dated = sub.dropna(subset=["Date"])
    if chosen and not dated.empty:
        st.line_chart(dated.set_index("Date")[[p + "_num" for p in chosen]]
                      .rename(columns=lambda c: c.replace("_num", "")))
    undated = len(sub) - len(dated)
    if undated:
        st.caption(f"{undated} row(s) have no year in the source extract and are not plotted.")
    st.dataframe(sub.drop(columns=["Date"] + [c for c in sub.columns if c.endswith("_num")]))
    st.caption("BDL = below detection limit. Empty = not available in the report. "
               "Neither is treated as zero.")


def page_correlation():
    st.subheader("Hyacinth cover vs water quality")
    st.warning("Correlation does not prove causation. Nutrients feed hyacinth, and a dense mat "
               "also lowers oxygen, so the effect runs both ways. Season, rain and sewage "
               "inflow affect both.")
    if not os.path.exists(PAIRED_FILE):
        st.info("No paired_data.xlsx found. A valid analysis needs one row per lake and month, "
                "with measured hyacinth coverage and water quality from the SAME lake and "
                "month: columns Lake, Month, Year, hyacinth_coverage_percent, DO, pH, BOD, "
                "COD, Nitrate_N, Phosphate. Photos and water samples from different lakes "
                "or different years cannot be paired.")
        return
    df = pd.read_excel(PAIRED_FILE)
    if "hyacinth_coverage_percent" not in df.columns:
        st.error("paired_data.xlsx needs a column named hyacinth_coverage_percent.")
        return
    params = [p for p in PARAMS if p in df.columns]
    table = spearman_table(df, "hyacinth_coverage_percent", params)
    st.dataframe(table)
    if table["n_pairs"].max() < 5:
        st.warning("Fewer than 5 lake-month pairs: no correlation is reported.")
    st.dataframe(df)


def main():
    st.set_page_config(page_title="Eichhornia Detector", layout="wide")
    st.title("Eichhornia (Water Hyacinth) Detection and Measurement")
    t1, t2, t3 = st.tabs(["Detect and measure", "Water-quality dashboard", "Correlation"])
    with t1:
        page_detect()
    with t2:
        page_water()
    with t3:
        page_correlation()


if __name__ == "__main__":
    main()
