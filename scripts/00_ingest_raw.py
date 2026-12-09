"""
00_ingest_raw.py -- Convert the raw PDFs into machine-readable CSVs.

Stocks_data.pdf : has a text layer. It is a wide CSV printed in 9 column-blocks per
                  row-block; we reconstruct it deterministically (no OCR).
rr.pdf          : scanned images (no text layer). We OCR it TWICE with different
                  rasterisation / pre-processing, align cells by pixel position,
                  and write both passes. Reconciliation happens in the data audit.

Outputs (data/raw/):
    stocks_prices_from_pdf.csv
    factor_ocr_passA.csv, factor_ocr_passB.csv   (index = Date, cols = MF, RF; NaN = unreadable)
"""
import re, subprocess, sys, tempfile, glob, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")

# --------------------------------------------------------------------- stocks
def ingest_stocks():
    txt = subprocess.run(["pdftotext", "-layout", os.path.join(RAW, "Stocks_data.pdf"), "-"],
                         capture_output=True, text=True, check=True).stdout
    pages = txt.split("\f")[:720]
    n_cb = 9                                     # column blocks per row block
    n_rb = len(pages) // n_cb
    # header names, taken from the first row-block's 9 pages
    names = []
    for i in range(n_cb):
        lines = [l for l in pages[i].split("\n") if l.strip()]
        head = " ".join(l for l in lines[:2] if re.search(r"Equity|Index|Dates", l))
        names += re.findall(r"([A-Z0-9&\-]+) (?:IS Equity|Index)", head)
    assert len(names) == 51, names
    rows = []
    for rb in range(n_rb):
        parts = []
        for cb in range(n_cb):
            lines = [l for l in pages[rb * n_cb + cb].split("\n") if l.strip()]
            data = [l.replace("#N/A N/A", "nan").split() for l in lines
                    if not re.search(r"Equity|Index|Dates", l)]
            parts.append(data)
        n = len(parts[0])
        assert all(len(p) == n for p in parts), f"row-block {rb}: ragged column blocks"
        for r in range(n):
            row = list(parts[0][r])
            for cb in range(1, n_cb):
                row += parts[cb][r]
            rows.append(row)
    df = pd.DataFrame(rows, columns=["Date"] + names)
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    for c in names:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.set_index("Date")
    df.to_csv(os.path.join(RAW, "stocks_prices_from_pdf.csv"))
    print("stocks:", df.shape, df.index.min().date(), df.index.max().date())


# ------------------------------------------------------------------------ OCR
DISPLAY_W = 920.0                                  # coordinates below are in a 920px-wide layout
COLS = [(77, 196), (196, 315), (315, 434)]         # Date | MF | RF
TOP, BOTTOM_MARGIN = 80, 40
ROW_PITCH = 24.4                                   # display px between table rows


def _ocr_page(args):
    import pytesseract
    from PIL import Image
    path, mode = args
    im = Image.open(path).convert("L")
    W, H = im.size
    s = W / DISPLAY_W
    out = []
    for ci, (a, b) in enumerate(COLS):
        crop = im.crop((int(a * s) + 4, int(TOP * s), int(b * s) - 4, H - int(BOTTOM_MARGIN * s)))
        if mode == "B":                               # different preprocessing: binarise + 1.5x
            crop = crop.point(lambda p: 255 if p > 170 else 0)
            crop = crop.resize((int(crop.size[0] * 1.5), int(crop.size[1] * 1.5)))
            psm = 4
        else:                                         # pass A: 2x upscale only
            crop = crop.resize((crop.size[0] * 2, crop.size[1] * 2))
            psm = 6
        wl = "0123456789-" if ci == 0 else "0123456789.-E"
        cfg = f"--psm {psm} -c tessedit_char_whitelist={wl}"
        d = pytesseract.image_to_data(crop, config=cfg, output_type=pytesseract.Output.DICT)
        up = 2.0 if mode == "A" else 1.5
        cells = []
        for t, top, h, conf in zip(d["text"], d["top"], d["height"], d["conf"]):
            if t.strip() and float(conf) >= 0:
                yc_disp = ((top + h / 2) / up + TOP * s) / s       # back to display coordinates
                cells.append((yc_disp, t.strip()))
        out.append(cells)
    return path, out


def _align(page_results):
    """Group cells from the 3 columns into rows by vertical position."""
    recs = []
    for pidx, (path, cols) in enumerate(page_results):
        ys = sorted({round(y, 1) for col in cols for y, _ in col})
        # cluster y's within 8px
        clusters = []
        for y in ys:
            if clusters and y - clusters[-1][-1] < 8:
                clusters[-1].append(y)
            else:
                clusters.append([y])
        centers = [np.mean(c) for c in clusters]
        for cen in centers:
            row = {}
            for ci, col in enumerate(cols):
                near = [t for y, t in col if abs(y - cen) < 8]
                row[ci] = near[0] if near else None
            recs.append((pidx + 1, cen, row[0], row[1], row[2]))
    return pd.DataFrame(recs, columns=["page", "y", "date", "mf", "rf"])


def ingest_factor(mode, dpi):
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["pdftoppm", "-r", str(dpi), "-gray", "-png",
                        os.path.join(RAW, "rr.pdf"), os.path.join(td, "p")], check=True)
        files = sorted(glob.glob(os.path.join(td, "p-*.png")))
        with ProcessPoolExecutor(4) as ex:
            res = list(ex.map(_ocr_page, [(f, mode) for f in files]))
    tab = _align(res)
    tab = tab[tab["date"].astype(str).str.fullmatch(r"\d{2}-\d{2}-\d{4}")].copy()   # drops header rows
    tab["Date"] = pd.to_datetime(tab["date"], format="%d-%m-%Y", errors="coerce")
    tab["MF"] = pd.to_numeric(tab["mf"], errors="coerce")
    tab["RF"] = pd.to_numeric(tab["rf"], errors="coerce")
    tab = tab.dropna(subset=["Date"]).set_index("Date")[["MF", "RF", "page"]]
    tab.to_csv(os.path.join(RAW, f"factor_ocr_pass{mode}.csv"))
    print(f"factor pass {mode}: {len(tab)} rows, NaN MF={tab.MF.isna().sum()}, NaN RF={tab.RF.isna().sum()}")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("stocks", "all"):
        ingest_stocks()
    if step in ("A", "all"):
        ingest_factor("A", 200)
    if step in ("B", "all"):
        ingest_factor("B", 300)
