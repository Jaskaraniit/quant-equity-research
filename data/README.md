# Data

**The input data is not included in this repository.** `Stocks_data.pdf` and the other source files
are not redistributed because their original vendor and licence are not recorded in the project files, and the
price table appears to be a terminal export (Bloomberg-style `XXX IS Equity` tickers and `#N/A N/A` cells), a
format whose redistribution is normally restricted. This applies equally to the CSVs derived from the PDFs, which
contain the same numbers; they are git-ignored for the same reason. The SHA-256 checksums of the original files
are kept in `raw/SHA256SUMS.txt` so that anyone holding the files can confirm they are the ones used here.

## Files used by the project

| File (place in `data/raw/`) | Content | Used by |
|---|---|---|
| `Stocks_data.pdf` | 720-page PDF with a text layer: daily closing prices, 1 Jan 2009 to 30 Dec 2022 (3,652 rows), 50 stocks plus the NIFTY index, printed as a wide table in 9 column blocks | `scripts/00_ingest_raw.py` (exact text extraction, no OCR) |
| `rr.pdf` | 76-page scanned PDF (no text layer): factor file with `Date`, `MF` (market factor, % per day) and `RF` (risk-free rate, % accrued per calendar day) | `scripts/00_ingest_raw.py` (two independent OCR passes) |
| `as.pdf` | Project brief | not used as data |

Checksums (also in `raw/SHA256SUMS.txt`):

```
9ab56a372d5a260dbfa8299e28da73444f8b9a381b006e0b5568b2d38b8e3101  Stocks_data.pdf
4675adc7824f63d4a3537be6b9ce1699a433a9ba0c3f83af4dbcee06be510782  rr.pdf
0dd2853a6ada1900d055d97fec18eddbe09fa236b225405329a261e72ec41783  as.pdf
```

## Rebuilding the derived inputs

1. Place `Stocks_data.pdf` and `rr.pdf` in `data/raw/`, then from the repository root:
   `sha256sum -c --ignore-missing data/raw/SHA256SUMS.txt`
2. Install the system tools used by the ingestion step: `poppler-utils` (`pdftotext`, `pdftoppm`) and `tesseract-ocr`.
3. `python scripts/00_ingest_raw.py` writes `data/raw/stocks_prices_from_pdf.csv` (index `Date`, 50 stock columns plus
   `NIFTY`) and the two OCR outputs `factor_ocr_passA.csv` and `factor_ocr_passB.csv`.
   Arguments `stocks`, `A` or `B` run a single part. Each OCR pass takes several minutes.
4. `python scripts/01_data_audit.py` reconciles the two OCR passes into `data/processed/factor_reconciled.csv`
   (`Date`, `MF`, `RF`) and writes `report/DATA_AUDIT.md` and `results/data_audit/`.

From step 02 onward the pipeline reads only `data/raw/stocks_prices_from_pdf.csv` and
`data/processed/factor_reconciled.csv`.

## Data-quality caveats (details in `report/DATA_AUDIT.md`)

- The original factor CSV was not available. Every `MF`/`RF` value comes from OCR of a scan; two passes agree on
  99.94% of cells and the four disagreements were resolved against the page images. An error made identically by
  both passes cannot be excluded.
- Dividend treatment of the prices is unknown; all returns are price returns.
- The 50 stocks are today's NIFTY-50 constituents, so all results are conditional on survivors.
