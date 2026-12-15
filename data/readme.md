# Data

The runnable synthetic calibration is in `configs/catalog.json`. The 5,000-row labelled training sample is `raw/price_volume_history_5000.csv`. No real business data is included.

Use `raw/` for local source files and `processed/` for local derived files. The synthetic CSV is tracked; other raw and processed files are ignored by Git.
Baseline units are packs sold per configured period; price and cost are currency units per pack.
Each product is a fixed pack, not a pack-size optimization model.
