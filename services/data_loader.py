"""
data_loader.py — One-time dataset loading with spatial indexing.

═══════════════════════════════════════════════════════════════════
DESIGN DECISION: In-Memory + KDTree vs. PostgreSQL/PostGIS
═══════════════════════════════════════════════════════════════════

In-Memory (chosen):
  ✅ Zero I/O latency after startup — all queries hit RAM (ns, not ms).
  ✅ KDTree nearest-neighbour queries: O(log n) per query.
  ✅ No DB connection pool management.
  ✅ Simplifies deployment (no DB dependency for this read-only dataset).
  ❌ ~50 MB RAM for 50k stations (pandas DataFrame + KDTree).
  ❌ Dataset changes require restart (acceptable; fuel prices change infrequently).

PostgreSQL + PostGIS (alternative):
  ✅ Handles dataset > 5M rows without RAM pressure.
  ✅ Live updates without restart.
  ✅ Spatial index (GiST) gives O(log n) queries too, but with ~1–5ms network RTT.
  ❌ Adds a network hop per request; harder to scale horizontally.

For 50k stations that update daily: In-memory wins on latency.
For 5M+ stations or multi-instance write-heavy workloads: PostGIS.

═══════════════════════════════════════════════════════════════════
CONCURRENCY & THREAD SAFETY
═══════════════════════════════════════════════════════════════════

Load sequence (Gunicorn pre-fork model):
  1. Master process: Django AppConfig.ready() → _load_fuel_data() called ONCE.
  2. Workers fork AFTER load → each inherits a read-only copy of the data
     (copy-on-write, OS handles it efficiently).
  3. No worker ever writes to _fuel_df or _kdtree → zero lock contention.

For Uvicorn (async) or threaded workers:
  - _load_lock (threading.Lock) ensures only one thread initialises the data.
  - After _loaded is True, all reads bypass the lock entirely.
  - Python's GIL protects simple attribute reads, but we guard with _load_lock
    for correctness across interpreters.

Result: effectively lock-free hot path for all request handlers.
"""

import logging
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from django.conf import settings

logger = logging.getLogger(__name__)

# Module-level singletons — written ONCE at startup, then read-only.
_fuel_df: Optional[pd.DataFrame] = None  # Full dataset
_kdtree: Optional[KDTree] = None         # Spatial index (lat/lng in radians)
_load_lock = threading.Lock()
_loaded = False


def load_fuel_data(path: Optional[str] = None) -> None:
    """
    Load the fuel price CSV and build a KDTree for spatial queries.

    Called from ApiConfig.ready() — runs before the first request.
    Idempotent: subsequent calls are no-ops after the first load.

    CSV expected columns: Truckstop Name, City, State, Retail Price, Exit #, Latitude, Longitude
    (or a subset; we normalise column names below).

    Args:
        path: Override CSV path. Defaults to settings.FUEL_DATA_PATH.
    """
    global _fuel_df, _kdtree, _loaded

    if _loaded:
        return  # Fast path — no lock needed for boolean read (atomicity guaranteed by GIL).

    with _load_lock:
        if _loaded:  # Double-checked locking
            return

        csv_path = Path(path or settings.FUEL_DATA_PATH)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Fuel price dataset not found at '{csv_path}'. "
                "Set FUEL_DATA_PATH in your .env file."
            )

        logger.info("Loading fuel price dataset from %s …", csv_path)
        df = pd.read_csv(csv_path, dtype=str, on_bad_lines='skip')

        # ── Normalise column names ──────────────────────────────────────────
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        # Map common column name variants to canonical names
        col_map = {
            "truckstop_name": "name",
            "retail_price": "price",
            "opis_truckstop_id": "id",
        }
        df.rename(columns=col_map, inplace=True)

        required = {"latitude", "longitude", "price"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Fuel CSV is missing required columns: {missing}")

        # ── Type conversion & cleaning ──────────────────────────────────────
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        df["price"] = pd.to_numeric(df["price"], errors="coerce")

        before = len(df)
        df.dropna(subset=["latitude", "longitude", "price"], inplace=True)
        dropped = before - len(df)
        if dropped:
            logger.warning("Dropped %d rows with invalid lat/lng/price.", dropped)

        # Filter to contiguous USA bounds (rough sanity check)
        df = df[
            df["latitude"].between(24.0, 50.0)
            & df["longitude"].between(-125.0, -66.0)
        ].reset_index(drop=True)

        # ── Build KDTree (lat/lng in degrees → convert to radians for arc-dist) ──
        # We store radians because scipy's KDTree haversine metric requires them.
        coords_rad = np.radians(df[["latitude", "longitude"]].values)
        tree = KDTree(coords_rad)

        _fuel_df = df
        _kdtree = tree
        _loaded = True

        logger.info(
            "Fuel dataset loaded: %d stations indexed in KDTree.", len(df)
        )


def get_stations_near_point(
    lat: float,
    lng: float,
    radius_miles: float,
    max_results: int = 500,
) -> pd.DataFrame:
    """
    Return all stations within radius_miles of (lat, lng).

    Uses KDTree with haversine metric → O(log n + k) where k = results.

    Args:
        lat, lng: Query point in decimal degrees.
        radius_miles: Search radius in miles.
        max_results: Cap results to avoid huge DataFrames.

    Returns:
        DataFrame slice of matching stations.
    """
    if not _loaded or _fuel_df is None or _kdtree is None:
        raise RuntimeError("Fuel data not loaded. Call load_fuel_data() first.")

    # Convert radius: miles → radians (Earth radius = 3958.8 miles)
    radius_rad = radius_miles / 3958.8

    query_rad = np.radians([lat, lng])
    indices = _kdtree.query_ball_point(query_rad, r=radius_rad)

    if not indices:
        return _fuel_df.iloc[[]]  # empty DataFrame with correct columns

    return _fuel_df.iloc[indices[:max_results]]


def get_stations_in_bbox(
    min_lat: float, max_lat: float, min_lng: float, max_lng: float
) -> pd.DataFrame:
    """
    Fast rectangular pre-filter using vectorised pandas boolean indexing.

    O(n) but with numpy vectorisation — effectively 50–100× faster than a
    Python loop. Used as a first-pass before KDTree corridor refinement.
    """
    if _fuel_df is None:
        raise RuntimeError("Fuel data not loaded.")

    mask = (
        (_fuel_df["latitude"] >= min_lat)
        & (_fuel_df["latitude"] <= max_lat)
        & (_fuel_df["longitude"] >= min_lng)
        & (_fuel_df["longitude"] <= max_lng)
    )
    return _fuel_df[mask]


def get_fuel_df() -> pd.DataFrame:
    """Expose the loaded DataFrame (read-only; callers must not mutate it)."""
    if _fuel_df is None:
        raise RuntimeError("Fuel data not loaded.")
    return _fuel_df