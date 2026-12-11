"""Shared code for the OSCC regional classification project."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
DATASET_PATH = PROCESSED_DIR / "oscc.h5ad"
RESULTS_DIR = PROJECT_DIR / "results"

# The three labels the classifier predicts. "nc" (non-cancer) spots are excluded.
CLASSES = ["core", "edge", "transitory"]
