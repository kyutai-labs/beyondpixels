"""Data files shipped with the engine.

PROFILE   the fitted world profile every named world builds on
STATS     the merged statistics of the Rocket Science corpus its ball and field were fitted from
CAR_FIT   the car physics measured on recorded Rocket Science matches (scripts/fit_rolesynth_car.py)
          (`rlsynth fit` reproduces PROFILE from STATS and CAR_FIT)
"""

from pathlib import Path

ASSETS = Path(__file__).resolve().parent
PROFILE = str(ASSETS / "profile.json")
STATS = str(ASSETS / "stats_merged.json")
CAR_FIT = str(ASSETS / "car_fit.json")
