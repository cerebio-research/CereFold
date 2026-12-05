"""Paths used only by the standalone scoring compatibility helpers."""
import os
from pathlib import Path

ROOT = Path(os.environ['CEREFOLD_ROOT']).resolve()
DATA = Path(os.environ.get('CEREFOLD_DATA_ROOT', ROOT / 'data')).resolve()


def scenario_data_dir(name):
    return DATA / name
