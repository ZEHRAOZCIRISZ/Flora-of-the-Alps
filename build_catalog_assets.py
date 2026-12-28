"""Build everything the catalogue needs: 3D model files + thumbnails.

    python build_catalog_assets.py [--force]
"""
import sys
from plants_data import PLANTS
from catalog_lib import make_thumb
from export_models import export_plant

force = '--force' in sys.argv
for p in PLANTS:
    export_plant(p, force)
    make_thumb(p, force)
    print('ok', p['plate'], p['latin'])
