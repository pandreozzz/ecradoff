"""The experiment setup"""
import os

from enum import Enum
from dataclasses import dataclass
from typing import Dict, Optional
from ecradoff.ecrad.satellites import Sensor, Satellite

class ExperimentType(Enum):
    FLOTSAM = 1
    FLUX = 2

class LiquidReType(Enum):
    MARTIN2000 = 2
    ACTIVLUT   = 3

class LandSurfaceAlbedo(Enum):
    GRAY = 1
    SPECTRAL = 2


@dataclass
class ExperimentSetup:
    exp_type: ExperimentType
    grid: str
    date: str
    nml_templ_file: str
    nml_to_pop: Optional[Dict]
    nml_to_update: Optional[Dict]
    sensor: Optional[Sensor]
    satellite: Optional[Satellite]
    liquid_re_type: LiquidReType = LiquidReType.MARTIN2000
    land_surf_alb: LandSurfaceAlbedo = LandSurfaceAlbedo.GRAY

    @property
    def nml_template_path(self):
        from ecradoff.main.config import NMLIST_DIR
        return os.path.join(NMLIST_DIR, self.nml_templ_file)
