"""Examples definitions"""

from dataclasses import dataclass
from typing import Dict, Optional

from enum import Enum

from ecradoff.ecrad.satellites import Sensor, Satellite, \
    MODIS_01, METEOSAT11

from ecradoff.ecrad.expsetup import ExperimentType, ExperimentSetup


EXAMPLES : Dict[str, ExperimentSetup] = {
    "01" : ExperimentSetup(
        exp_type = ExperimentType.FLOTSAM,

        grid = "N48",
        date = "2017-01-21",

        nml_templ_file = "config_flotsam_template.nam",
        nml_to_pop = None,
        nml_to_update = None,

        sensor = MODIS_01,
        satellite = METEOSAT11
        ),
    "02" : ExperimentSetup(
        exp_type = ExperimentType.FLOTSAM,

        grid = "O200",
        date = "2017-01-21",

        nml_templ_file = "config_flotsam_template.nam",
        nml_to_pop = None,
        nml_to_update = None,

        sensor = MODIS_01,
        satellite = METEOSAT11
        ),
}

