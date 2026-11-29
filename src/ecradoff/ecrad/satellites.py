"""Satellite / Sensors definitions"""

from dataclasses import dataclass
from typing import Optional

from ecradoff.main.localtypes import NumberOrArray


@dataclass
class Sensor:
    """Map sensor to ecckd definitions"""
    name: str
    ecckd_file: str

@dataclass
class Satellite:
    """Define a satellite."""
    name: str
    geostationary: bool
    altitude_m: float
    lon_deg: Optional[NumberOrArray]
    lat_deg: Optional[NumberOrArray]

MODIS_01 = Sensor(
    "MODIS",
    "ecckd-0.6_sw_climate_modis-8_spectral-definition.nc")

METEOSAT9 = Satellite(
    "METEOSAT9/MSG-2",
    True,
    35786e3,
    45.5,
    0.0
)

METEOSAT10 = Satellite(
    "METEOSAT10/MSG-3",
    True,
    35787e3,
    0.0,
    0.0
)

METEOSAT11 = Satellite(
    "METEOSAT11/MSG-4",
    True,
    35785e3,
    9.0,
    0.0
)

METESAT12 = Satellite(
    "METEOSAT12/MSG-5",
    True,
    35786e3,
    0.0,
    0.0
)

AQUA = Satellite(
    "EOS PM-1",
    False,
    705e3,
    None,
    None
)

TERRA = Satellite(
    "EOS AM-1",
    False,
    705e3,
    None,
    None
)