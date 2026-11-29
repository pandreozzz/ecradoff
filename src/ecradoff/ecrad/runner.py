"""Running support for ecRad"""
import os

from typing import Optional, List
from enum import Enum

import xarray as xr

from ecradoff.interp.wrapper import GriddedProfile, GriddedArray
from ecradoff.main.config import HOR_DIM_1D
from ecradoff.ecrad.packer import EcradNamelist

class EcradRunner:

    class RunState(Enum):
        NOT_READY = 0
        READY = 1
        SUCCESS = 2
        FAIL = 3

    ADDIT_DIAGS_DEFAULT = [
        "lsm", "tcc"
    ]

    def __init__(self, ecrad_dset : GriddedProfile,
                 label : str,
                 namelist : EcradNamelist,
                 outdir : Optional[str] = None,
                 rundir : Optional[str] = None,
                 temporary_runsubdir : bool = True,
                 use_sparse_zeroza : bool = False
                 ) -> None:
        """
        Initialize the ecRad runner.

        Parameters
        ----------
        ecrad_dset : GriddedProfile
            Input dataset for ecRad.
        label : str
            Label for this run.
        namelist : EcradNamelist
            ecRad namelist.
        outdir : str
            Output directory.
        rundir : str, optional
            Run directory. Defaults to temp if not set.
        temporary_runsubdir : bool
            Whether to use a temporary subdir in rundir.
        use_sparse_zeroza : bool
            Whether to mask near-zero zenith angles.

        """
        import os

        self.dset = ecrad_dset
        self.use_sparse_zeroza = use_sparse_zeroza

        self.namelist = namelist
        self.namelist.update({})

        if outdir is not None and not os.path.exists(outdir):
            raise ValueError(f"Could not find outdir {outdir}")

        self.outdir = outdir

        if rundir is None:
            rundir = os.environ["TMPDIR"] if "TMPDIR" in os.environ else "/tmp"

        if not os.path.exists(rundir):
            raise ValueError(f"Could not find rundir {rundir}, please specify a valid path")

        if temporary_runsubdir:
            import tempfile
            self.rundir = tempfile.mkdtemp(dir=rundir, prefix="ecrad_")
        else:
            self.rundir = rundir

        print(f"Running directory: {self.rundir}")

        self.infile = os.path.join(self.rundir, f"ecrad_input_{label}.nc")
        self.outfile = os.path.join(self.rundir, f"ecrad_output_{label}.nc")
        self.namfile = os.path.join(self.rundir, f"ecrad_namelist_{label}.nam")
        self.ecrad_bin = os.path.join(self.rundir, "ecrad")
        self.ecrad_data = os.path.join(self.rundir, "data")

        self.state  = self.RunState.NOT_READY
        self.stdout = ""
        self.stderr = ""

    def populate_rundir(self, force : bool = False):
        """Populates the running directory"""
        from ecradoff.main.config import ECRAD_BIN, ECRAD_DATA_DIR

        if force and os.path.exists(self.infile):
            os.remove(self.infile)
        if self.use_sparse_zeroza:
            mask = self.dset.profile.array["cos_solar_zenith_angle"] < 1.e-2
            if "cos_sensor_zenith_angle" in self.dset.profile.array:
                mask = mask | (self.dset.profile.array["cos_sensor_zenith_angle"] < 1.e-2)
            # if mask is all True, keep one column
            if mask.all():
                print("Warning: this scene is all black. Keeping one column for processing")
                mask.iloc[{HOR_DIM_1D: 0}] = False

            inp_dset = self.dset.profile.array.map(
                lambda x: x.where(~mask)
                if set(mask.dims).issubset(set(x.dims))
                else x
            ).dropna(dim=HOR_DIM_1D)
        else:
            inp_dset = self.dset.profile.array

        inp_dset.to_netcdf(
            self.infile,
            format="NETCDF4_CLASSIC"
        )

        if force and os.path.exists(self.namfile):
            os.remove(self.namfile)
        self.namelist.write_to(self.namfile)

        if force and os.path.exists(self.ecrad_bin):
            os.remove(self.ecrad_bin)
        os.symlink(ECRAD_BIN, self.ecrad_bin)

        if force and os.path.exists(self.ecrad_data):
            os.remove(self.ecrad_data)
        os.symlink(ECRAD_DATA_DIR, self.ecrad_data)

        self.state = self.RunState.READY

    def destroy_rundir(self):
        import shutil

        if os.path.exists(self.rundir):
            shutil.rmtree(self.rundir)

    def run(self, num_threads : Optional[int]):
        """Run ecRad with current setup.

        shell : bool
            Whether to run in shell mode.
        """
        import subprocess
        from ecradoff.main.config import ECRAD_BIN

        if self.state.value < self.RunState.READY.value:
            self.populate_rundir()

        cmd = [ECRAD_BIN, self.namfile, self.infile, self.outfile]

        env = os.environ.copy()
        if num_threads is not None:
            env["OMP_NUM_THREADS"] = str(num_threads)

        result = subprocess.run(cmd, shell=False, capture_output=True,
                                text=True, cwd=self.rundir, env=env)

        self.stdout = result.stdout
        self.stderr = result.stderr

        if result.returncode != 0:
            print(result.stderr, flush=True)
            self.state = self.RunState.FAIL
            raise RuntimeError(f"ecrad run failed with return code {result.returncode}")

        if not os.path.exists(self.outfile):
            self.state = self.RunState.FAIL
            raise RuntimeError("Output file not found")

        print(f"[SUCCESS] ecrad run completed.", flush=True)
        self.state = self.RunState.SUCCESS

    def get_output(self, fill_value : float = 0,
                   additional_diagnostics : List[str] = ADDIT_DIAGS_DEFAULT,
                   radiance2reflectance : bool = True
                   ) -> Optional[GriddedArray]:
        """Returns the output of the ecRad run as a GriddedArray

        Parameters
        ----------
        fill_value : float
            Value to fill missing data with, ignored if not using sparse zeroza.
        additional_diagnostics : List[str]
            Extra diagnostics to include from the input dataset. Default is a predefined list (ADDIT_DIAGS_DEFAULT)
        radiance2reflectance : bool
            Whether to convert radiance to reflectance.

        Returns
        -------
        GriddedArray or None
            The output as a GriddedArray or None on failure.
        """

        if self.state.value < self.RunState.SUCCESS.value:
            print(f"Cannot get output before running. Current state: {self.state}")
            return None

        if self.state == self.RunState.FAIL:
            print("Cannot get output of a failed run")
            return None

        ds = xr.open_dataset(self.outfile)
        # This is ecrad-specific
        ds = ds.rename(column="col")

        # Inherit coordinates from input dataset
        orig_dataset = self.dset.profile.array

        if self.use_sparse_zeroza:
            print("Using sparse zeroza")
            in_coords = xr.open_dataset(self.infile)[HOR_DIM_1D]
            ds = ds.assign_coords({HOR_DIM_1D: in_coords})
            print(ds.sizes[HOR_DIM_1D])
            print(orig_dataset.sizes[HOR_DIM_1D])
            ds = ds.map(
                lambda var: var.reindex({HOR_DIM_1D: orig_dataset[HOR_DIM_1D]},
                                        fill_value=fill_value)
                if HOR_DIM_1D in ds.dims else var
            )
            print(ds.sizes[HOR_DIM_1D])

        for c in orig_dataset.coords:
            print(c)
            try:
                ds = ds.assign_coords({c: orig_dataset[c]})
            except Exception as exc:
                print(f"Could not assign coord {c}: {exc}")

        # Handle wavelengths
        for v in ["wavenumber1_sw", "wavenumber2_sw"]:
            if v in ds:
                newv = v.replace("wavenumber", "wavelength")
                ds[newv] = ds[v].assign_attrs(
                    units = "m",
                    long_name = ds[v].attrs["long_name"].replace(
                        "wavenumber", "wavelength"
                    ).replace(
                        "Lower", "Upper"
                    ).replace(
                        "Upper", "Lower"
                    )
                )
                ds[newv] = 1.e7/ds[newv] # Convert cm-1 to nm
                ds = ds.set_coords([v, newv])
            if "wavelength1_sw" and "wavelength2_sw" in ds:
                ds["wl"] = (ds["wavelength1_sw"] + ds["wavelength2_sw"])/2
                ds["wl"] = ds["wl"].assign_attrs(
                    units = "nm",
                    long_name = "Central wavelength"
                )
                ds = ds.set_coords("wl")

        # Convert radiances to reflectances if needed
        if radiance2reflectance:
            import numpy as np
            for v in ds.data_vars.keys():
                if "radiance_sw" in str(v):
                    newv = str(v).replace("radiance_sw", "reflectance")
                    ds[v] = np.pi*ds[v].assign_attrs(
                        units = "1",
                        long_name = ds[v].attrs["long_name"].replace(
                            "radiance", "reflectance"
                        )
                    )
                    ds = ds.rename({v: newv})

        # Additional diagnostics
        for var in additional_diagnostics:
            if var in orig_dataset:
                ds[var] = orig_dataset[var]

        return GriddedArray(array=ds)

    def close(self):
        """Clean up workdir, release memory"""
        import shutil

        if os.path.exists(self.rundir):
            shutil.rmtree(self.rundir, ignore_errors=True)
        if hasattr(self, "dset"):
            del self.dset