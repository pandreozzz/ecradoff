"""Pack the ecrad input dataset"""
import __future__

from typing import Optional

import xarray as xr
from typing import Any, Union, List, Dict, Optional
from ecradoff.aerodefs.optics import OpticsData

from ecradoff.ecrad.expsetup import ExperimentType, ExperimentSetup
from ecradoff.main.localtypes import FLOAT_DTYPE

from ecradoff.interp.wrapper import GriddedProfile

class EcradNamelist:
    def __init__(self,
                 nml_template_path : Optional[str] = "auto"
                 ):
        import f90nml
        """Handle the Ecrad Namelist

        Parameters
        ----------
        nml_template_path : str
            Path to nml template, defaults to "auto" to use a built-in one.
            Use None to start with an empty Namelist
        """
        import copy

        if nml_template_path == "auto":
            from ecradoff.main.config import get_nml_template_path
            nml_template_path = get_nml_template_path()

        self.template_path = nml_template_path
        if nml_template_path is not None:
            nml_template = f90nml.read(nml_template_path)
        else:
            nml_template = f90nml.Namelist()

        nml_out = copy.deepcopy(nml_template)

        self.namelist = nml_out

    def pop(self, vars_to_pop : Dict[str, Any]):
        """Pop vars from the namelist if present

        Parameters
        ----------
        vars_to_pop : dict
            Vars to remove
        """
        for section, vars in vars_to_pop.items():
            for var, val in vars.items():
                self.namelist[section].pop(var)

    def update(self, vars_to_update : Dict[str, Any]):
        """Update the namelist entry using a dictionary

        Parameters
        ----------
        vars_to_update : dict
            Vars to update in the namelist
        """
        def _recurse(query, tgt):
            for k, v in query.items():
                if isinstance(v, dict):
                    _recurse(v, tgt[k])
                else:
                    tgt[k] = v

        for k, v in vars_to_update.items():
            if isinstance(v, dict):
                _recurse(v, self.namelist[k])

    def write_to(self, path : str):
        """Write namelist to file

        Parameters
        ----------
        path : str
            Pat to file to write to
        """
        import f90nml
        with open(path, "w") as fnml:
            f90nml.write(self.namelist, fnml)

class DataPacker:
    def __init__(self,
                 exp_setup : Optional[ExperimentSetup] = None,
                 initialize : bool = True,
                 model_filepaths : Union[None, List[str], str] = None,
                 aerosol_files : Union[None, List[str], str] = None,
                 chunking : Union[None, str, Dict[str, int]] = "auto",
                 kwsel_model_fields : Optional[Dict[str, Any]] = None
                 ) -> None:
        """Initialize an ecRadOff DataPacker

        Parameters
        ----------
        exp_setup : ExperimentSetup
            Experiment setup object
        initialize : bool
            Whether to initialize the packer (default is True)
        model_filepaths : str or list of str
            Model files to load for the data packer, either a regexp or a list of filepaths
        aerosol_files : None, str or list of str
            Aerosol files to use, if any - otherwise climatological aeorosols are used
        chunking : None, str or dict
            How to chunk the data, default is "auto", which chunks by time dimension, if present
        """

        if not initialize:
            return

        if exp_setup is None:
            raise ValueError("exp_setup must be provided for initialization")

        if model_filepaths is None:
            raise ValueError("model_filepaths must be provided for initialization")

        from ecradoff.main import fetch
        from ecradoff.interp.wrapper import get_arraygriddesc

        self.exp_type = exp_setup.exp_type

        self.land_surf_alb = exp_setup.land_surf_alb
        self.liquid_re_type = exp_setup.liquid_re_type

        self.model_filepaths = model_filepaths
        print("Opening model fields", flush=True)
        self. model_fields = fetch.model_fields(self.model_filepaths, kwsel_fields=kwsel_model_fields)

        self.griddesc = get_arraygriddesc(self.model_fields.coords)

        self.clim_aerosols = aerosol_files is None

        if "time" not in self.model_fields:
            raise ValueError("Model fields must include time")

        print("Chunking data", flush=True)
        self.model_fields = self._chunk_data(
            self.model_fields,
            chunking=chunking)

        print("Interpolating aerosol climatology", flush=True)
        self.aerosol_optdata = self._get_aerosol_optdata()

        print("Getting GHG concentrations", flush=True)
        self.ghg_data = self._get_ghg()
        self.ecrad_nml = EcradNamelist(
            nml_template_path=exp_setup.nml_template_path
        )
        self._set_optics_data()

        print("Generating geometry", flush=True)
        self.satellite = exp_setup.satellite
        self.sensor = exp_setup.sensor
        self._gen_geometry()

    def _gen_geometry(self):
        from ecradoff.tools.eot import Irradiance
        from ecradoff.main.config import get_tsirr_path
        from ecradoff.main.localtypes import FLOAT_DTYPE

        assert self.model_fields is not None
        assert self.aerosol_optdata is not None

        def _as_float_dtype(da):
            return da.astype(FLOAT_DTYPE, copy=False)

        self.irradiance = Irradiance(
            date=self.model_fields.time,
            solar_irr_path=get_tsirr_path()
        )
        self.map_lons = _as_float_dtype(self.aerosol_optdata.data.profile.grid.xa_lon)
        self.map_lats = _as_float_dtype(self.aerosol_optdata.data.profile.grid.xa_lat)

        self.cos_sza = _as_float_dtype(self.irradiance.mu0_cos_sza_deg(
            phi=self.map_lats,
            lam=self.map_lons,
            night_to_zero=(self.exp_type == ExperimentType.FLOTSAM)
        ))

        if self.exp_type == ExperimentType.FLOTSAM:
            assert self.satellite is not None, "Satellite required for FLOTSAM"
            assert self.sensor is not None, "Sensor required for FLOTSAM"

            from ecradoff.tools.eot import cos_satza_deg, sat_azimuthrad_deg

            assert self.satellite.lat_deg is not None
            assert self.satellite.lon_deg is not None

            self.cos_satza = _as_float_dtype(cos_satza_deg(
                sat_phi=self.satellite.lat_deg,
                sat_lam=self.satellite.lon_deg,
                sat_alt_m=self.satellite.altitude_m,
                phi=self.map_lats,
                lam=self.map_lons
            ))

            self.sun_azimuth = _as_float_dtype(self.irradiance.azimuthrad_deg(
                phi=self.map_lats,
                lam=self.map_lons
            ))

            self.sat_azimuth = _as_float_dtype(sat_azimuthrad_deg(
                sat_phi=self.satellite.lat_deg,
                sat_lam=self.satellite.lon_deg,
                phi=self.map_lats,
                lam=self.map_lons
            ))
        else:
            self.sun_azimuth = None
            self.cos_satza = None
            self.sat_azimuth = None

    def _set_optics_data(self) -> None:
        assert self.ecrad_nml is not None
        assert self.aerosol_optdata is not None

        print(f"Setting optics map in ecRad Namelist to {self.aerosol_optdata.optics_idx}")
        self.ecrad_nml.update(
            {"radiation": {"i_aerosol_type_map": list(self.aerosol_optdata.optics_idx)}}
        )
        self.ecrad_nml.update(
            {"radiation": {"n_aerosol_types": len(self.aerosol_optdata.optics_idx)}}
        )

    def _chunk_data(self, data,
                    chunking : Union[None, str, Dict[str, int]]):
        """Chunk data

        Parameters
        ----------
        data : xarray.DataArray or xarray.Dataset
            Data to chunk
        chunking : str or dict
            Chunking scheme

        Returns
        -------
        Chunked data array or dataset
        """
        if isinstance(chunking, str):
            if chunking == "auto":
                if "time" in self.model_fields:
                    chunking = {"time": 1}
                else:
                    chunking = None
            else:
                chunking = {chunking: 1}
        if chunking is not None:
            assert isinstance(chunking, dict)
            return data.chunk(chunking)
        return data

    def _get_aerosol_optdata(self,
                     model_pres_var : str = "p") -> OpticsData:
        """Populates the aerosol data (OpticsData)

        Parameters
        ----------
        model_pres_var : str
            Pressure variable in model data
            (needed for pressure interpolation)
        """

        assert self.model_fields is not None
        assert self.griddesc is not None
        assert self.clim_aerosols is not None

        #import cProfile, pstats
        #import time
        #start=time.time()
        #with cProfile.Profile() as pr:
        from ecradoff.main.fetch import aerosol_clim
        if self.clim_aerosols:
            optdata = aerosol_clim(
                model_data=self.model_fields, model_pres_var=model_pres_var
            )
        else:
            raise NotImplementedError("Prognostic aerosols not yet supported")

        #print(f"Took {time.time()-start:.1f}s")

        # self.logs["aerosol_time_s"] = time.time()-start
        # self.logs["aeorsol_pstats"] = pstats.Stats(pr).sort_stats("cumtime")

        return optdata

    def _get_ghg(self) -> xr.Dataset:
        from ecradoff.main.fetch import ghg_data
        assert self.model_fields is not None
        assert self.griddesc is not None
        assert "time" in self.model_fields

        return ghg_data(
            model_times=self.model_fields["time"]
            )
    def get_subset_xoxo(self, idx : int, dim : str = "time") -> DataPacker:
        sub_dp = DataPacker(initialize=False)
        if dim not in self.model_fields.dims:
            raise IndexError(f"Dimension {dim} not found in model fields")
        if self.model_fields.sizes[dim] <= idx:
            raise IndexError(f"Index {idx} out of bounds")

        for scalar_attr in [
            "exp_type",
            "land_surf_alb",
            "liquid_re_type",
            "model_filepaths",
            "griddesc",
            "clim_aerosols",
            "ecrad_nml",
            "satellite",
            "sensor",
        ]:
            setattr(sub_dp, scalar_attr, getattr(self, scalar_attr))



        sub_dp.model_fields = self.model_fields.isel({dim: [idx]}) if dim in self.model_fields.dims else self.model_fields

        assert self.aerosol_optdata is not None
        assert self.aerosol_optdata.data is not None
        if dim in self.aerosol_optdata.data.profile.array.dims:
            from ecradoff.aerodefs.optics import OpticsData
            from ecradoff.interp.wrapper import GriddedProfile
            sub_dp.aerosol_optdata = OpticsData(
                data = GriddedProfile(
                    profile = self.aerosol_optdata.data.profile.array.isel({dim: [idx]}),
                    profile_coord = self.aerosol_optdata.data.profile_coord,
                    lev_dim = self.aerosol_optdata.data.lev_dim
                ),
                optics_var = self.aerosol_optdata.optics_var,
                optics_idx = self.aerosol_optdata.optics_idx
            )
        else:
            sub_dp.aerosol_optdata = self.aerosol_optdata

        sub_dp.ghg_data = self.ghg_data.isel({dim: [idx]})

        sub_dp._gen_geometry()

        return sub_dp

    def get_subset(self, idx: int, dim: str = "time") -> DataPacker:
        import time

        t_total = time.perf_counter()

        def timing(label, start):
            print(
                f"[{idx}] {label}: {time.perf_counter() - start:.4f} s",
                flush=True,
            )

        # Validation
        t = time.perf_counter()

        sub_dp = DataPacker(initialize=False)

        if dim not in self.model_fields.dims:
            raise IndexError(f"Dimension {dim} not found in model fields")

        if self.model_fields.sizes[dim] <= idx:
            raise IndexError(f"Index {idx} out of bounds")

        timing("init + validation", t)

        # Scalar attributes
        t = time.perf_counter()

        for scalar_attr in [
            "exp_type",
            "land_surf_alb",
            "liquid_re_type",
            "model_filepaths",
            "griddesc",
            "clim_aerosols",
            "ecrad_nml",
            "satellite",
            "sensor",
        ]:
            setattr(sub_dp, scalar_attr, getattr(self, scalar_attr))

        timing("scalar attributes", t)

        # Model fields
        t = time.perf_counter()

        sub_dp.model_fields = self.model_fields.isel({dim: [idx]})

        timing("model_fields.isel", t)

        # Aerosol extraction
        assert self.aerosol_optdata is not None
        assert self.aerosol_optdata.data is not None

        if dim in self.aerosol_optdata.data.profile.array.dims:

            t = time.perf_counter()

            aerosol_array = (
                self.aerosol_optdata.data.profile.array
                .isel({dim: [idx]})
            )

            timing("aerosol array isel", t)

            t = time.perf_counter()

            from ecradoff.aerodefs.optics import OpticsData
            from ecradoff.interp.wrapper import GriddedProfile

            profile = GriddedProfile(
                profile=aerosol_array,
                profile_coord=self.aerosol_optdata.data.profile_coord,
                lev_dim=self.aerosol_optdata.data.lev_dim,
            )

            timing("GriddedProfile construction", t)

            t = time.perf_counter()

            sub_dp.aerosol_optdata = OpticsData(
                data=profile,
                optics_var=self.aerosol_optdata.optics_var,
                optics_idx=self.aerosol_optdata.optics_idx,
            )

            timing("OpticsData construction", t)

        else:
            sub_dp.aerosol_optdata = self.aerosol_optdata

        # GHG
        t = time.perf_counter()

        sub_dp.ghg_data = self.ghg_data.isel({dim: [idx]})

        timing("ghg_data.isel", t)

        # Geometry
        t = time.perf_counter()

        sub_dp._gen_geometry()

        timing("_gen_geometry", t)

        print(
            f"[{idx}] TOTAL: {time.perf_counter() - t_total:.4f} s",
            flush=True,
        )

        return sub_dp

    def burst(self, dim : str = "time") -> List[DataPacker]:
        burst_list = []
        for i in range(self.model_fields.sizes[dim]):
            burst_list.append(self.get_subset(i, dim))
            print(f"\r{i + 1}/{self.model_fields.sizes[dim]}", end="", flush=True)
        return burst_list


    def generate_dataset(self, tstep : Union[None,int, List[int],] = None,
                         re_liquid_m : Optional[xr.DataArray] = None,
                         iseed : Optional[xr.DataArray] = None,
                         compute : bool = False) -> GriddedProfile:
        import numpy as np
        import cf_xarray as cfxr

        from ecradoff.interp.grids import GridType
        from ecradoff.tools import ifs as ifs_tools
        from ecradoff.main.config import ADDITIONALVARS, GHG_VARS, HOR_DIM_1D, LEV_DIM, HLEV_DIM
        from ecradoff.ecrad.expsetup import LiquidReType

        if tstep is None:
            if len(self.model_fields["time"]) == 1:
                tstep = 0
            else:
                raise ValueError("tstep must be specified!")

        # Shortcuts
        model_fields = self.model_fields.isel(time=tstep, drop=False)
        aerosol_mmr = self.aerosol_optdata.data.profile.array["aerosol_mmr"].isel(time=tstep)
        ghg_data = self.ghg_data.isel(time=tstep)
        grid_desc = self.aerosol_optdata.data.profile.grid

        if isinstance(self.irradiance.solar_irr, xr.DataArray):
            solar_irradiance = FLOAT_DTYPE(self.irradiance.solar_irr.isel(time=tstep).values.item())
        elif isinstance(self.irradiance.solar_irr, np.ndarray):
            solar_irradiance = FLOAT_DTYPE(self.irradiance.solar_irr[tstep])
        else:
            solar_irradiance = FLOAT_DTYPE(self.irradiance.solar_irr)

        # Variables shortcuts
        cc = model_fields["cc"].compute()
        clwc = model_fields["clwc"].compute()
        ciwc = model_fields["ciwc"].compute()
        cswc = model_fields["cswc"].compute()
        q = model_fields["q"].compute()
        o3 = model_fields["o3"].compute()

        # ecRad ice content is sum of ice and snow water content
        q_ice = ciwc + cswc

        p_full = model_fields["p"].compute()
        t_full = model_fields["t"].compute()

        p_half = model_fields["p_half"].compute()
        t_half = getattr(model_fields, "t_half", None)

        # Surface
        skt = model_fields["skt"].compute()
        lsm = model_fields["lsm"].compute()
        fal = model_fields["fal"].compute()
        u10 = model_fields["10u"].compute()
        v10 = model_fields["10v"].compute()


        # Compute t at half levels
        if t_half is None:
            t_half = ifs_tools.compute_hl_temperature(
                p_half=p_half, p_full=p_full,
                t_full=t_full, skt_sfc=skt,
                lev_dim=LEV_DIM, half_lev_dim=HLEV_DIM
                )
        t_half = t_half.compute()

        for var in GHG_VARS:
            if var not in self.ghg_data.data_vars:
                raise ValueError(f"GHG variable '{var}' not found in ghg_data dataset: {list(self.ghg_data.data_vars.keys())}!")


        # Take a required 2D field as mold
        if iseed is None:
            print("Generating random iseed")
            iseed = xr.DataArray(
                data=np.random.randint(
                    low=0,
                    high=np.iinfo(np.int32).max,
                    size=skt.shape),
                dims=skt.dims, coords=skt.coords,
                name="iseed"
            ).astype(np.int32)

        if self.liquid_re_type == LiquidReType.MARTIN2000:
            re_liquid_m = ifs_tools.compute_liquid_reff(
                dset=model_fields,
                nd_fields=ifs_tools.compute_ccn_ifs(
                    ws=np.sqrt(u10**2+v10**2), #type: ignore
                    lsm=lsm
                ).compute(),
                wood_correction=True,
                use_rwc=True,
                min_reff=4, max_reff=30,
                min_nd=10, max_nd=3000,
                spectr_disp_land=0.69,
                spectr_disp_sea=0.77
            ).compute()*1.e-6
        else:
            raise ValueError(f"Unsupported liquid re type: {self.liquid_re_type}")

        # Ice particle size
        re_ice_m = ifs_tools.compute_ice_reff_ifs(
            dset=model_fields,
            lats=grid_desc.xa_lat
            ).compute()*1.e-6

        assert isinstance(self.cos_sza, xr.DataArray)
        data_vars = {
            "solar_irradiance"       : solar_irradiance,
            "skin_temperature"       : skt,
            "cos_solar_zenith_angle" : self.cos_sza.isel(time=tstep),
            "sw_albedo"              : fal, # use spectrally constant albedo
            "lw_emissivity"          : xr.full_like(fal, 0.99),
            "iseed"                  : iseed,
            "pressure_hl"            : p_half,
            "temperature_hl"         : t_half,
            "h2o_mmr"                : q,
            "o3_mmr"                 : o3,
            "o2_vmr"                 : FLOAT_DTYPE(0.20944),
            #"co_vmr"                 : xr.DataArray(np.float32(1.e-6)),
            "hcfc22_vmr"             : FLOAT_DTYPE(0.), #xr.DataArray(np.float32(240*1.e-12)),
            "ccl4_vmr"               : FLOAT_DTYPE(0.), #xr.DataArray(np.float32(77*1.e-12)),
            "no2_vmr"                : FLOAT_DTYPE(1.e-8),
            "aerosol_mmr"            : aerosol_mmr,
            "q_liquid"               : clwc,
            "q_ice"                  : q_ice,
            "re_liquid"              : re_liquid_m,
            "re_ice"                 : re_ice_m,
            "cloud_fraction"         : cc,
            **{var: FLOAT_DTYPE(ghg_data[var])
            for var in GHG_VARS}
        }

        if self.exp_type == ExperimentType.FLOTSAM:
            assert self.cos_satza is not None
            assert isinstance(self.cos_satza, xr.DataArray)
            assert self.sun_azimuth is not None
            assert isinstance(self.sun_azimuth, xr.DataArray)
            assert self.sat_azimuth is not None
            assert isinstance(self.sat_azimuth, xr.DataArray)

            if "time" in self.cos_satza.dims:
                data_vars["cos_sensor_zenith_angle"] = self.cos_satza.isel(time=tstep)
            else:
                data_vars["cos_sensor_zenith_angle"] = self.cos_satza

            assert "time" in self.sun_azimuth.dims
            data_vars["solar_azimuth_angle"] = self.sun_azimuth.isel(time=tstep)

            if "time" in self.sat_azimuth.dims:
                data_vars["sensor_azimuth_angle"] = self.sat_azimuth.isel(time=tstep)
            else:
                data_vars["sensor_azimuth_angle"] = self.sat_azimuth


        for additional_var in ADDITIONALVARS:
            if additional_var in model_fields.variables:
                data_vars = {**data_vars,**{additional_var : model_fields[additional_var]}}
                continue

        xtr_coords = {}
        if grid_desc.gtyp == GridType.REDUCED:
            red_coordims = grid_desc.coordims
            xtr_coords["lat"] = (red_coordims, grid_desc.lat)
            xtr_coords["reduced_points"] = (red_coordims, grid_desc.reduced_pts)

        # Add full-level pressure as vertical coordinate description
        data_vars["pressure"] = p_full

        # Generate the final dataset
        ecrad_dset = xr.Dataset(
            data_vars=data_vars,
        ).assign_attrs({
            "Peculiarities" : "None"
            }
        ).assign_coords(**xtr_coords)

        # # Set the non-dimension coordinates for reduced grids
        # if grid_desc.gtyp == GridType.REDUCED:
        #     ecrad_dset = ecrad_dset.assign_coords(lat=model_fields.lat,
        #                                           reduced_points=model_fields.reduced_points)

        # Flatten if regular grid
        if grid_desc.gtyp == GridType.REGULAR:
            ecrad_dset = cfxr.encode_multi_index_as_compress( # type: ignore
                ecrad_dset.stack({HOR_DIM_1D: grid_desc.coordims}),
                HOR_DIM_1D
                )

        # THIS is the order the ecRad expects.
        ecrad_dset = ecrad_dset.transpose(HOR_DIM_1D, ..., HLEV_DIM, LEV_DIM)

        for var_to_drop in ("time", "fcdate", "levaux"):
            if var_to_drop in ecrad_dset:
                ecrad_dset = ecrad_dset.drop_vars(var_to_drop)

        ecrad_dset = ecrad_dset.assign_coords(
            lon_full=self.map_lons,
            lat_full=self.map_lats,
        )

        ecrad_dset = ecrad_dset.assign_coords(
            {HOR_DIM_1D: np.arange(ecrad_dset.sizes[HOR_DIM_1D])}
        )

        # Make sure "time" is a coord but not a dim
        if "time" in ecrad_dset.dims:
            raise ValueError("Time is not a supported dimension for ecrad")
        if "time" not in ecrad_dset.coords:
            ecrad_dset = ecrad_dset.assign_coords(
                time=np.datetime64(model_fields.time.values.item(), "ns")
                )

        if compute:
            ecrad_dset = ecrad_dset.compute()

        return GriddedProfile(profile=ecrad_dset,
                              profile_coord="pressure",
                              lev_dim=LEV_DIM)

def get_datapacker_collection(exp_setup : ExperimentSetup,
                              model_filepaths : Union[List[str], str],
                              split_dim : str = "time",
                              kwsel_model_fields : Dict[str, Any] = {}
                              ):
    from ecradoff.main.fetch import model_fields
    mf = model_fields(model_filepaths)
    if split_dim not in mf:
        raise ValueError(f"{split_dim} not in model fields")
    ndata = mf[split_dim].size
    dp_collection = []
    for i, val in enumerate(mf[split_dim].values):
        print(f"Generating {i+1}/{ndata}")
        dp_collection.append(DataPacker(
            exp_setup=exp_setup,
            model_filepaths=model_filepaths,
            kwsel_model_fields={split_dim: [val], **kwsel_model_fields}
        ))
    return dp_collection
