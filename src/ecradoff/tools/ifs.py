"""Numpy version of IFS subroutines"""

import logging
from typing import Optional, Union

import numpy as np
import xarray as xr

from ecradoff.main.localtypes import FLOAT_DTYPE

# Magic constants
RNAVO = 6.0221367E+23
RKBOL = 1.380658E-23
RMD   = 28.9644
R     = RNAVO*RKBOL
RD    = 1000*R/RMD

GCNST = 9.81 # m/s2
CPAIR = 1004.5 # J/Kg/K

def pick_level(da : xr.DataArray, levsel : xr.DataArray, lev_dim : str = "lev") -> xr.DataArray:
    """Pick values from the DataArray da at levsel. Uses numpy instead of isel for speedup.

    Parameters
    ----------
    da : xr.DataArray
        The input DataArray from which to pick values.
    levsel : xr.DataArray
        The levels to select from da.
    lev_dim : str, optional
        The name of the level dimension in da, default "lev"

    Returns
    -------
    xr.DataArray
        The DataArray with values picked at the specified levels.
    """

    # Expected dims after removing lev
    target_dims = tuple(d for d in da.dims if d != lev_dim)

    # Check that levsel dims are subset of target dims
    missing_dims = set(levsel.dims) - set(target_dims)
    if missing_dims:
        raise ValueError(
            f"levsel has extra dims {missing_dims} not in da without '{lev_dim}'. "
            f"da dims: {da.dims}, levsel dims: {levsel.dims}"
        )

    da_data = da.data
    da_out = da.isel({lev_dim: 0}, drop=True)

    # Broadcast levsel to match da_out
    try:
        levsel_broad = levsel.broadcast_like(da_out)
    except Exception as e:
        raise ValueError(
            f"Cannot broadcast levsel to da without '{lev_dim}'. "
            f"da_out dims: {da_out.dims}, levsel dims: {levsel.dims}"
        ) from e

    # Final sanity check: shapes must match exactly
    if levsel_broad.shape != tuple(da_out.sizes[d] for d in da_out.dims):
        raise ValueError(
            f"Broadcasted levsel shape mismatch.\n"
            f"Expected shape: {tuple(da_out.sizes[d] for d in da_out.dims)}\n"
            f"Got shape: {levsel_broad.shape}\n"
            f"dims: {da_out.dims}"
        )

    if hasattr(da_data, "compute"):
        logging.warning("Computing da inside pick_level. consider computing beforehand.")
        da_data = da_data.compute()
    lev_axis = da.get_axis_num(lev_dim)
    lev_idx = levsel_broad.data

    if hasattr(lev_idx, "compute"):
        logging.warning("Computing lev_idx inside pick_level. consider computing beforehand.")
        lev_idx = lev_idx.compute()
    lev_idx = np.asarray(lev_idx, dtype=int)

    da_out.data = np.take_along_axis(
        da_data,
        np.expand_dims(lev_idx, axis=lev_axis),
        axis=lev_axis
    ).squeeze(axis=lev_axis)

    return da_out



def compute_ndlut(model_fields : xr.Dataset,
                  aerosol_mmr : xr.DataArray,
                  lut_dset : Optional[xr.Dataset] = None,
                  lut_recipes : Optional[xr.Dataset] = None,
                  deardorff_factor : float = 0.6,
                  nlev_below : Optional[int] = None,
                  lwp_frac_threshold : float = 0.98,
                  lev_nan : int = 0
                  ) -> xr.DataArray:
    """
    Compute Nd from aerosol mmr fields using the NDLUT.

    Parameters
    ----------
    model_fields : xr.Dataset
        The model fields containing pressure, temperature, cloud liquid water content, and boundary layer height.
    aerosol_mmr : xr.DataArray
        The aerosol mass mixing ratio.
    lut_dset : Optional[xr.Dataset], optional
        The lookup table dataset, by default None.
    lut_recipes : Optional[xr.Dataset], optional
        The lookup table recipes dataset, by default None.
    deardorff_factor : float, optional
        The Deardorff factor, by default 0.6.
    nlev_below : Optional[int], optional
        The number of levels below cloud base to consider, by default None.
    lwp_frac_threshold : float, optional
        The liquid water path fraction threshold, by default 0.98.
    lev_nan : int, optional
        The value to use for missing levels, by default 0.

    Returns
    -------
    xr.DataArray
        The computed number distribution as an xarray DataArray.
    """

    from ..main.config import get_ndlut_path, get_ndlut_rec_path
    import dask

    if lut_dset is None:
        lut_path = get_ndlut_path()
        print(f"Using NDLUT from {lut_path}")
        lut_dset = xr.open_dataset(lut_path)
    if lut_recipes is None:
        lut_rec_path = get_ndlut_rec_path()
        print(f"Using NDLUT recipe from {lut_rec_path}")
        lut_recipes = xr.open_dataset(lut_rec_path)

    dz = model_fields["p_half"].diff(dim="half_lev").rename(half_lev="lev").assign_coords(lev=model_fields["lev"])/GCNST
    rho_air = (model_fields["p"] / (model_fields["t"] * RD))
    lwc = (model_fields["clwc"] * rho_air * dz)
    blh = model_fields["blh"]

    # Cloud base!
    repr_cb_lev = get_cloud_level(
        lwc,
        nlev_below=0,
        lwp_frac_threshold=0.98,
        lev_nan=lev_nan
        )

    # Find BLH model level
    hei = dz.isel(lev=slice(None,None,-1)).cumsum(dim="lev").isel(lev=slice(None,None,-1))
    blh_lev = (hei < blh).argmax(dim="lev") #type: ignore
    blh_lev = blh_lev.where(blh > 0, other=repr_cb_lev) #type: ignore

    # Should do with BLH, use cloud bottom
    if nlev_below is None:
        repr_aero_lev = None
    else:
        repr_aero_lev = get_cloud_level(
            lwc,
            nlev_below=nlev_below,
            lwp_frac_threshold=lwp_frac_threshold,
            lev_nan=lev_nan
        )

    # Compute here
    rho_air, lwc, blh, repr_cb_lev,\
        blh_lev, repr_aero_lev = dask.compute(rho_air, lwc, blh, repr_cb_lev, # type: ignore
                                              blh_lev, repr_aero_lev)

    # We extract aerosols at one level relative to the cloud profile
    if repr_aero_lev is not None:
        aerarr = (aerosol_mmr*rho_air).isel(lev=repr_aero_lev).drop_vars("lev", errors="ignore")
        # aerarr = pick_level(
        #     da=aerosol_mmr*rho_air,
        #     levsel=repr_aero_lev,
        #     lev_dim="lev"
        # ).drop_vars("lev", errors="ignore")
    else:
        aerarr = (aerosol_mmr*rho_air)
    aerarr = aerarr.compute()

    # Integer indexing should guarantee return of views
    aero_dict = {
        aero: aerarr.isel(aero_type=a)
        for a, aero in enumerate(aerarr["aero_type"].values)
    }

    w_mean = pick_level(
        da=model_fields["w"]/(-1.0*rho_air*GCNST),
        levsel=blh_lev,
        lev_dim="lev"
    ).drop_vars("lev", errors="ignore").assign_attrs(units="m/s")

    # TEMPORARY 3D aero fields but this should be done on the fly by the interpolation
    if repr_aero_lev is None:
        raise NotImplementedError("3D ND not implemented yet")
        #w_mean = w_mean.broadcast_like(model_fields["w"])

    w_std = get_wstar(
        blh=model_fields["blh"],
        tsurf=model_fields["2t"],
        heat_flx=model_fields["ishf"]
    )*deardorff_factor

    # TEMPORARY 3D aero fields but this should be done on the fly by the interpolation
    if repr_aero_lev is None:
        raise NotImplementedError("3D ND not implemented yet")
        # w_std = w_std.broadcast_like(model_fields["w"])

    w_mean, w_std = dask.compute(w_mean, w_std) # type: ignore

    from .ndlut import NdLUT, LUTAerosol
    ThisLUTAero = LUTAerosol(
    aerosol_mcon_fields=aero_dict,
    ndlut=NdLUT(
        lut_dset=lut_dset,
        lut_recipes=lut_recipes
        )
    )

    return ThisLUTAero.compute_nd(w_mean=w_mean, w_std=w_std)

def get_wstar(blh : Union[xr.DataArray, np.ndarray],
              tsurf : Union[xr.DataArray, np.ndarray],
              heat_flx : Union[xr.DataArray, np.ndarray],
              q_flx : Union[None, xr.DataArray, np.ndarray] = None
               ) -> xr.DataArray:
    """
     Calculate convective velocity scale (w*) from boundary layer parameters.

    Arguments
    ---------
    blh : xr.DataArray or np.ndarray
        Boundary layer height

    tsurf : xr.DataArray or np.ndarray
        Surface temperature
    heat_flx : xr.DataArray or np.ndarray
        Heat flux (J/m2/s)
    q_flx : xr.DataArray or np.ndarray
        Specific humidity flux (Kg/m2/s)

    Returns
    -------
    xr.DataArray
    Convective velocity scale (w*)

    Notes
    -----
    This function assumes rho_air = 1 Kg/m3
    """
    rho_air = 1. # Kg/m3

    if q_flx is not None:
        lat_vap = 2.46*1.e6 #J/Kg
        wst1 = (GCNST/tsurf*blh*(-q_flx * lat_vap / (CPAIR*rho_air)))
    else:
        wst1 = 0.
    wst2 = (GCNST/tsurf*blh*(-heat_flx / (CPAIR*rho_air)))
    if isinstance(wst2, xr.DataArray):
        return (wst1+wst2).clip(min=0)**(1/3) #type: ignore
    else:
        assert not isinstance(wst1, xr.DataArray)
        assert not isinstance(wst2, xr.DataArray)
        return np.clip(wst1+wst2, a_min=0.)**(1/3) #type: ignore


def get_cloud_level(lwc : xr.DataArray, nlev_below : int = 0,
                    lwp_frac_threshold : float = 0.98,
                    lev_nan : float = 0,
                    lev_dim : str = "lev"
                    ) -> xr.DataArray:
    """Get a cloud level index inside the cloud profile
    at required fraction of liquid water path (LWP) from cloud top.
    If no cloud is present, returns lev_nan.
    Could be cloud top (lwp_frac_threshold << 1)
    or cloud base (lwp_frac_threshold ~ 1)
    or any level in between.
    Does not discern multiple cloud layers.

    Parameters
    ----------
    lwc : xr.DataArray
        cloud liquid water content profile (normally clwc * rho_air)
    nlev_below : int
        number of offset level from threshold level
        (positive means go below, negative means go above)
    lwp_frac_threshold : float
        fraction of LWP to identify the "cloud level"
    lev_nan : float
        value for no clouds (0 is default, nan do not exist for integers)
    lev_dim : str
        name of the level dimension in the lwc DataArray, by default "lev"

    Returns
    -------
    xr.DataArray
        The cloud level index inside the cloud profile at the required fraction of LWP.

    """

    lwp_dn = lwc.cumsum(dim=lev_dim)
    total = lwp_dn.isel({lev_dim: -1}, drop=True)

    lwp_frac = lwp_dn / total

    cond = lwp_frac > lwp_frac_threshold
    mask_2d = (total > 1e-4) & cond.any(dim=lev_dim)
    return xr.where(
        mask_2d,
        (cond.argmax(dim=lev_dim) + nlev_below).clip( #type: ignore
            max=len(lwp_dn[lev_dim])-1
            ),
        lev_nan
    )


def compute_ice_reff_ifs(dset, float_dtype : Optional[type] = None,
                         lats = None, default_re : float = 10.,
                         max_diameter : float = 155,
                         min_diameter : Optional[float] = None):
    """
    Reproduced computations of the ice effective radius as in IFS (RADIP = 3).
    The parametrization has a latitude-dependency that is here reproduced.

    Parameters
    ----------
    dset : xarray.Dataset
        Input dataset containing the necessary fields.
    lats : xarray.DataArray, optional
        Latitude coordinates, by default None.
    default_re : float, optional
        Default ice effective radius, by default 10.
    max_diameter : float, optional
        Maximum ice particle diameter, by default 155.
    min_diameter : float, optional
        Minimum ice particle diameter, by default None.

    Notes
    -----
    dset xarray.Dataset : must contain the following fields:
                          * cc         -> grid-point cloud cover
                          * ciwc, cswc -> cloud ice/snow water content
                          * lsm        -> land fraction
                          * p          -> full-level pressure
                          * t          -> full-level temperature

    Returns
    --------
    xarray.DataArray "re_ice" containing ice effective radius in micrometers.
    """

    if float_dtype is None:
        from ecradoff.main.localtypes import FLOAT_DTYPE
        float_dtype = FLOAT_DTYPE

    rre2de = float_dtype(0.64952)

    def _as_float_dtype(da):
        return da.astype(float_dtype, copy=False)

    if lats is None:
        if "latitude" in dset.coords:
            lats = _as_float_dtype(dset.latitude)
        elif "lat" in dset.coords:
            lats = _as_float_dtype(dset.lat)
        else:
            raise ValueError(f"Error in compute_ice_reff_ifs: could not find latitude coords in dset!")

    rtt = float_dtype(273.15)

    if min_diameter is None:
        min_diameter = float_dtype(20) + float_dtype(40)*np.cos(np.deg2rad(lats))

    # Do computations where clouds are
    mask        = np.logical_and(dset["cc"] >= 0.001, (dset["ciwc"]+dset["cswc"]) > 0)

    t_safe = _as_float_dtype(dset["t"]).clip(min=float_dtype(1.0)) # avoid negative temperatures for the computation of reff
    inv_cc_safe = float_dtype(1)/_as_float_dtype(dset["cc"]).clip(min=float_dtype(1e-6)) # avoid division by zero for the computation of reff

    # Compute liquid and rain water contents
    air_density_gm3 = (float_dtype(1000)*_as_float_dtype(dset["p"])/(t_safe*float_dtype(RD))).rename("density")
    iwc_incloud_gm3 = air_density_gm3*(_as_float_dtype(dset["ciwc"])+_as_float_dtype(dset["cswc"]))*inv_cc_safe

    temp_celsius    = _as_float_dtype(dset["t"]) - rtt

    aiwc = 25.8966 * iwc_incloud_gm3**float_dtype(0.2214)
    biwc = 0.7957  * iwc_incloud_gm3**float_dtype(0.2535)


    diameter_um = (float_dtype(1.2351) + float_dtype(0.0105) * temp_celsius) * (aiwc + biwc*(_as_float_dtype(dset["t"]) - float_dtype(83.15)))

    diameter_um = diameter_um.clip(
        float_dtype(min_diameter) if min_diameter is not None else min_diameter,
        float_dtype(max_diameter) if max_diameter is not None else max_diameter)
    reff = diameter_um * rre2de

    return xr.where(mask, reff, float_dtype(default_re))

def compute_ccn_ifs(ws :xr.DataArray, lsm : xr.DataArray,
                    float_dtype : Optional[type] = None):
    """
    The IFS wind-dependent parametrization for cloud condensation nuclei (CCN) concentration,
    returning a diagnostic value for in-cloud droplet number concentration (Nd)

    Parameters
    ----------
    ws : xarray.DataArray
        Absolute 10m wind speed.
    lsm : xarray.DataArray
        Land-sea mask.

    Returns
    -------
    xarray.DataArray
        Cloud condensation nuclei (CCN) concentration.
    """
    if float_dtype is None:
        from ecradoff.main.localtypes import FLOAT_DTYPE
        float_dtype = FLOAT_DTYPE

    landmask = lsm > 0.5
    #seamask  = np.logical_not(landmask)
    wind_lt15 = ws < 15
    #wind_lt30 = ws < 30

    a_par = xr.where(wind_lt15, float_dtype(0.16), float_dtype(0.13))
    b_par = xr.where(wind_lt15, float_dtype(1.45), float_dtype(1.89))
    qa = np.minimum(np.exp(a_par*ws+b_par), float_dtype(327))

    c_par = xr.where(landmask, float_dtype(2.21), float_dtype(1.2)).astype(float_dtype)
    d_par = xr.where(landmask, float_dtype(0.3),  float_dtype(0.5)).astype(float_dtype)
    na = 10**(c_par + d_par*float_dtype(np.log10(qa)))

    nd = xr.where(landmask,
                  float_dtype(-2.10e-4)*na**float_dtype(2.) + float_dtype(0.568)*na - float_dtype(27.9),
                  float_dtype(-1.15e-3)*na**float_dtype(2.) + float_dtype(0.963)*na + float_dtype(5.30)
                 )

    return nd

def compute_liquid_reff(dset, nd_fields, float_dtype : Optional[type] = None,
                        wood_correction : bool = True,
                        use_rwc : bool = False,
                        min_reff : float = 4., max_reff : float = 30., cle_reff : float = 2.,
                        min_nd: float = 1., max_nd: float = 3000.,
                        spectr_disp_land : float = 0.69, spectr_disp_sea : float = 0.77):
    """
    Reproduced computation of the liquid effective radius as in IFS (RADLP = 2)

    Parameters
    ----------
    dset : xarray.Dataset
        Input dataset containing the necessary fields.
    nd_fields : list of str
        List of field names corresponding to cloud droplet number concentration.
    wood_correction : bool, optional
        Whether to apply the correction after Wood 2000, default True.
    use_rwc : bool, optional
        Whether to use rain water content, default False.
    min_reff : float, optional
        Minimum effective radius, default 4.
    max_reff : float, optional
        Maximum effective radius, default 30.
    cle_reff : float, optional
        Cloud effective radius, default 2.
    min_nd : float, optional
        Minimum cloud droplet number concentration, default 1.
    max_nd : float, optional
        Maximum cloud droplet number concentration, default 3000.
    spectr_disp_land : float, optional
        Spectral dispersion over land, default 0.69.
    spectr_disp_sea : float, optional
        Spectral dispersion over sea, default 0.77.

    Notes
    -----
    dset xarray.Dataset : must contain the following fields:
                          * cc         -> grid-point cloud cover
                          * clwc, crwc -> cloud liquid/rain water content
                          * lsm        -> land fraction
                          * p          -> full-level pressure
                          * t          -> full-level temperature

    Returns
    --------
    xarray.DataArray
        liquid effective radius in micrometers.
    """

    if float_dtype is None:
        from ecradoff.main.localtypes import FLOAT_DTYPE
        float_dtype = FLOAT_DTYPE

    # Global IFS variables STILL TO FILL
    repscw = float_dtype(1.e-12) #sec. epsilon for abs. amount in laplace transform
    #replog = 1.e-12 #sec. epsilon for cloud liquid water path

    eps_cc = float_dtype(1.e-6)
    eps_lwc = float_dtype(repscw)
    eps_cdnc = float_dtype(1.e-6)

    def _to_numpy(x, target_dims):
        xd = x.transpose(*target_dims).data.astype(float_dtype)
        if hasattr(xd, "compute"):
            logging.warning("Computing array inside compute_liquid_reff. consider computing beforehand.")
            return xd.compute()
        else:
            return xd

    ref_da = dset["t"].astype(float_dtype)
    target_dims = ref_da.dims
    t = _to_numpy(dset["t"], target_dims).astype(float_dtype)
    p = _to_numpy(dset["p"], target_dims).astype(float_dtype)
    cc = _to_numpy(dset["cc"], target_dims).astype(float_dtype)
    clwc = _to_numpy(dset["clwc"], target_dims).astype(float_dtype)
    crwc = _to_numpy(dset["crwc"], target_dims).astype(float_dtype)
    lsm = _to_numpy(dset["lsm"].broadcast_like(ref_da), target_dims).astype(float_dtype)

    inv_cc_safe = float_dtype(1)/cc.clip(min=eps_cc)


    mask  = np.logical_and(cc >= 0.001, (clwc+crwc) > 0)

    # Spectral dispersion (land vs. sea) (ZSPECTRAL_DISPERSION)
    #inv_spectr_disp = 1/xr.where(dset["lsm"] > 0.5, spectr_disp_land, spectr_disp_sea)
    inv_spectr_disp = (1/(spectr_disp_sea + (lsm > 0.5) * (spectr_disp_land - spectr_disp_sea))).astype(float_dtype)

    ratio  = np.cbrt(0.222*inv_spectr_disp)

    # Compute liquid and rain water contents
    air_density_gm3 = float_dtype(1000) * (p/(t*float_dtype(RD)))#.rename("density")
    # In-cloud mean water contents found by dividing by cloud
    # fraction
    lwc_gm3     = air_density_gm3 * clwc * inv_cc_safe
    rwc_gm3     = air_density_gm3 * crwc * inv_cc_safe

    # Where to get cdcn_fields from
    pot_cdnc = np.clip(
        _to_numpy(
            nd_fields.broadcast_like(ref_da),
            target_dims
        ),
        float_dtype(min_nd), float_dtype(max_nd))

    if wood_correction:
        # Wood's (2000, eq. 19) adjustment to Martin et al's
        # parametrization (ZWOOD_FACTOR)

        valid_lwc = np.isfinite(lwc_gm3) & (lwc_gm3 > repscw)

        rain_ratio = np.full_like(lwc_gm3, eps_lwc, dtype=float_dtype)
        np.divide(rwc_gm3, lwc_gm3, out=rain_ratio, where=valid_lwc).astype(float_dtype)
        rain_ratio = np.clip(rain_ratio, eps_lwc, None).astype(float_dtype)

        corr = ((float_dtype(1) + ratio)**float_dtype(2/3) / (float_dtype(1) + float_dtype(0.2) * ratio * rain_ratio) - float_dtype(1))
        wood_factor = np.where(valid_lwc, float_dtype(1) + corr, float_dtype(1.0))

        # rain_ratio  = np.clip(rwc_gm3/lwc_gm3, eps_lwc, None)
        # wood_factor = 1 + (lwc_gm3 > repscw) * ((1 + ratio)**(0.666)/\
        #                         (1+0.2*ratio*rain_ratio) - 1)
    else:
        wood_factor = float_dtype(1)

    # g m-3 and cm-3 units cancel out with density of water
    # 10^6/(1000*1000); need a factor of 10^6 to convert to
    # microns and cubed root is factor of 100 which appears in
    # equation below
    if use_rwc:
        lwc_gm3 = rwc_gm3
    reff = np.cbrt((float_dtype(0.2387)*inv_spectr_disp * lwc_gm3/pot_cdnc))*float_dtype(100)*wood_factor

    #replog_mask = re_cubed > replog
    #mask &= re_cubed > replog
    reff = np.clip(reff, min_reff, max_reff)
    reff = cle_reff + mask * (reff - cle_reff)
    reff_out = nd_fields.broadcast_like(ref_da).transpose(*target_dims).copy(data=reff).rename("re_liquid")

    return reff_out

def compute_sp_from_lnsp(lsnp : xr.DataArray) -> xr.DataArray:
    """Compute surface pressure from its logarithm.

    Parameters
    ----------
    lsnp : xarray.DataArray
        Logarithm of the surface pressure.

    Returns
    -------
    xarray.DataArray
        Surface pressure in Pascals.
    """
    new_attrs = lsnp.attrs.copy()
    new_attrs["long_name"] = "Surface pressure"
    new_attrs["units"] = "Pa"

    sp = np.exp(lsnp).assign_attrs(new_attrs).rename("sp") # type: ignore
    if "lev_2" in sp.dims:
        sp = sp.squeeze("lev_2", drop=True)
    return sp

def populate_mlfields(ds : xr.Dataset, keep_p_half : bool = True,
                      lev_dim : str = "lev", half_lev_dim : str = "half_lev"
                      ) -> None:
    """
    Compute 3D meteorological fields from hybrid coordinates.

    Calculates pressure, half-level pressure, air density, and layer pressure
    difference from IFS hybrid coordinate coefficients and surface pressure.

    Parameters
    ----------
    ds : xarray.Dataset
        Must contain sp, hybm, hyam, hybi, hyai, t
    keep_p_half : bool, optional
        Should p_half (needed for computing p at full levels) be kept? Default is True.

    Returns
    -------
    None
        Modifies dataset in place.

    Notes
    -----
    The following variables are added to the dataset:
        - p : Full-level pressure
        - p_half : Half-level pressure
        - rho_air : Air density
        - dp : Layer pressure difference
    """

    # check variables needed for computation are present
    required_vars = ["sp", "hybm", "hyam", "hybi", "hyai", "t"]
    missing_vars = []
    for var in required_vars:
        if var not in ds.data_vars:
            missing_vars.append(var)
    assert missing_vars == [], f"Dataset is missing required variables for populate_mlfields: {missing_vars}"

    def _as_float_dtype(da):
        return da.astype(FLOAT_DTYPE, copy=False)

    sp   = _as_float_dtype(ds["sp"])
    t    = _as_float_dtype(ds["t"])
    hybm = _as_float_dtype(ds["hybm"])
    hyam = _as_float_dtype(ds["hyam"])
    hybi = _as_float_dtype(ds["hybi"])
    hyai = _as_float_dtype(ds["hyai"])

    lev_vals = ds[lev_dim].values.astype(int)
    minlev = lev_vals.min().item()
    maxlev = lev_vals.max().item()

    fullplevslice = slice(minlev-1, maxlev)
    halfplevslice = slice(minlev-1, maxlev+1)

    ds["p"] = (sp*hybm.isel(nhym=fullplevslice) +
              hyam.isel(nhym=fullplevslice)).rename(nhym=lev_dim).transpose(*t.dims)

    ds["p_half"] = (sp*hybi.isel(nhyi=halfplevslice) +\
                   hyai.isel(nhyi=halfplevslice) \
                   ).rename(nhyi=half_lev_dim)
    ds = ds.assign_coords(
                   half_lev=np.arange(minlev, maxlev+2, dtype=FLOAT_DTYPE)
                   )

    ds["rho_air"] = ds["p"] / (FLOAT_DTYPE(RD) * t)

    ds["dp"] = ds["p_half"].diff(dim=half_lev_dim).rename({half_lev_dim: lev_dim})

    if not keep_p_half:
        del ds["p_half"]

def compute_hl_temperature(
    p_half: xr.DataArray,
    p_full: xr.DataArray,
    t_full: xr.DataArray,
    skt_sfc: xr.DataArray,
    lev_dim: str = "lev",
    half_lev_dim: str = "half_lev",
):
    """
    Compute half-level temperature from full-level temperatures and pressures.

    Parameters
    ----------
    p_half : xarray.DataArray
        Half-level pressures.
    p_full : xarray.DataArray
        Full-level pressures.
    t_full : xarray.DataArray
        Full-level temperatures.
    skt_sfc : xarray.DataArray
        Surface skin temperature.
    lev_dim : str, optional
        Name of the full-level dimension. Default is "lev".
    half_lev_dim : str, optional
        Name of the half-level dimension. Default is "half_lev".

    Returns
    -------
    xarray.DataArray
        Half-level temperatures.
    """

    # Put all 3D fields in a common order with level last for simpler slicing/alignment.
    non_lev_dims = [d for d in p_full.dims if d != lev_dim]
    full_dims = non_lev_dims + [lev_dim]

    p_full = p_full.transpose(*full_dims)
    t_full = t_full.transpose(*full_dims)
    p_half_lev = p_half.rename({half_lev_dim: lev_dim}).transpose(*full_dims)
    skt_sfc = skt_sfc.transpose(*non_lev_dims)

    n_lev = p_full.sizes[lev_dim]
    inner_coord = p_full[lev_dim].isel({lev_dim: slice(0, n_lev - 1)})

    def _as_inner(da: xr.DataArray) -> xr.DataArray:
        return da.assign_coords({lev_dim: inner_coord})

    # All levels but bottom and top half levels
    # k / k+1 pairs on full levels and corresponding half-level k+1/2.
    p_k = _as_inner(p_full.isel({lev_dim: slice(0, n_lev - 1)}))
    p_k1 = _as_inner(p_full.isel({lev_dim: slice(1, n_lev)}))
    t_k = _as_inner(t_full.isel({lev_dim: slice(0, n_lev - 1)}))
    t_k1 = _as_inner(t_full.isel({lev_dim: slice(1, n_lev)}))
    p_h = _as_inner(p_half_lev.isel({lev_dim: slice(1, n_lev)}))

    # Inner half levels (Eq. 2.52) (half levels 0 and 137 are excluded)
    t_inner = (t_k * p_k * (p_k1 - p_h) + t_k1 * p_k1 * (p_h - p_k)) / (p_h * (p_k1 - p_k))

    # Top half level: equal to first full level.
    first_full_lev = p_half_lev[lev_dim].values[0]
    t_top = t_full.isel(
        {lev_dim: [first_full_lev]}
        ).assign_coords({lev_dim: [first_full_lev-1]})

    # Bottom half level: extrapolation using logs of pressure.
    logp_h_n = np.log(p_half_lev.isel({lev_dim: -1}))
    logp_h_nm1 = np.log(p_half_lev.isel({lev_dim: -2}))
    logp_f_n = np.log(p_full.isel({lev_dim: -1}))

    t_f_n = t_full.isel({lev_dim: -1})
    t_h_nm1 = t_inner.isel({lev_dim: -1})

    t_bottom = 0.5 * (
        skt_sfc + t_f_n + (t_f_n - t_h_nm1) / (logp_f_n - logp_h_nm1) * (logp_h_n - logp_f_n)
    )
    t_bottom = t_bottom.expand_dims({lev_dim: [p_half_lev[lev_dim].values[-1]]})

    out = xr.concat([t_top, t_inner, t_bottom], dim=lev_dim)
    out = out.assign_coords({lev_dim: p_half_lev[lev_dim]})
    out = out.rename({lev_dim: half_lev_dim})
    out = out.transpose(*p_half.dims)

    return out.rename("temperature_hl")
