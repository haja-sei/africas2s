
"""
Continental Africa seasonal rainfall methodology benchmark.

python scripts/benchmark_africas2s_methodology_africa.py
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, sleep

import argparse
import hashlib
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import requests

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import geopandas as gpd

from cartopy.io import shapereader
from shapely.prepared import prep


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import acmaddl
import africas2s as ds

from africas2s.cv import loyo
from africas2s.registry import get_method

from africas2s.time import season_months, season_bounds, season_times
from africas2s.tercile import to_tercile, to_tercile_cv
from africas2s.methods import cccma_calibration as cccma
from africas2s.plotting import plot_matrix, TercileStyle

## Configuration

# Target season START year.
FORECAST_YEAR = 2026

# Target-season verification years, inclusive.
HINDCAST = (1991, 2020)

# Target season -> model initialization month.
#
# Change these values as required.
#
# For example:
#     "JJA": 3   March initialization
#     "JJA": 4   April initialization
#     "JJA": 5   May initialization
#
# Previous-year initialization is calculated automatically.

SEASONS = {
    "OND": 9,
    "NDJ": 10,
    "DJF": 11,
    "JFM": 11,
    "FMA": 12,
    "MAM": 2,
    "AMJ": 3,
    "MJJ": 4,
    "JJA": 4,
    "JAS": 6,
    "ASO": 7,
    "SON": 8,
}

# Seasons run when no --season argument is supplied.
RUN_SEASONS = [
    "OND",
    "DJF",
    "JJA",
]

# Optional target-year overrides.
#
# For example, to include JFM and FMA 2027 in a benchmark
# that otherwise uses 2026:
#
# SEASON_YEARS = {
#     "JFM": 2027,
#     "FMA": 2027,
# }

SEASON_YEARS = {}

MODEL = "ECMWF-SEAS5"

PRODUCT = "c3s/ecmwf-monthly"

OBS_PRODUCT = "obs/chirps-v2-monthly"

# Maximum configured ECMWF monthly lead.
MAX_LEAD_MONTH = 6

# Geographic bounds [south, north, west, east].

OBS_REGION = [-36, 38, -26, 64]

PREDICTOR_REGION = [-39, 41, -29, 67]

# CHIRPS original resolution is 0.05 degrees.
#
# 20 -> 1.00 degree
# 10 -> 0.50 degree
#  5 -> 0.25 degree

OBS_COARSEN = 10

N_MEMBERS = 25

CV_WINDOW = 5

# Automatically reuse existing compatible results.
RESUME = True

# Retry short ECMWF downloads.
DOWNLOAD_ATTEMPTS = 3

# --------------------------------------------------------------
# Benchmark methods
# --------------------------------------------------------------

METHODS = [
    "climatology",
    "delta",
    "qm",
    "dqm",
    "bcsd",
    "rank-analog",
    "cca",
    "ereg",
    "kharin2017",
    "cccma",
    "chelsa",
    "chelsa_full",
    "pycpt",
]

QUICK_METHODS = [
    "climatology",
    "cca",
    "ereg",
    "pycpt",
]

# --------------------------------------------------------------
# CCA configuration
# --------------------------------------------------------------

CCA_ARGS = dict(
    x_eof_modes=8,
    y_eof_modes=6,
    cca_modes=3,
    standardize=True,
    lat_weights="cpt",
    sign_convention="cpt",
    y_reconstruction="cpt",
)

# --------------------------------------------------------------
# Calibration configuration
# --------------------------------------------------------------

QM_VARIANT = "empirical"

CALIBRATION_DISTRIBUTION = "gamma"

# --------------------------------------------------------------
# CHELSA configuration
# --------------------------------------------------------------

CHELSA_DISTANCE_KM = 75.0

TERRAIN_FILE = None

EXPOSURE_FILE = None

EXPOSURE_URL = (
    "https://zhc-c.s3.cloud.switch.ch/chelsainput/"
    "chelsa/global/input/static/expocor.sdat"
)

EXPOSURE_NX = 43200
EXPOSURE_NY = 20880

EXPOSURE_XMIN = -179.9959722222
EXPOSURE_YMIN = -89.9959722222

EXPOSURE_CELL = 0.0083333333

# --------------------------------------------------------------
# Output configuration
# --------------------------------------------------------------

OUTPUT_ROOT = (
    ROOT
    / "scripts"
    / "output_benchmark_all"
)

RESOLUTION = round(0.05 * OBS_COARSEN, 3)

GRID_TAG = hashlib.sha256(
    json.dumps(
        {
            "region": OBS_REGION,
            "coarsen": OBS_COARSEN,
            "exposure_url": EXPOSURE_URL,
        },
        sort_keys=True,
    ).encode()
).hexdigest()[:10]

STATIC_INPUTS = (
    OUTPUT_ROOT
    / "africa_static_inputs"
    / f"grid_{GRID_TAG}"
)

METHOD_NOTES = {
    "climatology": (
        "Training-period observed mean and uniform "
        "tercile probabilities."
    ),
    "dqm": (
        "The current DQM implementation restores "
        "the trend at the latest training year."
    ),
    "cca": (
        "AfricaS2S CCA with fixed mode counts "
        "and CPT-compatible numerical settings."
    ),
    "kharin2017": (
        "Single-season Kharin2017 calibration "
        "with gamma transformation."
    ),
    "cccma": (
        "Single-season constant-coefficient CCCma."
    ),
    "chelsa": (
        "Terrain and training-season wind climatology."
    ),
    "chelsa_full": (
        "Terrain, wind, boundary-layer height, "
        "orography and exposure correction."
    ),
    "pycpt": (
        "Native PyCPT deterministic CV predictions. "
        "AfricaS2S residual bootstrap for CV probabilities. "
        "Native PyCPT production probabilities."
    ),
    "verification": (
        "Common complete-year spatial support. "
        "AfricaS2S LOYO uses truncated edge windows. "
        "CPT uses cyclic validation windows. "
        "PyCPT probability conversion uses "
        "leave-one-year-out residuals."
    ),
    "calendar": (
        "Target season labelled by the starting year. "
        "Cross-year seasons displayed with both years."
    ),
    "rainfall": (
        "Seasonal accumulated precipitation in mm."
    ),
}

EXCLUDED = {
    "corrdiff": (
        "Requires multivariable daily predictors "
        "and GPU dependencies."
    ),
    "logit": (
        "Requires additional teleconnection predictors."
    ),
}



def clean(a):
    """Keep numerical values and dimension coordinates."""

    return xr.DataArray(
        a.values,
        dims=a.dims,
        coords={
            dim: a[dim].values
            for dim in a.dims
        },
    )


def normalize_longitude(a):

    lon = ((a.lon + 180) % 360) - 180

    result = a.assign_coords(lon=lon).sortby("lon")

    if result.get_index("lon").has_duplicates:
        raise ValueError(
            "Duplicate longitude coordinates."
        )

    return result


def save_netcdf(data, path):
    """Prevent interrupted writes from becoming valid cache files."""

    path = Path(path)

    temporary = path.with_suffix(".part.nc")

    data.to_netcdf(temporary)

    temporary.replace(path)


def save_figure(fig, folder, filename):

    try:
        fig.savefig(
            folder / filename,
            dpi=150,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)


def check_environment(methods):

    if CV_WINDOW < 1 or CV_WINDOW % 2 != 1:
        raise ValueError(
            "CV_WINDOW must be a positive odd integer."
        )

    if OBS_COARSEN not in (5, 10, 20):
        raise ValueError(
            "Choose OBS_COARSEN from 5, 10 or 20."
        )

    if HINDCAST[0] >= HINDCAST[1]:
        raise ValueError(
            "Invalid hindcast period."
        )

    if N_MEMBERS < 1:
        raise ValueError(
            "N_MEMBERS must be positive."
        )

    if "pycpt" in methods:

        binary_dir = os.environ.get(
            "CPT_BIN_DIR",
            str(Path(sys.prefix) / "opt/cpt/bin"),
        )

        os.environ.setdefault(
            "CPT_BIN_DIR",
            binary_dir,
        )

        binary = (
            "CPT_batch.exe"
            if os.name == "nt"
            else "CPT.x"
        )

        if not (Path(binary_dir) / binary).is_file():

            raise FileNotFoundError(
                "Activate the PyCPT environment "
                "and configure CPT_BIN_DIR."
            )


MONTH_NAMES = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def parse_init_month(value):

    value = str(value).strip().lower()

    if value.isdigit():

        month = int(value)

    else:

        month = MONTH_NAMES.get(value[:3])

    if month is None or not 1 <= month <= 12:

        raise ValueError(
            f"Invalid initialization month: {value}"
        )

    return month


def season_label(target, year):

    start, end = season_bounds(
        target,
        int(year),
    )

    if start.year != end.year:

        return (
            f"{target} "
            f"{start.year}/{end.year % 100:02d}"
        )

    return f"{target} {start.year}"


def benchmark_calendar(target, init_override=None):

    target = target.upper()

    if target not in SEASONS:

        raise ValueError(
            f"Unsupported season: {target}"
        )

    months = season_months(target)

    if len(months) != 3:

        raise ValueError(
            "Exactly three target months are required."
        )

    first_month = months[0]

    if init_override is not None:

        init_month = parse_init_month(
            init_override[0]
        )

        init_year = int(init_override[1])

        # Select the next occurrence of the target season.
        target_year = init_year + int(
            first_month < init_month
        )

    else:

        init_month = parse_init_month(
            SEASONS[target]
        )

        target_year = int(
            SEASON_YEARS.get(
                target,
                FORECAST_YEAR,
            )
        )

        init_year = target_year - int(
            init_month > first_month
        )

    if target_year <= HINDCAST[1]:

        raise ValueError(
            "Production target year must follow "
            "the hindcast period."
        )

    start, end = season_bounds(
        target,
        target_year,
    )

    initialization = pd.Timestamp(
        year=init_year,
        month=init_month,
        day=1,
    )

    if initialization >= start:

        raise ValueError(
            f"{target}: initialization must precede "
            "the first target month."
        )

    # Calculate the CDS monthly lead numbers from
    # the actual target dates.

    target_dates = season_times(
        target,
        target_year,
        cadence="monthly",
    )

    lead_months = [
        (
            (date.year - init_year) * 12
            + date.month
            - init_month
            + 1
        )
        for date in target_dates
    ]

    if (
        min(lead_months) < 1
        or max(lead_months) > MAX_LEAD_MONTH
    ):

        raise ValueError(
            f"{target} initialized "
            f"{initialization:%Y-%m} requires "
            f"CDS leads {lead_months}. "
            f"The configured maximum is "
            f"{MAX_LEAD_MONTH}."
        )

    shift = target_year - init_year

    cross_year = start.year != end.year

    model_hindcast = (
        HINDCAST[0] - shift,
        HINDCAST[1] - shift,
    )

    observation_range = (
        HINDCAST[0],
        HINDCAST[1] + int(cross_year),
    )

    return {
        "target": target,
        "months": months,
        "init": initialization.strftime("%Y-%m"),
        "init_month": init_month,
        "init_year": init_year,
        "forecast_year": target_year,
        "year_shift": shift,
        "cross_year": cross_year,
        "model_hindcast": model_hindcast,
        "observation_range": observation_range,
        "season_start": start.strftime("%Y-%m-%d"),
        "season_end": end.strftime("%Y-%m-%d"),
        "season_label": season_label(
            target,
            target_year,
        ),
        "lead_months": lead_months,
        "year_convention": "season_start",
        "rainfall_aggregation": "sum",
    }


def experiment_configuration(
    target,
    methods,
    init_override=None,
):

    calendar = benchmark_calendar(
        target,
        init_override,
    )

    # Preserve the original configuration keys
    # so existing OND results remain discoverable.

    config = {
        "region": "Africa",
        "target": target,
        "months": calendar["months"],
        "init": calendar["init"],
        "forecast_year": calendar["forecast_year"],
        "hindcast": HINDCAST,
        "model": MODEL,
        "product": PRODUCT,
        "obs_product": OBS_PRODUCT,
        "obs_region": OBS_REGION,
        "predictor_region": PREDICTOR_REGION,
        "obs_coarsen": OBS_COARSEN,
        "resolution": RESOLUTION,
        "n_members": N_MEMBERS,
        "cv_window": CV_WINDOW,
        "methods": methods,
        "cca_args": CCA_ARGS,
        "qm_variant": QM_VARIANT,
        "distribution": CALIBRATION_DISTRIBUTION,
        "chelsa_distance_km": CHELSA_DISTANCE_KM,
        "terrain_file": str(TERRAIN_FILE),
        "exposure_file": str(EXPOSURE_FILE),
        "mask": "Natural Earth 10m Africa",
        "pycpt_cv_probability": "bootstrap",
    }

    # Calendars requiring new alignment must never
    # reuse results from an older calendar implementation.

    if (
        calendar["cross_year"]
        or calendar["year_shift"]
    ):

        config["calendar_version"] = (
            "season_start_v1"
        )

    tag = hashlib.sha256(
        json.dumps(
            config,
            sort_keys=True,
        ).encode()
    ).hexdigest()[:10]

    output = (
        OUTPUT_ROOT
        / (
            f"benchmark_methods_africa_"
            f"{target.lower()}_{tag}"
        )
    )

    config.update(calendar)

    return config, output


def print_configuration(config, output):

    print("\n" + "=" * 72)

    print(
        "AFRICA CONTINENTAL BENCHMARK — "
        f"{config['season_label']}"
    )

    print("=" * 72)

    print("Initialization:", config["init"])

    print("Target months:", config["months"])

    print("Target start:", config["season_start"])

    print("Target end:", config["season_end"])

    print("CDS lead months:", config["lead_months"])

    print("Cross-year season:", config["cross_year"])

    print("Verification years:", HINDCAST)

    print(
        "Model initialization years:",
        config["model_hindcast"],
    )

    print(
        "Observation download years:",
        config["observation_range"],
    )

    print("Model:", MODEL)

    print("Observation region:", OBS_REGION)

    print("Predictor region:", PREDICTOR_REGION)

    print("Resolution:", RESOLUTION)

    print("Members:", N_MEMBERS)

    print("CV window:", CV_WINDOW)

    print("Rainfall aggregation: seasonal total (mm)")

    print("Methods:", config["methods"])

    print("Output:", output)


def african_mask(obs):

    path = STATIC_INPUTS / "africa_mask.nc"

    if path.exists():

        mask = xr.load_dataarray(path).astype(bool)

        xr.align(
            mask,
            obs.isel(year=0, drop=True),
            join="exact",
        )

        return mask

    print("Preparing African geographical mask...")

    countries = gpd.read_file(
        shapereader.natural_earth(
            resolution="10m",
            category="cultural",
            name="admin_0_countries",
        )
    )

    africa = countries.loc[
        countries["CONTINENT"] == "Africa"
    ]

    if africa.empty:

        raise ValueError(
            "No African country geometries found."
        )

    geometry = prep(
        africa.geometry.union_all()
    )

    style = TercileStyle.named(
        "acmad",
        clip_to=geometry,
    )

    _, outside = ds.region_masks(
        obs.isel(year=0, drop=True),
        style,
    )

    mask = (~outside).rename("africa")

    if not bool(mask.any()):

        raise ValueError(
            "Empty African geographical mask."
        )

    save_netcdf(
        mask.astype("int8"),
        path,
    )

    return mask

# Seasonal montlhy alignment
def stack_benchmark_seasons(data, config):

    target = config["target"]

    years = np.arange(
        HINDCAST[0],
        HINDCAST[1] + 1,
    )

    expected = [
        (date.year, date.month)
        for year in years
        for date in season_times(
            target,
            int(year),
            cadence="monthly",
        )
    ]

    actual = list(zip(
        data.time.dt.year.values.tolist(),
        data.time.dt.month.values.tolist(),
    ))

    wanted = set(expected)

    selected_indices = [
        i
        for i, pair in enumerate(actual)
        if pair in wanted
    ]

    selected_dates = [
        actual[i]
        for i in selected_indices
    ]

    if sorted(selected_dates) != sorted(expected):

        raise ValueError(
            f"Incomplete or duplicated months "
            f"for {target}."
        )

    selected = data.isel(
        time=selected_indices
    ).sortby("time")

    selected = selected.reset_coords(drop=True)

    # Existing AfricaS2S seasonal calendar implementation.

    stacked = ds.seasonal_stack(
        selected,
        target,
        cadence="monthly",
        years=years,
    )

    np.testing.assert_array_equal(
        stacked.year.values,
        years,
    )

    if stacked.sizes["step"] != 3:

        raise ValueError(
            f"{target}: expected three monthly steps."
        )

    # Complete audit of physical season dates.

    for year in years:

        expected_start, _ = season_bounds(
            target,
            int(year),
        )

        actual_start = pd.Timestamp(
            stacked.season_start.sel(
                year=year
            ).values
        )

        if actual_start != expected_start:

            raise ValueError(
                f"Incorrect seasonal alignment "
                f"for {target} {year}."
            )

    return stacked.reset_coords(drop=True)


def fetch_observations(config):

    target = config["target"]

    print(
        f"\nFetching CHIRPS observations for {target}",
        flush=True,
    )

    monthly = acmaddl.fetch(
        OBS_PRODUCT,
        "precip",
        hindcast=config["observation_range"],
        months=config["months"],
        region=OBS_REGION,
        cache=True,
    )["precip"].sortby("time")

    if monthly.attrs.get("units") not in (
        "mm",
        "mm/month",
    ):

        raise ValueError(
            "Expected monthly CHIRPS rainfall totals."
        )

    monthly = monthly.where(monthly >= 0)

    seasonal = stack_benchmark_seasons(
        monthly,
        config,
    )

    # Existing AfricaS2S accumulation.
    # All three calendar months must be available.

    obs = ds.accumulate(
        seasonal,
        dim="step",
        how="sum",
        min_count=3,
    )

    del seasonal
    del monthly

    # Spatial averaging after temporal accumulation.

    if OBS_COARSEN > 1:

        obs = obs.coarsen(
            lat=OBS_COARSEN,
            lon=OBS_COARSEN,
            boundary="trim",
        ).mean(
            skipna=True,
            keep_attrs=True,
        )

    obs = normalize_longitude(obs)

    obs = clean(
        obs.sortby("lat")
        .transpose("year", "lat", "lon")
    )

    obs = obs.assign_coords(
        lat=np.round(obs.lat.values, 3),
        lon=np.round(obs.lon.values, 3),
    )

    obs = obs.where(
        african_mask(obs)
    )

    obs.attrs.update({
        "units": "mm",
        "long_name": "Seasonal accumulated rainfall",
        "aggregation": "sum",
        "year_convention": "season_start",
        "season": target,
    })

    expected_years = np.arange(
        HINDCAST[0],
        HINDCAST[1] + 1,
    )

    np.testing.assert_array_equal(
        obs.year.values,
        expected_years,
    )

    print("Observation dimensions:", dict(obs.sizes))

    print(
        "African cells with complete observations:",
        int(np.isfinite(obs).all("year").sum()),
    )

    return obs.load()

#Ecmwf

def assemble_ecmwf(config):

    for attempt in range(DOWNLOAD_ATTEMPTS):

        try:

            return acmaddl.assemble(
                [
                    (
                        MODEL,
                        PRODUCT,
                        config["model_hindcast"],
                    )
                ],
                "precip",
                init=config["init"],
                target=config["target"],
                region=PREDICTOR_REGION,
                boundary="center",
                cache=True,
            )

        except AssertionError as exc:

            if not str(exc).startswith(
                "File size mismatch"
            ):
                raise

            if attempt == DOWNLOAD_ATTEMPTS - 1:
                raise

            delay = 30 * (attempt + 1)

            print(
                f"Incomplete ECMWF download: {exc}",
                flush=True,
            )

            print(
                f"Retrying in {delay} seconds...",
                flush=True,
            )

            sleep(delay)


def fetch_predictors(config, obs):

    print(
        f"\nFetching {MODEL} for {config['target']}",
        flush=True,
    )

    pairs = assemble_ecmwf(config)

    hindcast, forecast = pairs[MODEL]

    if forecast is None:

        raise ValueError(
            f"No forecast available for {config['init']}."
        )

    for a in (hindcast, forecast):

        if a.attrs.get("units") != "mm":

            raise ValueError(
                "Expected accumulated ECMWF "
                f"precipitation in mm. Found {a.attrs}"
            )

    # acmadDL returns initialization years.

    first, last = config["model_hindcast"]

    np.testing.assert_array_equal(
        hindcast.year.values,
        np.arange(first, last + 1),
    )

    np.testing.assert_array_equal(
        forecast.year.values,
        [config["init_year"]],
    )

    # Convert model initialization years to
    # target season-start years.

    shift = config["year_shift"]

    hindcast = hindcast.assign_coords(
        year=hindcast.year.values + shift,
    )

    forecast = forecast.assign_coords(
        year=forecast.year.values + shift,
    )

    np.testing.assert_array_equal(
        forecast.year.values,
        [config["forecast_year"]],
    )

    np.testing.assert_array_equal(
        hindcast.year.values,
        obs.year.values,
    )

    hindcast = normalize_longitude(hindcast)

    forecast = normalize_longitude(forecast)

    forecast = forecast.isel(
        year=0,
        drop=True,
    )

    hindcast = clean(
        hindcast.sortby("lat").transpose(
            "year",
            "member",
            "lat",
            "lon",
        )
    )

    forecast = clean(
        forecast.sortby("lat").transpose(
            "member",
            "lat",
            "lon",
        )
    )

    # Members available throughout the complete history.

    valid = (
        hindcast.notnull()
        .any(("lat", "lon"))
        .all("year")
    )

    members = [
        member
        for member in hindcast.member.values[valid.values]
        if member in forecast.member.values
        and bool(
            forecast.sel(member=member)
            .notnull()
            .any()
        )
    ]

    if len(members) < N_MEMBERS:

        raise ValueError(
            f"Only {len(members)} common members "
            f"available. Requested {N_MEMBERS}."
        )

    members = members[:N_MEMBERS]

    hindcast = hindcast.sel(
        member=members
    ).load()

    forecast = forecast.sel(
        member=members
    ).load()

    xr.align(
        hindcast.isel(year=0, drop=True),
        forecast,
        join="exact",
    )

    for dim in ("lat", "lon"):

        if (
            float(hindcast[dim].min())
            > float(obs[dim].min())
            or float(hindcast[dim].max())
            < float(obs[dim].max())
        ):

            raise ValueError(
                f"Insufficient predictor coverage in {dim}."
            )

        spacing = np.diff(
            hindcast[dim].values
        )

        if not np.allclose(
            spacing,
            np.median(spacing),
            atol=1e-5,
        ):

            raise ValueError(
                f"Unexpected gap in predictor {dim}."
            )

    for a in (hindcast, forecast):

        a.attrs.update({
            "units": "mm",
            "season": config["target"],
            "aggregation": "sum",
            "year_convention": "season_start",
            "initialization": config["init"],
        })

    return hindcast, forecast


def fetch_inputs(config, inputs, resume):

    obs_path = inputs / "observations.nc"

    h_path = inputs / "predictor_hindcast.nc"

    f_path = inputs / "predictor_forecast.nc"

    if resume and obs_path.is_file():

        print("Reusing saved CHIRPS observations.")

        obs = xr.load_dataarray(obs_path)

    else:

        obs = fetch_observations(config)

        save_netcdf(obs, obs_path)

    if (
        resume
        and h_path.is_file()
        and f_path.is_file()
    ):

        print("Reusing saved ECMWF inputs.")

        h = xr.load_dataarray(h_path)

        f = xr.load_dataarray(f_path)

    else:

        h, f = fetch_predictors(
            config,
            obs,
        )

        save_netcdf(h, h_path)

        save_netcdf(f, f_path)

    expected_years = np.arange(
        HINDCAST[0],
        HINDCAST[1] + 1,
    )

    np.testing.assert_array_equal(
        obs.year.values,
        expected_years,
    )

    np.testing.assert_array_equal(
        h.year.values,
        expected_years,
    )

    if (
        h.sizes["member"] != N_MEMBERS
        or f.sizes["member"] != N_MEMBERS
    ):

        raise ValueError(
            "Unexpected saved ensemble size."
        )

    xr.align(
        h.isel(year=0, drop=True),
        f,
        join="exact",
    )

    for a in (h, f, obs):

        if a.attrs.get("units") != "mm":

            raise ValueError(
                "Incompatible rainfall units."
            )

    print("\nShared inputs")

    print("Hindcast:", dict(h.sizes))

    print("Forecast:", dict(f.sizes))

    print("Observations:", dict(obs.sizes))

    return h, f, obs

#Chelsa

def load_exposure(obs):

    if EXPOSURE_FILE is not None:

        a = xr.load_dataarray(EXPOSURE_FILE)

        return (
            normalize_longitude(a)
            .sortby("lat")
            .interp(
                lat=obs.lat,
                lon=obs.lon,
            )
        )

    path = STATIC_INPUTS / "chelsa_exposure.nc"

    if path.exists():

        exposure = xr.load_dataarray(path)

        xr.align(
            exposure,
            obs.isel(year=0, drop=True),
            join="exact",
        )

        return exposure

    print(
        "\nDownloading CHELSA exposure data...",
        flush=True,
    )

    _, _, west, east = OBS_REGION

    x0 = max(
        0,
        int(np.floor(
            (west - EXPOSURE_XMIN)
            / EXPOSURE_CELL
        )),
    )

    x1 = min(
        EXPOSURE_NX - 1,
        int(np.ceil(
            (east - EXPOSURE_XMIN)
            / EXPOSURE_CELL
        )),
    )

    fractional_rows = (
        obs.lat.values - EXPOSURE_YMIN
    ) / EXPOSURE_CELL

    rows = np.unique(
        np.concatenate([
            np.floor(fractional_rows).astype(int),
            np.ceil(fractional_rows).astype(int),
        ])
    )

    rows = rows[
        (rows >= 0)
        & (rows < EXPOSURE_NY)
    ]

    def row_values(row):

        start = (
            int(row) * EXPOSURE_NX + x0
        ) * 4

        end = (
            int(row) * EXPOSURE_NX + x1 + 1
        ) * 4 - 1

        expected_bytes = (
            x1 - x0 + 1
        ) * 4

        for attempt in range(3):

            try:

                with requests.get(
                    EXPOSURE_URL,
                    headers={
                        "Range": f"bytes={start}-{end}"
                    },
                    timeout=120,
                    stream=True,
                ) as response:

                    response.raise_for_status()

                    if response.status_code != 206:

                        raise RuntimeError(
                            "CHELSA server did not "
                            "return the requested range."
                        )

                    content = response.content

                    if len(content) != expected_bytes:

                        raise RuntimeError(
                            "Invalid CHELSA byte range."
                        )

                    return np.frombuffer(
                        content,
                        dtype="<f4",
                    ).copy()

            except (
                requests.RequestException,
                RuntimeError,
            ):

                if attempt == 2:
                    raise

                sleep(2 ** attempt)

    with ThreadPoolExecutor(
        max_workers=8
    ) as pool:

        values = np.stack(
            list(pool.map(row_values, rows))
        )

    values[values == -9999] = np.nan

    exposure = xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={
            "lat": (
                EXPOSURE_YMIN
                + rows * EXPOSURE_CELL
            ),
            "lon": (
                EXPOSURE_XMIN
                + np.arange(x0, x1 + 1)
                * EXPOSURE_CELL
            ),
        },
        name="exposure",
    ).interp(
        lat=obs.lat,
        lon=obs.lon,
    )

    exposure.attrs["source"] = EXPOSURE_URL

    save_netcdf(exposure, path)

    return exposure

# Chelsa terrain and atmo

def load_chelsa(obs, config, inputs):

    import cdsapi

    path = inputs / "chelsa_era5.nc"

    months = config["months"]

    if not path.exists():

        print(
            "\nDownloading ERA5 atmospheric inputs...",
            flush=True,
        )

        south, north, west, east = PREDICTOR_REGION

        first, last = config["observation_range"]

        request = {
            "product_type": (
                "monthly_averaged_reanalysis"
            ),
            "variable": [
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
                "boundary_layer_height",
                "geopotential",
            ],
            "year": [
                str(year)
                for year in range(first, last + 1)
            ],
            "month": [
                f"{month:02d}"
                for month in sorted(months)
            ],
            "time": "00:00",
            "area": [
                north,
                west,
                south,
                east,
            ],
            "data_format": "netcdf",
            "download_format": "unarchived",
        }

        temporary = path.with_suffix(".part.nc")

        client = cdsapi.Client()

        for attempt in range(DOWNLOAD_ATTEMPTS):

            try:

                client.retrieve(
                    "reanalysis-era5-single-levels-monthly-means",
                    request,
                    str(temporary),
                )

                with xr.open_dataset(temporary) as check:

                    required = {
                        "u10",
                        "v10",
                        "blh",
                        "z",
                    }

                    if not required.issubset(check.data_vars):

                        raise ValueError(
                            "Incomplete ERA5 variables."
                        )

                temporary.replace(path)

                break

            except AssertionError as exc:

                if "File size mismatch" not in str(exc):
                    raise

                if attempt == DOWNLOAD_ATTEMPTS - 1:
                    raise

                sleep(30 * (attempt + 1))

    atmosphere = xr.load_dataset(path)

    atmosphere = atmosphere.rename({
        old: new
        for old, new in {
            "valid_time": "time",
            "latitude": "lat",
            "longitude": "lon",
        }.items()
        if old in atmosphere.dims
        or old in atmosphere.coords
    })

    atmosphere = (
        normalize_longitude(atmosphere)
        .sortby("lat")
    )

    # Align atmospheric training inputs by complete
    # target seasons, including NDJ and DJF.

    atmosphere = xr.Dataset({
        variable: stack_benchmark_seasons(
            atmosphere[variable],
            config,
        )
        for variable in (
            "u10",
            "v10",
            "blh",
            "z",
        )
    })

    np.testing.assert_array_equal(
        atmosphere.year.values,
        obs.year.values,
    )

    print(
        "\nLoading continental terrain...",
        flush=True,
    )

    if TERRAIN_FILE is None:

        like = obs.isel(year=0, drop=True)

        band_size = int(round(
            2.0 / RESOLUTION
        ))

        bands = []

        for start in range(
            0,
            like.sizes["lat"],
            band_size,
        ):

            band = like.isel(
                lat=slice(
                    start,
                    start + band_size,
                )
            )

            print(
                "  Terrain latitude band:",
                float(band.lat.min()),
                float(band.lat.max()),
                flush=True,
            )

            if not bool(
                np.isfinite(
                    obs.sel(lat=band.lat)
                ).any()
            ):

                empty = xr.full_like(
                    band,
                    np.nan,
                    dtype=float,
                )

                terrain_band = xr.Dataset({
                    "elevation": empty,
                    "roughness": empty.copy(),
                })

            else:

                terrain_band = ds.load_terrain(
                    band,
                    cache_dir=STATIC_INPUTS,
                )

            bands.append(terrain_band)

        terrain = xr.concat(
            bands,
            dim="lat",
        ).sortby("lat")

    else:

        terrain = xr.load_dataset(
            TERRAIN_FILE
        )

        terrain = normalize_longitude(
            terrain
        ).sortby("lat")

    if "elevation" not in terrain:

        raise ValueError(
            "Terrain requires an elevation variable."
        )

    reduced = dict(
        terrain=terrain,
        u_wind=atmosphere.u10,
        v_wind=atmosphere.v10,
        max_distance_km=CHELSA_DISTANCE_KM,
    )

    full = dict(
        reduced,
        boundary_layer_height=atmosphere.blh,
        coarse_orography=atmosphere.z / 9.80665,
    )

    if "chelsa_full" in config["methods"]:

        full["exposure"] = load_exposure(obs)

    return {
        "chelsa": reduced,
        "chelsa_full": full,
    }


#Rank analog

def rank_inputs(h, f, obs):

    selectors = {}

    for dim in ("lat", "lon"):

        fine_step = float(
            np.median(np.diff(obs[dim]))
        )

        selectors[dim] = slice(
            float(obs[dim].min()) - fine_step / 2,
            float(obs[dim].max()) + fine_step / 2,
        )

    h = h.sel(**selectors)

    f = f.sel(
        lat=h.lat,
        lon=h.lon,
    )

    for dim in ("lat", "lon"):

        fine_step = float(
            np.median(np.diff(obs[dim]))
        )

        coarse_step = float(
            np.median(np.diff(h[dim]))
        )

        factor = int(round(
            coarse_step / fine_step
        ))

        if factor < 1:

            raise ValueError(
                "Rank-analog requires nested grids."
            )

        expected = (
            np.repeat(
                h[dim].values,
                factor,
            )
            + np.tile(
                (
                    np.arange(factor)
                    - (factor - 1) / 2
                ) * fine_step,
                h.sizes[dim],
            )
        )

        np.testing.assert_allclose(
            expected,
            obs[dim].values,
            rtol=0,
            atol=2e-5,
        )

    return h, f

# Pycpt adapter, becasue we use the same input from Acmaddl

def cpt_input(a, config, year=None):

    if "member" in a.dims:

        a = a.mean("member")

    if "year" not in a.dims:

        if year is None:

            raise ValueError(
                "Missing CPT forecast year."
            )

        a = a.expand_dims(year=[year])

    years = a.year.values.astype(int)

    bounds = [
        season_bounds(
            config["target"],
            int(y),
        )
        for y in years
    ]

    starts = pd.DatetimeIndex([
        start for start, end in bounds
    ])

    ends = pd.DatetimeIndex([
        end for start, end in bounds
    ])

    midpoints = starts + (ends - starts) / 2

    a = clean(
        a.sortby("lat", ascending=False)
        .sortby("lon")
        .transpose("year", "lat", "lon")
    ).rename({
        "year": "T",
        "lat": "Y",
        "lon": "X",
    })

    # Preserve genuine target start, midpoint and end.
    # Omit optional S for compatibility with installed CPT.

    a = a.assign_coords(
        T=midpoints.values,
        Ti=("T", starts.values),
        Tf=("T", ends.values),
    )

    a.name = "PRCP"

    a.attrs = {
        "units": "mm",
        "missing": -999,
    }

    return a

def canonical(array):
    result = array.where(array != -999)

    names = {
        "T": "year",
        "Y": "lat",
        "X": "lon",
        "C": "tercile",
    }
    result = result.rename({
        old: new for old, new in names.items()
        if old in result.dims
    })

    if "T" in array.dims:
        result = result.assign_coords(
            year=array["T"].dt.year.values.astype(int)
        )
    if "tercile" in result.dims:
        result = result.assign_coords(tercile=[0, 1, 2])

    result = result.reset_coords(drop=True)
    dimensions = [
        dim for dim in ("year", "tercile", "lat", "lon")
        if dim in result.dims
    ]
    return (
        result.transpose(*dimensions)
        .sortby("lat")
        .sortby("lon")
    )

def canonical_cpt(array, config):


    result = canonical(array)

    if "T" not in array.dims:

        raise ValueError(
            "PyCPT output has no target time dimension."
        )

    first_month = config["months"][0]

    if "Ti" in array.coords:

        starts = pd.DatetimeIndex(
            array["Ti"].values
        )

        if not np.all(starts.month == first_month):

            raise ValueError(
                "Incorrect PyCPT target start month."
            )

        years = starts.year.to_numpy(dtype=int)

    else:

        # Recover season-start years from the midpoint
        # when Ti is unavailable.

        midpoint = pd.DatetimeIndex(
            array["T"].values
        )

        expected_middle = config["months"][1]

        if not np.all(
            midpoint.month == expected_middle
        ):

            raise ValueError(
                "Unexpected PyCPT target midpoint."
            )

        years = (
            midpoint.year.to_numpy(dtype=int)
            - (
                midpoint.month.to_numpy()
                < first_month
            ).astype(int)
        )

    if len(np.unique(years)) != len(years):

        raise ValueError(
            "Duplicated PyCPT season years."
        )

    return result.assign_coords(
        year=years,
    ).sortby("year")



# Pycpt evaluation

MOS = "CCA"

CPT_ARGS = {
    "transform_predictand": None,
    "tailoring": None,
    "cca_modes": (1, 3),
    "x_eof_modes": (1, 8),
    "y_eof_modes": (1, 6),
    "validation": "crossvalidation",
    "drymask_threshold": None,
    "skillmask_threshold": None,
    "crossvalidation_window": CV_WINDOW,
    "synchronous_predictors": True,
}

def extent(bounds):
    south, north, west, east = bounds
    return dict(
        south=south, north=north,
        west=west, east=east,
    )

def evaluate_pycpt(h, obs, f, config, output):

    import pycpt

    forecast_year = config["forecast_year"]

    print(
        "\nRunning PyCPT on the complete hindcast...",
        flush=True,
    )

    domain_dir = pycpt.setup(
        output / "pycpt",
        extent(PREDICTOR_REGION),
    )

    cpt_args = {
        **CPT_ARGS,
        "x_eof_modes": (
            CCA_ARGS["x_eof_modes"],
        ) * 2,
        "y_eof_modes": (
            CCA_ARGS["y_eof_modes"],
        ) * 2,
        "cca_modes": (
            CCA_ARGS["cca_modes"],
        ) * 2,
        "crossvalidation_window": CV_WINDOW,
    }

    hcsts, fcsts, _, _, _ = pycpt.evaluate_models(
        [cpt_input(h, config)],
        MOS,
        cpt_input(obs, config),
        [
            cpt_input(
                f,
                config,
                forecast_year,
            )
        ],
        cpt_args,
        domain_dir,
        [MODEL],
        interactive=False,
    )

    if fcsts[0] is None:

        raise ValueError(
            "Missing PyCPT production forecast."
        )

    cv_det = canonical_cpt(
        hcsts[0]["deterministic"],
        config,
    )

    cv_det, aligned_obs = xr.align(
        cv_det,
        obs,
        join="exact",
    )

    valid = (
        np.isfinite(cv_det).all("year")
        & np.isfinite(aligned_obs).all("year")
    )

    if not bool(valid.any()):

        raise ValueError(
            "PyCPT has no valid verification cells."
        )

    cv_det = cv_det.where(valid)

    # Exclude native in-sample PyCPT probabilities
    # from the verification benchmark.

    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            message="All-NaN slice encountered",
            category=RuntimeWarning,
        )

        cv_prob = to_tercile_cv(
            cv_det,
            aligned_obs.where(valid),
            method="bootstrap",
        )

    forecast = canonical_cpt(
        fcsts[0]["deterministic"],
        config,
    )

    forecast_probability = canonical_cpt(
        fcsts[0]["probabilistic"],
        config,
    )

    for a in (
        forecast,
        forecast_probability,
    ):

        np.testing.assert_array_equal(
            a.year.values,
            [forecast_year],
        )

    forecast = forecast.isel(
        year=0,
        drop=True,
    )

    forecast_probability = (
        forecast_probability
        .isel(year=0, drop=True)
        .where(lambda a: a != -1)
        / 100.0
    )

    return {
        "cv_deterministic": cv_det,
        "cv_probability": cv_prob,
        "forecast": forecast,
        "forecast_probability": forecast_probability,
    }


#Africas2s dispatch

def predict_method(
    name,
    h,
    obs,
    f,
    aux,
    year,
    target,
    validation=False,
):

    if name == "pycpt":

        result = aux["pycpt"]

        if validation:

            return (
                result["cv_deterministic"].sel(
                    year=year,
                    drop=True,
                ),
                result["cv_probability"].sel(
                    year=year,
                    drop=True,
                ),
            )

        return (
            result["forecast"],
            result["forecast_probability"],
        )

    if name in (
        "ereg",
        "kharin2017",
        "cccma",
    ):

        h = h.interp(
            lat=obs.lat,
            lon=obs.lon,
        )

        f = f.interp(
            lat=obs.lat,
            lon=obs.lon,
        )

    # ----------------------------------------------------------
    # CCCma
    # ----------------------------------------------------------

    if name == "cccma":

        fitted = cccma.fit(
            h,
            obs,
            gamma_transform=(
                CALIBRATION_DISTRIBUTION == "gamma"
            ),
        )

        deterministic = (
            cccma.predict_deterministic(
                fitted,
                f,
                coefficient="constant",
            )
        )

        probability = cccma.predict_tercile(
            fitted,
            f,
            coefficient="constant",
        )

        return deterministic, probability

    # ----------------------------------------------------------
    # EREG and Kharin2017
    # ----------------------------------------------------------

    if name in ("ereg", "kharin2017"):

        options = {
            "method": "ereg",
            "forecast_year": year,
        }

        if name == "kharin2017":

            h, obs, f = [
                a.expand_dims(season=[target])
                for a in (h, obs, f)
            ]

            options = dict(
                method="smoothed_regression",
                engine="kharin2017",
                temporal_sigma="constant",
                distribution=CALIBRATION_DISTRIBUTION,
            )

        deterministic = ds.calibrate(
            h,
            obs,
            forecast=f,
            output_type="deterministic",
            **options,
        )

        probability = ds.calibrate(
            h,
            obs,
            forecast=f,
            output_type="tercile",
            **options,
        )

        if "season" in deterministic.dims:

            deterministic = deterministic.isel(
                season=0,
                drop=True,
            )

            probability = probability.isel(
                season=0,
                drop=True,
            )

        return deterministic, probability

    # ----------------------------------------------------------
    # Registered AfricaS2S downscaling methods
    # ----------------------------------------------------------

    method = (
        "chelsa"
        if name == "chelsa_full"
        else name
    )

    parameters = (
        CCA_ARGS
        if method == "cca"
        else {}
    )

    if method in ("qm", "dqm"):

        parameters = {
            "variant": QM_VARIANT,
        }

    if method == "rank-analog":

        h, f = rank_inputs(
            h,
            f,
            obs,
        )

    fitted = get_method(method)(
        **parameters
    )

    fitted.fit(
        h,
        obs,
        **(
            aux[name]
            if method == "chelsa"
            else {}
        ),
    )

    ensemble = fitted.predict(f)

    deterministic = ensemble.mean("member")

    if method == "climatology":

        probability = xr.ones_like(
            deterministic,
            dtype=np.float64,
        ).expand_dims(
            tercile=[0, 1, 2]
        ) / 3.0

    else:

        probability = to_tercile(
            ensemble,
            obs,
            method="counting",
        )

        probability = probability.where(
            np.isfinite(ensemble).all("member")
        )

    return deterministic, probability


# Prediction quality control

def checked_prediction(
    name,
    h,
    obs,
    f,
    aux,
    year,
    target,
    validation=False,
):

    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            message=r"All-NaN slice encountered",
            category=RuntimeWarning,
        )

        if name == "kharin2017":

            warnings.filterwarnings(
                "ignore",
                message=r"Mean of empty slice",
                category=RuntimeWarning,
                module=(
                    r"africas2s\.methods"
                    r"\.smoothed_regression"
                ),
            )

        deterministic, probability = predict_method(
            name,
            h,
            obs,
            f,
            aux,
            year,
            target,
            validation=validation,
        )

    deterministic = clean(
        deterministic.transpose(
            "lat",
            "lon",
        )
    )

    probability = clean(
        probability.transpose(
            "tercile",
            "lat",
            "lon",
        )
    )

    np.testing.assert_array_equal(
        probability.tercile.values,
        [0, 1, 2],
    )

    xr.align(
        deterministic,
        obs.isel(year=0, drop=True),
        join="exact",
    )

    xr.align(
        probability.isel(
            tercile=0,
            drop=True,
        ),
        deterministic,
        join="exact",
    )

    support = (
        np.isfinite(obs).all("year")
        & np.isfinite(deterministic)
        & np.isfinite(probability).all("tercile")
    )

    if not bool(support.any()):

        raise ValueError(
            f"{name} ({year}): no valid prediction cells."
        )

    probability = probability.where(support)

    finite = probability.values[
        np.isfinite(probability.values)
    ]

    if (
        finite.min() < -1e-6
        or finite.max() > 1 + 1e-6
    ):

        raise ValueError(
            f"{name}: probabilities outside [0, 1]."
        )

    total = probability.sum(
        "tercile",
        min_count=3,
    )

    if bool(
        (
            support
            & (abs(total - 1) > 1e-3)
        ).any()
    ):

        raise ValueError(
            f"{name}: probabilities do not sum to one."
        )

    probability = probability / total

    deterministic = deterministic.where(support)

    deterministic.attrs.update({
        "units": "mm",
        "aggregation": "sum",
    })

    probability.attrs["units"] = "1"

    return deterministic, probability


# CV

def evaluate_method(
    name,
    h,
    f,
    obs,
    aux,
    config,
    output,
):

    target = config["target"]

    forecast_year = config["forecast_year"]

    if name == "pycpt":

        aux["pycpt"] = evaluate_pycpt(
            h,
            obs,
            f,
            config,
            output,
        )

    deterministic = []

    probability = []

    for training_years, test_year in loyo(
        h.year.values,
        window=CV_WINDOW,
    ):

        print(
            f"  {name}: verification "
            f"{season_label(target, test_year)}",
            flush=True,
        )

        d, p = checked_prediction(
            name,
            h.sel(year=training_years),
            obs.sel(year=training_years),
            f=h.sel(
                year=test_year,
                drop=True,
            ),
            aux=aux,
            year=int(test_year),
            target=target,
            validation=True,
        )

        deterministic.append(
            d.expand_dims(year=[int(test_year)])
        )

        probability.append(
            p.expand_dims(year=[int(test_year)])
        )

    print(
        f"  {name}: production forecast "
        f"{config['season_label']}",
        flush=True,
    )

    forecast, forecast_probability = (
        checked_prediction(
            name,
            h,
            obs,
            f,
            aux,
            forecast_year,
            target,
        )
    )

    result = xr.Dataset({
        "cv_deterministic": xr.concat(
            deterministic,
            dim="year",
        ),
        "cv_probability": xr.concat(
            probability,
            dim="year",
        ),
        "forecast": forecast,
        "forecast_probability": forecast_probability,
    })

    result.attrs.update({
        "method": name,
        "region": "Africa",
        "season": target,
        "initialization": config["init"],
        "forecast_year": forecast_year,
        "model": MODEL,
        "cv_window": CV_WINDOW,
        "resolution_degrees": RESOLUTION,
        "season_start": config["season_start"],
        "season_end": config["season_end"],
        "season_label": config["season_label"],
        "year_convention": "season_start",
        "rainfall_aggregation": "sum",
    })

    if name == "pycpt":

        result.attrs["cv_probability_method"] = (
            "AfricaS2S residual bootstrap"
        )

    return result


# Resume

def load_previous_result(
    path,
    name,
    config,
    obs,
):

    result = xr.load_dataset(path)

    required = {
        "cv_deterministic",
        "cv_probability",
        "forecast",
        "forecast_probability",
    }

    if not required.issubset(result.data_vars):

        raise ValueError(
            f"Incomplete saved result: {path}"
        )

    expected = {
        "method": name,
        "season": config["target"],
        "model": MODEL,
        "forecast_year": config["forecast_year"],
        "cv_window": CV_WINDOW,
        "resolution_degrees": RESOLUTION,
        "initialization": config["init"],
    }

    for key, value in expected.items():

        if result.attrs.get(key) != value:

            raise ValueError(
                f"Incompatible saved result "
                f"for {name}: {key}"
            )

    if (
        config["cross_year"]
        or config["year_shift"]
    ):

        if (
            result.attrs.get("year_convention")
            != "season_start"
        ):

            raise ValueError(
                f"Incompatible calendar for {name}."
            )

    xr.align(
        result.cv_deterministic,
        obs,
        join="exact",
    )

    xr.align(
        result.forecast,
        obs.isel(year=0, drop=True),
        join="exact",
    )

    np.testing.assert_array_equal(
        result.tercile.values,
        [0, 1, 2],
    )

    for variable in (
        "cv_deterministic",
        "forecast",
    ):

        if result[variable].attrs.get("units") != "mm":

            raise ValueError(
                f"Incorrect rainfall units in {path}."
            )

    for variable in (
        "cv_probability",
        "forecast_probability",
    ):

        if result[variable].attrs.get("units") != "1":

            raise ValueError(
                f"Incorrect probability units in {path}."
            )

    return result


def completed_table(config, output):

    path = output / "method_comparison.csv"

    if not path.is_file():
        return None

    required_files = [
        output / "configuration.json",
        output / "method_coverage.csv",
        output / "comparison_masks.nc",
        output / "inputs" / "observations.nc",
        output / "inputs" / "predictor_hindcast.nc",
        output / "inputs" / "predictor_forecast.nc",
    ]

    for name in config["methods"]:

        required_files.extend([
            output / f"{name}.nc",
            output / f"{name}_skill.nc",
        ])

    for filename in (
        "forecast_deterministic.png",
        "forecast_terciles.png",
        "skill_rpss.png",
        "skill_correlation.png",
    ):

        required_files.append(
            output / "figures" / filename
        )

    if not all(
        p.is_file() and p.stat().st_size > 0
        for p in required_files
    ):

        return None

    saved = json.loads(
        (output / "configuration.json").read_text(
            encoding="utf-8"
        )
    )

    for key, value in saved.items():

        if key in config:

            if json.dumps(
                value,
                sort_keys=True,
            ) != json.dumps(
                config[key],
                sort_keys=True,
            ):

                return None

    table = pd.read_csv(path)

    required_columns = {
        "season",
        "initialization",
        "forecast_year",
        "method",
        "rmse",
        "pearson_r",
        "msss",
        "rpss",
    }

    if not required_columns.issubset(table.columns):
        return None

    if len(table) != len(config["methods"]):
        return None

    if set(table.method) != set(config["methods"]):
        return None

    if not (table.season == config["target"]).all():
        return None

    if not (table.initialization == config["init"]).all():
        return None

    if not (
        table.forecast_year == config["forecast_year"]
    ).all():

        return None

    if not np.isfinite(table.rpss).all():
        return None

    climatology = table.loc[
        table.method == "climatology",
        "rpss",
    ]

    if (
        len(climatology) != 1
        or not np.isclose(
            climatology.iloc[0],
            0.0,
            atol=1e-10,
        )
    ):

        return None

    return table


#Verification mask

def comparison_masks(results, obs):

    common = np.isfinite(obs).all("year")

    forecast_common = common.copy()

    coverage = []

    for name, result in results.items():

        xr.align(
            result.cv_deterministic,
            obs,
            join="exact",
        )

        cv_valid = (
            np.isfinite(
                result.cv_deterministic
            ).all("year")
            & np.isfinite(
                result.cv_probability
            ).all(("year", "tercile"))
        )

        forecast_valid = (
            np.isfinite(result.forecast)
            & np.isfinite(
                result.forecast_probability
            ).all("tercile")
        )

        common = common & cv_valid

        forecast_common = (
            forecast_common & forecast_valid
        )

        coverage.append({
            "method": name,
            "valid_cv_cells": int(cv_valid.sum()),
            "valid_forecast_cells": int(
                forecast_valid.sum()
            ),
        })

    if not bool(common.any()):

        raise ValueError(
            "No common verification cells."
        )

    if not bool(forecast_common.any()):

        raise ValueError(
            "No common forecast cells."
        )

    print(
        "\nCommon verification cells:",
        int(common.sum()),
    )

    print(
        "Common forecast cells:",
        int(forecast_common.sum()),
    )

    return (
        common,
        forecast_common,
        pd.DataFrame(coverage),
    )


# Climatology verification

def verify_climatology(truth, common):

    reference = xr.ones_like(
        truth,
        dtype=np.float64,
    ).expand_dims(
        tercile=[0, 1, 2]
    ).transpose(
        "year",
        "tercile",
        "lat",
        "lon",
    ) / 3.0

    reference = reference.where(common)

    score = ds.skill(
        reference,
        truth,
        metrics=["rpss"],
        spatial=True,
        loo_boundaries=True,
        cv_window=CV_WINDOW,
    ).scores["rpss"]

    print(
        "Uniform-reference RPSS:",
        score,
    )

    if (
        not np.isfinite(score)
        or not np.isclose(
            score,
            0,
            atol=1e-10,
        )
    ):

        raise AssertionError(
            "Uniform-reference RPSS must be zero. "
            f"Found {score}."
        )


# Verification comparaison

def verify_methods(
    results,
    timings,
    obs,
    config,
    output,
):

    common, forecast_common, coverage = (
        comparison_masks(
            results,
            obs,
        )
    )

    coverage.to_csv(
        output / "method_coverage.csv",
        index=False,
    )

    truth = obs.where(common)

    save_netcdf(
        xr.Dataset({
            "verification": common.astype("int8"),
            "forecast": forecast_common.astype("int8"),
        }),
        output / "comparison_masks.nc",
    )

    verify_climatology(
        truth,
        common,
    )

    rows = []

    maps = {
        "deterministic": {},
        "probability": {},
        "rpss": {},
        "correlation": {},
    }

    for name, result in results.items():

        print(
            f"Verifying {name}",
            flush=True,
        )

        det_report = ds.skill(
            result.cv_deterministic.where(common),
            truth,
            metrics=[
                "rmse",
                "pearson_r",
                "msss",
            ],
            spatial=True,
        )

        prob_report = ds.skill(
            result.cv_probability.where(common),
            truth,
            metrics=["rpss"],
            spatial=True,
            loo_boundaries=True,
            cv_window=CV_WINDOW,
        )

        rows.append(dict(
            region="Africa",
            season=config["target"],
            initialization=config["init"],
            forecast_year=config["forecast_year"],
            model=MODEL,
            method=name,
            resolution_deg=RESOLUTION,
            **det_report.scores,
            **prob_report.scores,
            seconds=timings[name],
            years=obs.sizes["year"],
            common_cells=int(common.sum()),
        ))

        skill = xr.Dataset({
            "rmse": det_report.spatial["rmse"],
            "pearson_r": det_report.spatial["pearson_r"],
            "msss": det_report.spatial["msss"],
            "rpss": prob_report.spatial["rpss"],
        })

        skill.attrs.update({
            "season": config["target"],
            "season_label": config["season_label"],
            "initialization": config["init"],
            "year_convention": "season_start",
        })

        skill["rmse"].attrs["units"] = "mm"

        save_netcdf(
            skill,
            output / f"{name}_skill.nc",
        )

        maps["deterministic"][name] = (
            result.forecast.where(
                forecast_common
            )
        )

        maps["probability"][name] = (
            result.forecast_probability.where(
                forecast_common
            )
        )

        maps["rpss"][name] = (
            prob_report.spatial["rpss"]
        )

        maps["correlation"][name] = (
            det_report.spatial["pearson_r"]
        )

    table = pd.DataFrame(rows).sort_values(
        "rpss",
        ascending=False,
    )

    table.to_csv(
        output / "method_comparison.csv",
        index=False,
    )

    return table, maps


# Maps

def plot_results(maps, config, figures):

    label = (
        f"Africa | {config['season_label']} "
        f"| {MODEL} | {RESOLUTION}° "
        f"| Init {config['init']}"
    )

    first = season_label(
        config["target"],
        HINDCAST[0],
    )

    last = season_label(
        config["target"],
        HINDCAST[1],
    )

    history = (
        f"Africa | {first} to {last}"
    )

    save_figure(
        plot_matrix(
            maps["deterministic"],
            ncols=3,
            cmap="YlGnBu",
            vmin=0,
            cbar_label=(
                "Seasonal accumulated rainfall (mm)"
            ),
            suptitle=(
                f"{label}\n"
                "Seasonal rainfall forecasts"
            ),
        ),
        figures,
        "forecast_deterministic.png",
    )

    save_figure(
        plot_matrix(
            maps["probability"],
            ncols=3,
            style=TercileStyle.named("acmad"),
            legend=True,
            suptitle=(
                f"{label}\n"
                "Tercile probability forecasts"
            ),
        ),
        figures,
        "forecast_terciles.png",
    )

    save_figure(
        plot_matrix(
            maps["rpss"],
            ncols=3,
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            center=0,
            cbar_label="RPSS (fraction)",
            suptitle=(
                f"{history}\n"
                "Cross-validated RPSS"
            ),
        ),
        figures,
        "skill_rpss.png",
    )

    save_figure(
        plot_matrix(
            maps["correlation"],
            ncols=3,
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            center=0,
            cbar_label="Pearson r",
            suptitle=(
                f"{history}\n"
                "Cross-validated temporal correlation"
            ),
        ),
        figures,
        "skill_correlation.png",
    )


# If one season

def run_season(
    config,
    output,
    resume=True,
    reverify=False,
):

    methods = config["methods"]

    print_configuration(
        config,
        output,
    )

    # ----------------------------------------------------------
    # Fast reuse of an entirely completed benchmark.
    # No data download, training or verification is repeated.
    # ----------------------------------------------------------

    if resume and not reverify:

        previous = completed_table(
            config,
            output,
        )

        if previous is not None:

            print("\n" + "=" * 72)

            print(
                "COMPLETE BENCHMARK FOUND — "
                f"{config['season_label']}"
            )

            print("Reusing existing results.")

            print("=" * 72)

            print(
                previous.to_string(index=False)
            )

            return previous

    inputs = output / "inputs"

    figures = output / "figures"

    for folder in (
        output,
        inputs,
        figures,
        STATIC_INPUTS,
    ):

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    check_environment(methods)

    (output / "configuration.json").write_text(
        json.dumps(
            config,
            indent=2,
        ),
        encoding="utf-8",
    )

    (output / "method_notes.json").write_text(
        json.dumps(
            METHOD_NOTES,
            indent=2,
        ),
        encoding="utf-8",
    )

    pd.DataFrame([
        {
            "method": method,
            "reason": reason,
        }
        for method, reason in EXCLUDED.items()
    ]).to_csv(
        output / "excluded_methods.csv",
        index=False,
    )

    h, f, obs = fetch_inputs(
        config,
        inputs,
        resume,
    )

    aux = {}

    results = {}

    timings = {}

    for name in methods:

        print("\n" + "-" * 64)

        print(
            f"METHOD: {name} | "
            f"SEASON: {config['season_label']}",
            flush=True,
        )

        print("-" * 64)

        result_file = output / f"{name}.nc"

        # Resume individual completed methods.

        if resume and result_file.is_file():

            print(
                f"  Loading existing results for {name}",
                flush=True,
            )

            result = load_previous_result(
                result_file,
                name,
                config,
                obs,
            )

            results[name] = result

            timings[name] = float(
                result.attrs.get(
                    "elapsed_seconds",
                    np.nan,
                )
            )

            print(
                f"  Reused {name} successfully.",
                flush=True,
            )

            continue

        # Defer CHELSA data acquisition.

        if (
            name in ("chelsa", "chelsa_full")
            and "chelsa" not in aux
        ):

            aux.update(
                load_chelsa(
                    obs,
                    config,
                    inputs,
                )
            )

        started = perf_counter()

        result = evaluate_method(
            name,
            h,
            f,
            obs,
            aux,
            config,
            output,
        )

        elapsed = perf_counter() - started

        result.attrs["elapsed_seconds"] = elapsed

        save_netcdf(
            result,
            result_file,
        )

        results[name] = result

        timings[name] = elapsed

        print(
            f"  Completed {name} "
            f"in {elapsed:.2f} seconds",
            flush=True,
        )

    print(
        "\nStarting common-reference verification...",
        flush=True,
    )

    table, maps = verify_methods(
        results,
        timings,
        obs,
        config,
        output,
    )

    print(
        "\nGenerating continental maps...",
        flush=True,
    )

    plot_results(
        maps,
        config,
        figures,
    )

    print("\n" + "=" * 72)

    print(
        "FINAL BENCHMARK RESULTS — "
        f"{config['season_label']}"
    )

    print("=" * 72)

    print(
        table.to_string(index=False)
    )

    print("\nOutputs:", output)

    return table


def main():

    parser = argparse.ArgumentParser(
        description=(
            "AfricaS2S continental seasonal rainfall "
            "methodology benchmark."
        )
    )

    parser.add_argument(
        "--season",
        nargs="+",
        type=str.upper,
        choices=[*SEASONS, "ALL"],
        help=(
            "One or several target seasons. "
            "Example: --season OND JJA DJF"
        ),
    )

    parser.add_argument(
        "--init",
        nargs=2,
        metavar=("MONTH", "YEAR"),
        help=(
            "Optional explicit initialization. "
            "Example: --init Dec 2026"
        ),
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Run climatology, CCA, EREG "
            "and PyCPT only."
        ),
    )

    parser.add_argument(
        "--plan",
        action="store_true",
        help=(
            "Display calendar alignment and "
            "cache status without downloading data."
        ),
    )

    parser.add_argument(
        "--reverify",
        action="store_true",
        help=(
            "Reuse saved predictions and recompute "
            "verification tables and figures."
        ),
    )

    parser.add_argument(
        "--no-resume",
        action="store_true",
        help=(
            "Recompute existing predictions. "
            "Existing result files will be replaced."
        ),
    )

    parser.add_argument(
        "--keep-going",
        action="store_true",
        help=(
            "Continue to subsequent seasons "
            "if one season fails."
        ),
    )

    args = parser.parse_args()

    methods = (
        QUICK_METHODS
        if args.quick
        else METHODS
    )

    requested = (
        args.season
        if args.season
        else RUN_SEASONS
    )

    if "ALL" in requested:

        if len(requested) != 1:

            parser.error(
                "Use ALL alone."
            )

        targets = list(SEASONS)

    else:

        targets = list(dict.fromkeys(
            target.upper()
            for target in requested
        ))

    if not targets:

        parser.error(
            "Select at least one season."
        )

    if args.init is not None and not args.season:

        parser.error(
            "Specify --season when using --init."
        )

    if args.no_resume and args.reverify:

        parser.error(
            "--no-resume and --reverify "
            "cannot be combined."
        )

    resume = RESUME and not args.no_resume

    if args.reverify:
        resume = True

    # Validate every requested calendar before
    # starting an expensive download.

    experiments = []

    for target in targets:

        try:

            config, output = experiment_configuration(
                target,
                methods,
                init_override=args.init,
            )

        except ValueError as exc:

            parser.error(str(exc))

        experiments.append(
            (config, output)
        )

    if args.plan:

        for config, output in experiments:

            print_configuration(
                config,
                output,
            )

            cached = completed_table(
                config,
                output,
            )

            if cached is not None:

                print(
                    "Cache status: COMPLETE"
                )

            else:

                existing = [
                    name
                    for name in methods
                    if (output / f"{name}.nc").is_file()
                ]

                print(
                    "Saved method files:",
                    f"{len(existing)}/{len(methods)}",
                )

        return

    started = perf_counter()

    tables = []

    failures = []

    for config, output in experiments:

        try:

            table = run_season(
                config,
                output,
                resume=resume,
                reverify=args.reverify,
            )

            table = table.copy()

            table["season_label"] = (
                config["season_label"]
            )

            table["season_start"] = (
                config["season_start"]
            )

            table["season_end"] = (
                config["season_end"]
            )

            table["year_convention"] = (
                "season_start"
            )

            table["rainfall_units"] = "mm"

            table["lead_months"] = ",".join(
                str(lead)
                for lead in config["lead_months"]
            )

            tables.append(table)

        except Exception as exc:

            if not args.keep_going:
                raise

            failures.append({
                "season": config["target"],
                "initialization": config["init"],
                "error": str(exc),
            })

            print(
                f"FAILED {config['season_label']}: "
                f"{exc}",
                flush=True,
            )

    if not tables:

        raise RuntimeError(
            "No requested benchmark completed."
        )

    combined = pd.concat(
        tables,
        ignore_index=True,
    )

    combined = combined.sort_values(
        [
            "season_start",
            "initialization",
            "rpss",
        ],
        ascending=[
            True,
            True,
            False,
        ],
    )

    mode = (
        "quick"
        if args.quick
        else "full"
    )

    completed_seasons = [
        f"{c['target']}_{c['init'].replace('-', '')}"
        for c, output in experiments
        if c["target"] in set(combined["season"])
    ]

    selection = "_".join(
        completed_seasons
    )

    combined_file = (
        OUTPUT_ROOT
        / (
            f"benchmark_africa_{selection}_"
            f"{RESOLUTION:g}deg_{mode}.csv"
        )
    )

    combined.to_csv(
        combined_file,
        index=False,
    )

    print("\n" + "=" * 72)

    print("COMBINED AFRICA BENCHMARK RESULTS")

    print("=" * 72)

    print(
        combined.to_string(index=False)
    )

    elapsed = perf_counter() - started

    print(
        f"\nTotal execution time: "
        f"{elapsed / 60:.2f} minutes"
    )

    print("Combined CSV:", combined_file)

    if failures:

        print("\nSEASONS THAT FAILED")

        print(
            pd.DataFrame(failures).to_string(
                index=False
            )
        )

        raise SystemExit(1)


if __name__ == "__main__":

    main()

