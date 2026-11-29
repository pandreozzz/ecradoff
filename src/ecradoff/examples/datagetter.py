"""Data getter for the ecRadOff examples"""

import os
from typing import  List, Optional

from scipy import datasets
from ecradoff.ecrad.expsetup import ExperimentType

from collections import namedtuple

from ecradoff.main.config import ERA5_DATA_DIR

Example = namedtuple("Example",
                     ["id",
                      "filepaths",
                      "setup",
                      "nml_templ_path"
                      ]
                      )

def get_archive(archive_basename: str,
                dataset_types : List[str] = ["ml", "sfc"],
                examples_site : Optional[str] = None,
                storage_dir : Optional[str] = None) -> List[str]:
    """
    Fetch the archive needed for running the example.

    Parameters
    ----------
    archive_basename : str
        Base name of the archive (no extension, e.g. "era5_ecrad_2020-01-31_0200")
    dataset_types : list of str
        Types of datasets to fetch ("ml", "sfc", "pl", ...)
    examples_site : str, optional
        URL of the website hosting the archives
    storage_dir : str, optional
        Directory to store the data, if the ecradoff is on a fs with limited space

    Returns
    -------
    list of str
        Paths to the fetched datasets
    """
    from ecradoff.main.config import EXAMPLES_WEBSITE
    import os
    from pathlib import Path
    from ecradoff.main.config import ERA5_DATA_DIR

    if examples_site is None:
        examples_site = EXAMPLES_WEBSITE

    if storage_dir is None:
        storage_data_dir = ERA5_DATA_DIR
    else:
        storage_data_dir = os.path.abspath(Path(storage_dir).resolve())
        os.makedirs(storage_data_dir, exist_ok=True)

    archive_name = f"{archive_basename}.tar"
    datasets = [
        os.path.join(ERA5_DATA_DIR, f"{archive_basename}_{typ}_zarr")
        for typ in dataset_types
    ]
    print(f"Checking {archive_basename}")

    present = True
    for ds in datasets:
        print(f"Found {ds}")
        present = present and os.path.exists(ds)


    if not present:
        print("Some datasets missing")

        url_tar = os.path.join(
            examples_site,
            archive_name
        )
        url_tar_sha256 = url_tar + ".sha256"

        import urllib.request

        # prepare progressbar
        def show_progress(block_num, block_size, total_size):
            frac = block_num * block_size / total_size
            bar_length = 100
            bar = "#" * int(frac * bar_length) + "_" * (bar_length - int(frac * bar_length))
            print(f"{frac:.0%} {bar}", end="\r")

        print("Fetching sha256")
        urllib.request.urlretrieve(
            url_tar_sha256,
            os.path.join(
                storage_data_dir,
                f"{archive_name}.sha256"
            )
        )

        sha256cmd = f"(cd {storage_data_dir} && sha256sum -c {archive_name}.sha256)"

        if os.path.exists(os.path.join(storage_data_dir, f"{archive_name}.sha256")):
            r = os.system(sha256cmd)
            if r != 0:
                urllib.request.urlretrieve(
                    url_tar,
                    os.path.join(
                        storage_data_dir,
                        archive_name
                    ),
                    show_progress
                )
            else:
                print("Checksum ok")

        # Extract the tar archive
        import tarfile
        with tarfile.open(os.path.join(storage_data_dir, archive_name)) as tar:
            tar.extractall(storage_data_dir)


        if storage_data_dir != os.path.abspath(Path(ERA5_DATA_DIR).resolve()):
            os.symlink(
                os.path.join(storage_data_dir, archive_name),
                os.path.join(ERA5_DATA_DIR, archive_name)
            )
    print("Done.")

    return datasets

def get_dataset(
        fname : str,
        examples_site : Optional[str] = None,
        storage_dir : Optional[str] = None) -> str:
    """ Get a single file, no extraction, no iterations, no checks.

    Parameters
    ----------
    fname : str
        File name, with extension
    examples_site : str, optional
        URL of the website hosting the archives
    storage_dir : str, optional
        Directory to store the data, if the ecradoff is on a fs with limited space

    Returns
    -------
    str
        Path to the file on disk
    """
    from ecradoff.main.config import EXAMPLES_WEBSITE
    import os
    from pathlib import Path
    from ecradoff.main.config import ERA5_DATA_DIR

    if examples_site is None:
        examples_site = EXAMPLES_WEBSITE

    if storage_dir is None:
        storage_data_dir = ERA5_DATA_DIR
    else:
        storage_data_dir = os.path.abspath(Path(storage_dir).resolve())
        os.makedirs(storage_data_dir, exist_ok=True)

    datastore = os.path.join(storage_data_dir, fname)
    dataset = os.path.join(ERA5_DATA_DIR, fname)
    print(f"Checking {fname}")

    present = os.path.exists(dataset)

    if not present:
        print("Retrieving from web")

        url_ds = os.path.join(
            examples_site,
            fname
        )

        import urllib.request

        # prepare progressbar
        def show_progress(block_num, block_size, total_size):
            frac = block_num * block_size / total_size
            bar_length = 100
            bar = "#" * int(frac * bar_length) + "_" * (bar_length - int(frac * bar_length))
            print(f"{frac:.0%} {bar}", end="\r")


        urllib.request.urlretrieve(
            url_ds,
            datastore,
            show_progress
        )

        if not os.path.exists(datastore):
            raise ValueError("Download failed")

        if os.path.abspath(Path(datastore).resolve()) != os.path.abspath(Path(dataset).resolve()):
            try:
                os.symlink(
                    os.path.join(storage_data_dir, fname),
                    dataset
                )
            except Exception as exc:
                print(f"WARNING: Failed symlinking {datastore} to {dataset}: {exc}")

    print("Done.")

    return dataset




def get_flotsam(data_grid : str, date : str, **kwargs) -> List[str]:
    """Get Flotsam example

    Parameters
    ----------
    data_grid : str
        The grid of the data, 0200, r90, etc.
    date : str
        The date of the data, e.g. 2020-01-31

    Returns
    -------
    list of str
        Paths to the datasets
    """

    archive_basename = f"era5_ecrad_{date}_{data_grid}"
    return get_archive(archive_basename, **kwargs)

def load_example(expid : str, **kwargs) -> Example:
    """Get the example with id expid

    Parameters
    ----------
    expid : str
        Experiment id

    Returns
    -------
    list of str
        Paths to the datasets
    """
    from ecradoff.examples.definitions import EXAMPLES

    this_exp = EXAMPLES.get(expid, None)

    if this_exp is None:
        raise ValueError(f"Unknown expid {expid}")

    if this_exp.exp_type != ExperimentType.FLOTSAM:
        raise ValueError(f"Not a Flotsam expid {expid} ({this_exp.exp_type})")

    assert this_exp.exp_type == ExperimentType.FLOTSAM

    datasets = get_flotsam(this_exp.grid, this_exp.date, **kwargs)

    from ecradoff.main.config import NMLIST_DIR

    return Example(
        id=expid,
        filepaths=datasets,
        setup=this_exp,
        nml_templ_path=os.path.join(
            NMLIST_DIR,
            this_exp.nml_templ_file
        )
    )