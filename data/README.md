# Tribos data directory

> **Tribos**: a research partner for engineering, physics and mathematics
> **Made by ChronoStrider Engineering**

To analyse a dataset, attach it in the app. Uploads accept CSV, TSV, XLSX, Parquet, JSON, HDF5 (`.h5`, `.hdf5`) and
MAT tables, and PDF papers. They are kept in the per-user upload store (`TRIBOS_UPLOAD_ROOT`), not here.

This folder is the default root for dataset paths typed into a question; `TRIBOS_DATASET_ROOTS` overrides it, see
`tribos/datasets/paths.py`. The question parser recognises only `.h5ad` and `.zarr` paths, and no tool registered by
default reads those formats, so a typed path such as `data/run.csv` is not opened.

With `TRIBOS_DATA_DIR` unset, a local server also writes its state here: `jobs/`, `router/`, `feedback/`, `files/` and
`lemma_library.json`. Git ignores these and `*.h5ad`. Keep other large datasets out of the repository as well.
