# **Running the JGI Integration Workflow**

This guide covers running the workflow once the container is up: the stages, the configuration and run hashes, the notebook and the command line, resuming runs, and running on an HPC cluster. Stage the inputs and start the container first, following [setup.md](setup.md).

## **Two ways to run, one result**

- **Notebook:** `workflow.ipynb`, one stage per cell, with figures shown inline.
- **Command line:** `jgi-integrate run`, all stages without figures on screen (they are saved to disk). Use it in a JupyterLab terminal, on an HPC node or in a slurm job.

Both call the same stage functions (`tools/pipeline.py`), so they give identical results.

## **Stages**

Setting up the analysis (`build_analysis`, the notebook's project cell) loads each data type's raw data and annotation tables. The stages then run in order:

| Stage | What it does |
|---|---|
| `link` | Renames each data type's samples to the shared names of the link table and keeps the samples present in every data type. |
| `filter` | Checks the input scale and removes rarely detected or very low features (raw input only). |
| `normalize` | Normalizes samples and transforms to log2 (tx: log2 counts per million; mx/px: log2, with non-detects set to a floor). |
| `outlier_filter` | Removes features whose replicates disagree. The features that remain are integrated and tested. |
| `scale` | Z-scores each feature, across samples (`paired`) or across condition medians (`unpaired`). |
| `integrate` | Stacks the data types into one matrix. |
| `select_features` | Selects the most variable features for grouping. |
| `annotate` | Attaches every knowledge-driven annotation (the KEGG and ModelSEED layers shared by genes and metabolites, GO, KO, EC, COG, compound classes, ...). |
| `group_features` | Finds data-driven groups of features that co-vary across samples. |
| `latent_factors` | Fits shared latent factors across data types (MOFA+; paired runs only). |
| `build_explorer` | Runs every statistical test (design effects, set tests, the coherence and enrichment tests of Knowledge Groups) and precomputes the interactive explorer's data. |

No filter depends on the differences between sample groups, so the filters do not bias the tests. [output_files_explained.md](output_files_explained.md#3-how-the-results-were-generated) describes each step and its output files.

## **Configuration and run hashes**

The settings are in three files in `input_data/config/`:

| File | Contents | Reference |
|---|---|---|
| `project.yml` | Project name, datasets, paths, and the experimental design | [project_config_parameters_explained.md](project_config_parameters_explained.md) |
| `data_processing.yml` | Inputs, filtering, normalization and outlier filter of each dataset | [data_processing_config_parameters_explained.md](data_processing_config_parameters_explained.md) |
| `analysis.yml` | Integration, feature selection, grouping, latent factors and annotation | [analysis_config_parameters_explained.md](analysis_config_parameters_explained.md) |

Each run's results go to folders named by a hash of the settings: `Dataset_Processing--<D>` from `data_processing.yml` and, inside it, `Analysis--<A>` from `analysis.yml` (the first 8 characters of a SHA-256 hash of the file's content). So:

- Changing a setting makes a new folder; earlier results are kept, never overwritten.
- Changing only an analysis setting reuses the processed data of the same `Dataset_Processing--<D>` folder.
- Running the same settings again reuses every output that already exists and computes only the missing ones.
- `project.yml` is not hashed. Editing its `design` only rebuilds the explorer's tests of that run.

The hashes identify the settings, not the code version: `run_manifest.json` records the code (see [Reproducibility](#reproducibility)).

```text
output_data/
├── cache/                                   # KEGG, GO and ModelSEED reference files, shared by all runs
└── <project_name>/
    ├── configs/                             # the exact settings of every run, named by its hashes
    │   ├── Dataset_Processing--<D>_Analysis--<A>_project_config.yml
    │   ├── Dataset_Processing--<D>_Analysis--<A>_data_processing_config.yml
    │   └── Dataset_Processing--<D>_Analysis--<A>_analysis_config.yml
    ├── notebooks/                           # notebook runs only: the notebook as it was at the end of the run
    └── Dataset_Processing--<D>/
        ├── transcriptomics/                 # per-dataset processing results
        ├── metabolomics/
        └── Analysis--<A>/                   # integration, grouping, latent factors, explorer/ and run_manifest.json
```

## **Option A: the notebook**

1. In JupyterLab's file browser, double-click `workflow.ipynb` (in the folder JupyterLab opens in, `/home/jovyan/work`).
2. Check that the kernel, shown at the top right, is **JGI Integration**. If not, click the kernel name and select it.
3. Run all cells: **Run → Run All Cells**. Each cell runs one stage and prints its progress; figures appear under the cells and are also saved to `output_data`.
4. The last cells start the explorer for this run (see [Explore the results](#explore-the-results)).

To change settings, open the files in `input_data/config/` from the file browser, edit and save them, then run all cells again from the top. The first cells read the configuration.

To resume or re-run a saved run in the notebook, set its hashes in the project cell and point `config_dir` at the saved configs:

```python
project = objs.Project(config_dir="/home/jovyan/work/output_data/<project_name>/configs",
                       data_processing_hash="a1b2c3d4", analysis_hash="e5f6g7h8", overwrite=False)
```

**Looking at results in the notebook.** The `analysis` object holds the integrated tables and one dataset object per data type, in the order of `project.dataset_list`. For example:

```python
tx, mx = analysis.datasets
tx.outlier_filtered_data           # the final log2 data of the transcripts
analysis.integrated_data           # z-scored features of all data types
analysis.feature_annotation_table  # every annotation of every integrated feature
analysis.feature_network_node_table  # the Data Group of each grouped feature
vars(analysis).keys()              # everything else the object holds
```

## **Option B: the command line**

Open a terminal in JupyterLab (**File → New → Terminal**). `jgi-integrate` works from any folder.

| Command | What it does |
|---|---|
| `jgi-integrate list` | Lists every run: project, data-processing and analysis hashes, grouping method, whether its saved configs hash to its name (`configs_ok`), whether its groups and explorer data exist, and when it last changed. `--paths` adds each run's folder. |
| `jgi-integrate run` | Runs all stages with the settings in `input_data/config`. When it finishes, it prints the `explore` command for the run. |
| `jgi-integrate explore -d <D> -a <A>` | Starts the explorer for a run (see below). |
| `jgi-integrate build-explorer -d <D> -a <A>` | Rebuilds only the explorer data of a run (`--force` rebuilds it even when it is up to date). |

Options of `run`:

| Option | Meaning |
|---|---|
| `-d/--data-processing-hash`, `-a/--analysis-hash` | Re-run or resume a saved run with its saved settings (both together; hashes from `jgi-integrate list`). |
| `--config-dir DIR` | Folder with `project.yml`, `data_processing.yml` and `analysis.yml`. Default: `input_data/config`, or the project's saved `configs/` when `-d`/`-a` are given. |
| `--start-at STAGE`, `--stop-after STAGE` | Run part of the workflow. Earlier stages' outputs are read from disk. |
| `--skip STAGE ...`, `--no-explorer` | Skip stages (`--no-explorer` skips `build_explorer`). |
| `--overwrite` | Recompute stages even if their outputs exist. |
| `--explorer-config FILE` | Optional `explorer.yml` (see [explorer.md](explorer.md#settings-exploreryml-optional); not part of the run hash). |
| `--log-file FILE`, `-v` | Also write the log to a file; verbose logging. |

```bash
jgi-integrate run                                   # a new run from input_data/config
jgi-integrate run -d a1b2c3d4 -a e5f6g7h8           # resume a saved run
jgi-integrate run -d a1b2c3d4 -a e5f6g7h8 --overwrite   # recompute it from scratch
```

Inside the container no folder options are needed: the image sets `JGI_CONFIG_DIR=/home/jovyan/work/input_data/config`, and the results folder comes from `results_path` and `project_name` in its `project.yml`. Outside the container, pass `--config-dir` (and `--results-dir` to `list`, `--project-dir` or `--analysis-dir` to `explore` and `build-explorer`), or set `JGI_CONFIG_DIR`. In a local checkout, call `bin/jgi-integrate`; it uses the environment in `venv/.venv` (created with `uv sync`) whichever Python comes first on the `PATH`.

## **Explore the results**

The explorer is an interactive web app for one finished run; [explorer.md](explorer.md) describes it. Start it in one of these ways, then open **http://localhost:8050**:

```bash
jgi-integrate explore -d a1b2c3d4 -a e5f6g7h8      # a run, by its hashes
jgi-integrate explore --bundle /path/to/explorer   # a copied explorer/ folder; nothing else from the run is needed
```

The terminal stays busy while the explorer runs; press **Ctrl+C** to stop it. Only one explorer can use port 8050 at a time (`--port` picks another). If the run's explorer data are missing or out of date, `explore` builds them first, which can take several minutes.

From the notebook (its last cell), the explorer runs in the background and keeps running if you restart or close the notebook:

```python
from tools.explorer_launch import start_explorer, stop_explorer
start_explorer(project.analysis_dir)   # or any run's Analysis--<A> folder
stop_explorer()
```

**Where it listens.** Inside Docker the explorer listens on all interfaces, so the published port works: the container must publish 8050 (the supplied `docker-compose.yml` does). Everywhere else, including apptainer or shifter on a shared HPC node, it listens on localhost only, so other users cannot reach it. Override this with `--host` or the `JGI_EXPLORER_HOST` environment variable.

## **Running on an HPC cluster**

- **Login node.** Use it only for `list` and small runs; most centers limit CPU and memory there. Hierarchical clustering of 25,000 features needs about 5–10 GB of memory.
- **Slurm job.** `scripts/slurm_run.sbatch` runs the same container image with apptainer/singularity, podman-hpc or shifter (set `RUNTIME`). Submit it from outside the container; the job starts the container itself.

  ```bash
  RUNTIME=apptainer sbatch scripts/slurm_run.sbatch /path/input_data /path/output_data
  EXTRA_ARGS="--stop-after group_features" sbatch scripts/slurm_run.sbatch /path/input_data /path/output_data   # split a long run
  ```

- **Viewing the results.** Either copy the run's small `explorer/` folder to your laptop and run `jgi-integrate explore --bundle <folder>` there, or run `explore` on the cluster and tunnel the port with `ssh -L 8050:localhost:8050 <host>`, then open `http://localhost:8050` locally.

## **Reproducibility**

- `configs/` keeps the exact text of the settings that were hashed when each run started, so editing the active files during a run cannot save them under the wrong hash. `jgi-integrate list` flags saved configs that do not hash to their run's name (`configs_ok = False`).
- `Analysis--<A>/run_manifest.json` records the command, the workflow's git commit (`git_sha`), the host, the slurm job ID, and the time each stage took.
- To reproduce a run elsewhere, put the raw inputs and link table at the paths of its saved `project.yml`, place its `configs/` folder at `output_data/<project_name>/configs/`, and run `jgi-integrate run -d <D> -a <A>` with the image of its `git_sha`. [output_files_explained.md](output_files_explained.md#8-reproducing-the-results) lists what can still differ.

## **Working in JupyterLab**

- **Stopping the container.** Press **Ctrl+C** in the `start.command` window, or close it. Alternatively, stop the `jgi-integration` container in Docker Desktop (**Containers** tab, Stop button) or run `docker stop jgi-integration` in another terminal. Files in `input_data` and `output_data` are kept.
- **Paths.** JupyterLab opens in `/home/jovyan/work`, which holds `workflow.ipynb`, `input_data/` and `output_data/`. The last two are your computer's `project_data` folders, so results written there stay on your computer.
- **Deleting folders.** JupyterLab's file browser does not delete folders that contain files. Delete them on your computer, or in a JupyterLab terminal with `rm -rf <folder>`.
- **Notebook jumps while scrolling.** Open **Settings → Settings Editor**, search for "windowing", and set **Windowing mode** to `none`.
- See the [JupyterLab documentation](https://jupyterlab.readthedocs.io/) for the interface itself.
