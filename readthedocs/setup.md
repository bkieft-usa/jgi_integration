# **Setting Up the JGI Integration Workflow**

## **Introduction**

This guide covers the current input-data layout and how to launch the workflow. The container reads project files from `input_data` and writes generated tables, plots, and other results to the sibling `output_data` directory. Data are staged locally before running; the workflow does not download transcriptomics or metabolomics source data during setup.

The examples use Unix-style paths. Substitute your own host path where needed.

## **Prerequisites**

The workflow runs on macOS and Linux.

- **macOS:** install [Docker Desktop](https://www.docker.com/products/docker-desktop).
- **Linux:** install [Docker Engine](https://docs.docker.com/engine/install/) with the Compose plugin (`docker compose`), or Docker Desktop.
- **Windows:** use WSL. Install WSL with an Ubuntu distribution (`wsl --install` in PowerShell), then Docker Desktop with WSL integration turned on for that distribution. Keep the project folder inside the Linux file system (e.g. `~/project_data`, not `/mnt/c/...`) and follow the Linux instructions from an Ubuntu terminal. There is no native Windows image.

In Docker Desktop, give Docker enough memory: **Settings → Resources → Memory**, at least 12 GB if your computer has 16 GB. With less, large runs can be stopped partway through for lack of memory.

[Cytoscape Desktop](https://cytoscape.org/download.html) is optional for opening generated `.graphml` network files.

## **Input Directory Layout**

Keep the supplied project and container files in place. The `raw_data` subfolder names must agree with each dataset's `dataset_dir` in `config/data_processing.yml`; the project config's `raw_data_path` must point to this `raw_data` directory.

```text
project_data/
├── input_data/
│   ├── config/
│   │   ├── project.yml
│   │   ├── data_processing.yml
│   │   └── analysis.yml
│   ├── docker-compose.yml
│   ├── start.command                 # starts the container and opens JupyterLab
│   ├── link_table.csv
│   └── raw_data/
│       ├── transcriptomics/          # dataset_dir for datasets.tx
│       │   ├── counts.csv
│       │   ├── genes.gff3             # one *.gff3: ID mapping and genome context
│       │   └── *_annotation_table.tsv # organism-specific; see below
│       └── metabolomics/              # dataset_dir for datasets.mx
│           ├── standard/              # datasets.mx.method: standard
│           │   └── <chromatography>/  # e.g. HILIC, C18
│           │       ├── *_<positive|negative>_peak-height-filtered-3x-exctrl.csv
│           │       ├── *_<positive|negative>_gnps2-fbmn-library-results.tsv
│           │       └── *_<positive|negative>_filtered_pairs.tsv     # optional
│           └── everything_bagel/      # datasets.mx.method: everything_bagel
│               └── <chromatography>/
│                   └── <POS|NEG>/
│                       ├── aligned_features.csv
│                       ├── merged_feature_library_search_results.tsv
│                       ├── filtered_pairs.tsv                       # optional
│                       └── formula_consensus.tsv                    # optional
└── output_data/                       # created/filled by workflow
```

The names `transcriptomics` and `metabolomics` are the defaults in the example data-processing config, not fixed API names. If you change either `dataset_dir`, use that exact folder name beneath `raw_data`. The folder below `metabolomics/` is the configured `datasets.mx.method`, and each chromatography folder name must match an entry in `datasets.mx.chromatography`.

Sample metadata comes only from the link table (see [Metadata Link Table](#metadata-link-table)); no per-dataset metadata files are needed. Other files in the raw-data folders, such as JGI `*_metadata.tab` or `raw_metadata.csv` files, are ignored.

## **Transcriptomics Input**

The current workflow reads `raw_data/<tx dataset_dir>/counts.csv` as a comma-separated file. Its first column contains gene identifiers; all remaining columns are numeric sample counts. The workflow adds the `tx_` prefix to IDs that do not already have it. Sample-column names are the raw TX sample names used in the link table.

### **Transcript Annotation Files by Origin**

The workflow reads every tab-separated file whose name ends in `_annotation_table.tsv` placed directly in the transcriptomics raw-data directory, and keeps all of its columns. At least one is required. The first column of each table holds the gene identifiers; its header does not matter (the workflow renames it). Set `datasets.tx.gff_quant_id` in `config/data_processing.yml` to the GFF3 attribute holding the identifiers of `counts.csv`, and `gff_annot_id` to the attribute holding those of the annotation tables. When they are the same identifiers, set both to the same attribute; when they differ (e.g. protein IDs in the annotations, gene IDs in the counts), the GFF3 file links them (see below).

Set `datasets.tx.gff_feature_type` to the GFF3 record type (third column) that carries that attribute, so each feature is read once: usually `CDS` for bacteria, `gene` for algae, and `mRNA` for plants. Metagenome annotation processing is not implemented.

| Origin / typical `gff_feature_type` | Typical JGI annotation files and their columns | GFF3 mapping |
|---|---|---|
| Bacteria / `CDS` | Filenames containing `cog_annotation_table`: the identifier, `cog_id`, `cog_name`; `ipr_annotation_table`: the identifier, `iprid`, `iprdesc`, `go_info`; `kegg_annotation_table`: the identifier, `ko_id`, `ko_name`; `pfam_annotation_table`: the identifier, `pfam_id`, `pfam_name`; `tigrfam_annotation_table`: the identifier, `tigrfam_id`, `tigrfam_name`. | The selected identifier attribute must be on GFF3 `CDS` records; the GFF3 `product` is the fallback gene name. |
| Algal / `gene` | `go_annotation_table`: the identifier, `gotermId`, `goName`, `gotermType`, `goAcc`; `ipr_annotation_table`: the identifier, `iprId`, `iprDesc`; `kegg_annotation_table`: the identifier, `ecNum`, `definition`; `kog_annotation_table`: the identifier, `kogid`, `kogdefline`. | The selected identifier attribute must be on GFF3 `gene` records; the GFF3 `product_name` is the fallback gene name. |
| Plant / `mRNA` | `kegg_annotation_table.tsv` with the identifier as its first column; optional annotation columns include `Pfam`, `Panther`, `KOG`, `KEGG/ec`, `KO`, `GO`, `Best-hit-arabi-name`, `arabi-symbol`, and `arabi-defline`. | The selected identifier attribute must be on GFF3 `mRNA` records; the annotation table's `arabi-defline` usually names the gene. |

Keep the other column headers as delivered: the workflow recognizes annotation types (GO, InterPro, KOG, KO, ...) and gene names by them, and `annotation_columns` names the EC and KO columns (see [data processing parameters](data_processing_config_parameters_explained.md#annotation-columns)). The log reports how many `counts.csv` identifiers have annotations; it warns when fewer than half do, and the run stops when none do.

### **GFF3 File**

Place one `*.gff3` file (any name) in the raw-data folder; several `*.gff3` files stop the run. The workflow reads only its rows of type `gff_feature_type` and uses them for two things:

- **ID mapping.** When the annotation tables use a different identifier than `counts.csv` (`gff_annot_id` differs from `gff_quant_id`), each GFF3 row carrying both attributes links the two. Annotation rows of one counts identifier (for example the isoforms of a plant gene, `pacid` → `Parent`) are merged, their distinct values joined with `;;`. The GFF3 file is required in this case.
- **Genome context.** The start, end, sequence and strand of each counts identifier (the smallest start and largest end of its rows, so isoforms and exons merge into one gene) are written to `gene_coordinates.csv`. The explorer uses them to show a gene's neighbours on the genome (`genomic_window` genes on each side, default 10).

A gene's name is the first name the annotation tables give it (in order: `KOfam`, `COG24_FUNCTION`, `product`, `description`, `kogdefline`, `definition`, `ko_name`, `cog_name`, `tigrfam_name`, `arabi-defline`, `pfam_name`, `iprDesc`, matched in any case), otherwise the GFF3 `product` or `product_name` attribute, otherwise its identifier. Placeholder products such as "hypothetical protein" or "uncharacterized protein" count as no name.

Without a GFF3 file the identifiers must already match, and there is no genome context; the run logs a warning.

## **Metabolomics Input**

The MX dataset reads untargeted LC-MS/MS results produced by one of two methods, chosen with `datasets.mx.method`. Each method's files sit in their own folder, `raw_data/<mx dataset_dir>/<method>/`, so a project can hold both and switch between them by changing the config. Configure `chromatography` as one folder name or a list, and `polarity` as `POS`, `NEG`, or a list such as `[POS, NEG]`.

When multiple chromatography/polarity combinations are configured, feature IDs are suffixed with chromatography and polarity (for example, `mx_123_hilic_neg`), and normalization is performed separately for each combination. Without a matching library hit, a metabolite is retained but its compound annotation fields are unassigned.

### **Standard (JGI untargeted: MZmine peak heights, GNPS2 FBMN)**

`method: standard` (the default) reads the JGI deliverables under `raw_data/metabolomics/standard/<chromatography>/`. Quantification filenames must end in `_<positive|negative>_peak-height-filtered-3x-exctrl.csv`; other files in the folder (unfiltered `*_peak-height.csv`, `*_metadata.tab`, filtering summaries) are ignored.

```text
raw_data/metabolomics/standard/HILIC/
├── study_positive_peak-height-filtered-3x-exctrl.csv
├── study_negative_peak-height-filtered-3x-exctrl.csv
├── study_positive_gnps2-fbmn-library-results.tsv
└── study_negative_gnps2-fbmn-library-results.tsv
```

The result CSV is the JGI peak-height table, already filtered by JGI against the extraction controls and to the chromatography's retention-time window. Its first column is the compound/scan identifier, followed by `row m/z`, `row retention time` and one numeric column per sample. The loader removes the m/z and RT columns, and removes the `.mzML` suffix and ` Peak height` text from sample headers before matching them to the link table.

FBMN compound annotations are optional and are read from `*library-results.tsv` files anywhere below the chromatography folder; the polarity is taken from `positive`/`negative` in the path. The table must include `#Scan#` for matching IDs; fields such as `Compound_Name`, `INCHI`, `InChIKey`, `molecular_formula`, and class fields supply annotations.

The molecular network of the FBMN task is optional. Download `nf_output/networking/filtered_pairs.tsv` from the task and save it below the chromatography folder as `<anything>_<positive|negative>_filtered_pairs.tsv`, one per polarity; several matching files stop the run. See [Molecular network and predicted formulas](#molecular-network-and-predicted-formulas).

### **Everything Bagel (GNPS2, peak areas)**

`method: everything_bagel` reads results of the GNPS2 Everything Bagel workflow. Up to four files of a GNPS2 task are used; download them into one folder per chromatography and polarity:

```text
raw_data/metabolomics/everything_bagel/C18/NEG/
├── aligned_features.csv                       # task: nf_output/feature_finding/feature_finding_results/
├── merged_feature_library_search_results.tsv  # task: nf_output/feature_library_search/
├── filtered_pairs.tsv                         # optional; task: nf_output/networking/
└── formula_consensus.tsv                      # optional; task: nf_output/formula_prediction/
```

Each file may keep the task-ID prefix that GNPS2 adds to downloaded files (`d1c73a8e…-aligned_features.csv`). A folder holding two copies of one file stops the run. The polarity folder is `POS` or `NEG`. A table whose adducts (for example `[M-H]1-`) carry the other charge stops the run, so a file placed in the wrong polarity folder is caught.

`aligned_features.csv` holds every feature Everything Bagel found, with peak areas (` Peak area` columns) for every run, extraction controls included. The loader keeps only monoisotopic features (`isotope` = `M+0`; the standard tables contain no isotope features either) and then applies `datasets.mx.blank_filter`, the same filter JGI applies to the standard tables. A feature is kept when it elutes inside the chromatography's retention-time window (defaults: HILIC 0.8–17.5 min, C18 0.5–10 min), and its highest sample value is more than 3 × its highest extraction-control value (columns containing `ExCtrl`). The log reports the feature count after each step. Sample headers lose `.mzML` and ` Peak area` before link-table matching, as above.

`merged_feature_library_search_results.tsv` holds the exact library matches of each feature (`query_scan` = feature `row ID`). Its columns are mapped to the FBMN ones, so filtering and compound matching work as for the standard method:

| Everything Bagel | FBMN equivalent |
|---|---|
| `query_scan` | `#Scan#` |
| `cosine` | `MQScore` |
| `matched_peaks` | `SharedPeaks` |
| `INCHIAUX` | `InChIKey` |
| `PREFERRED_NAME`, else `NAME` | `Compound_Name` |
| `SMILES`, `FORMULA`, `USI` | `Smiles`, `molecular_formula`, `library_usi` |
| `CHEMONT_*`, `NPCLASSIFIER_*` | ClassyFire and NPClassifier classes |

Keep `annotation_columns.inchikey_col: InChIKey`. Analog matches (`feature_analog_library_search/`) are not used: they match a library spectrum at a shifted precursor mass, so they are not identifications.

### **Molecular network and predicted formulas**

These optional files describe features without identifying them. They are shown in the explorer as context; they never count as annotations and are not tested.

- **Molecular network** (`filtered_pairs.tsv`, either method): the GNPS2 molecular-network edges (`CLUSTERID1`, `CLUSTERID2` = feature `row ID`, `Cosine`). Edges are kept when both features are in the data after the blank filter, one per pair (the higher cosine), and written to `molecular_network.csv`. The explorer groups the analysed features into molecular families (connected parts of the network) and shows the family of an unidentified feature with its identified neighbours.
- **Predicted formulas** (`formula_consensus.tsv`, Everything Bagel): `consensus_formula` and `formula_source` of each feature (`feature_id` = `row ID`). Features without a consensus formula get none; the low-confidence `raw_formula` is not used. They become the `predicted_formula` and `formula_source` columns of the annotation table. `formula_source` names the evidence: BUDDY with an estimated false-discovery rate ≤ 1% or ≤ 5%, agreement of network neighbours, or a library match.

Without these files the run logs their absence and continues.

## **Proteomics Input (optional)**

The `px` dataset uses `raw_data/<px dataset_dir>/peak-height.csv` (default `dataset_dir: proteomics`) with the same layout as the other tables: first column is the protein/feature ID, remaining columns are samples. Annotation files and formats are identical to the transcriptomics ones (see above), including `gff_quant_id`, `gff_annot_id` and `gff_feature_type` in the `px` block; the first column header of each annotation file must equal the first column header of `peak-height.csv`. Add a `px` column to the link table, a `px` block to `data_processing.yml`, and `px` to `project.dataset_list` in `project.yml`.

## **Metadata Link Table**

Set `project.link_table` in `config/project.yml` to the master table, normally `/home/jovyan/work/input_data/link_table.csv`. This CSV/TSV maps raw sample names from each quantitative table to a shared sample name. Use dataset names (`tx`, `mx`) as the column headers, not the raw-data folder names.

```csv
unique_group,tx,mx,group,treatment,timepoint
sample_01,library_001,study_01,control-day0,control,day0
sample_02,library_002,study_02,treated-day0,treated,day0
sample_03,library_003,,control-day7,control,day7
```

Requirements:

- Include one column for every configured dataset, such as `tx` and `mx`. When multiple MX chromatography/polarity combinations are configured, use one MX column per combination in the form `mx_<chromatography>_<polarity>`, e.g. `mx_hilic_neg`, `mx_c18_pos`; chromatography and `pos`/`neg` are lowercase.
- Include a `unique_group` column with the shared sample name. Every row must have a nonblank `unique_group`.
- Put the raw quantitative-table sample identifier in the dataset column. It must exactly match a sample header after the loader's normalization described above. For MX, this normally means omitting `.mzML` and ` Peak height` (standard) or ` Peak area` (everything_bagel); the same link-table column serves both methods when the runs are the same.
- Leave a dataset cell blank when that shared sample is absent from that datatype. A raw sample name may appear only once in each dataset column.
- Include a `group` column: the condition label of each sample, a combination of the metadata columns (e.g. `pH7-AM-Day1`), shared by the replicates of one condition. The outlier filter compares replicates within a group, and `unpaired` runs summarize each group.
- Optionally include a `replicate` column (the replicate number). `group` and `replicate` label, align and colour samples but are not tested as factors unless `user_settings.design` names them, for example `block: [treatment, replicate]`.
- Remaining columns are sample categories/metadata. Include every variable of the experiment (treatment, time...). Describe the experimental design (factors, repeated-measures block, contrasts) in `user_settings.design` in `project.yml`; see `project_config_parameters_explained.md`.

The link table renames each dataset's sample columns to the shared names and aligns the datasets. Only samples present in every dataset are kept: a row with a blank dataset cell (`sample_03` above) is left out of the whole run.

## **Configuration Paths**

The example container paths are:

```yaml
project:
  results_path: /home/jovyan/work/output_data
  raw_data_path: /home/jovyan/work/input_data/raw_data
  link_table: /home/jovyan/work/input_data/link_table.csv
```

In `config/data_processing.yml`, each configured dataset has a `dataset_dir` that selects its raw-data subfolder. The example values are `transcriptomics` for `tx` and `metabolomics` for `mx`. Also set `datasets.mx.chromatography` and `datasets.mx.polarity` to match the files staged above. See [project configuration parameters](project_config_parameters_explained.md) for the complete config reference.

## **Step 1: Prepare the Project Folder**

Create a project directory and place the supplied `project_data` archive contents there, or create the layout described above. Do not move `docker-compose.yml`, `start.command` or the `config` directory out of `input_data`. `output_data` is created next to `input_data` on first start if it does not exist.

If you use your own compose file, publish both ports, `8888` for JupyterLab and `8050` for the results explorer:

```yaml
    ports:
      - "127.0.0.1:8888:8888"   # JupyterLab
      - "127.0.0.1:8050:8050"   # integration explorer
```

## **Step 2: Start the Container**

**macOS:** double-click `start.command` in `input_data` in Finder. If macOS refuses to open it because it was downloaded from the internet, either go to **System Settings → Privacy & Security** and click **Open Anyway**, or run it from Terminal as `bash start.command` (see below).

**Linux (and Windows through WSL), or a macOS terminal:**

```sh
cd /path/to/project_data/input_data
./start.command
```

`start.command` starts Docker Desktop if it is not running (macOS), downloads the newest image (`ghcr.io/bkieft-usa/jgi-integration:latest`; Docker picks the build for your computer's CPU), starts the container and opens JupyterLab in your browser. If no tab opens, copy the link it prints into your browser.

Leave the `start.command` window open while you work. To finish, press **Ctrl+C** in that window, or close it; either stops the container. Your files in `input_data` and `output_data` are kept.

It stops with a message if Docker is not installed, or if another program is already using port 8888 or 8050 (for example another JupyterLab). Stop that program and run it again.

To use a specific published image instead of the newest, set its tag, e.g. `tag=1.2.0 ./start.command` for a release or `tag=sha-1a2b3c4` for a single commit (tags are listed on the [package page](https://github.com/bkieft-usa/jgi_integration/pkgs/container/jgi-integration)).

### For developers

**Working on the code.** `./start.command --dev` starts your local `ghcr.io/bkieft-usa/jgi-integration:dev` image with `dev/docker-compose-dev.yml` (copy it from `docker/docker-compose-dev.example.yml`). The dev image is the `dev` target of `docker/Dockerfile`: the release image's Python environment (in `/opt/venv`) and container settings (such as `JGI_CONFIG_DIR`, which lets `jgi-integrate` find `input_data/config` without `--config-dir`), plus the dev dependency group (pytest), without the code. The compose file mounts your `jgi_integration` checkout into the container, so code edits take effect without rebuilding. Build it once, and again whenever `docker/Dockerfile`, `venv/pyproject.toml` or `venv/uv.lock` change:

```sh
docker build --target dev -t ghcr.io/bkieft-usa/jgi-integration:dev -f docker/Dockerfile .
```

Run the tests in it with your checkout mounted: `docker run --rm -v "$PWD":/home/jovyan/work/jgi_integration ghcr.io/bkieft-usa/jgi-integration:dev bash -c 'cd jgi_integration && python -m pytest -q tests'`.

**Python packages.** `venv/pyproject.toml` lists only the packages the code imports (plus a few it uses without importing, each noted there); `venv/uv.lock` pins every package. To add one, run `uv add <package>` in `venv/`, which updates both files, then rebuild the dev image.

**Releasing.** `.github/workflows/docker-image.yml` builds `docker/Dockerfile` for linux/amd64 and linux/arm64 on every push to `main` and publishes it as `:latest` and `:sha-<commit>`. Pushing a git tag `vX.Y.Z` also publishes `:X.Y.Z` and `:X.Y`. The image contains the code of the commit that was pushed, and each run's `run_manifest.json` records that commit. The Python base image is pinned by digest at the top of `docker/Dockerfile`, so a release that changes only code changes only the small code layer, and users download just that; update the digest on purpose (the Dockerfile says how), knowing that users then download the whole image (about 0.5 GB) again. Images are published to GitHub Container Registry (`ghcr.io/bkieft-usa/jgi-integration`) with the workflow's built-in token, so no secrets are needed. The package must be public so users can pull it without logging in; set this once on the package page under **Package settings → Change visibility**.

**Packaging a project for users.** Users need only the `project_data` folder; the code comes with the image. Its `input_data/` must hold real copies (not symlinks) of `docker/start.command`, executable, and `docker/docker-compose.example.yml` renamed `docker-compose.yml`, and no `input_data/dev/`. [share_guide.md](share_guide.md) shows how to make that clean copy, pin the image version, and zip it, with or without finished example runs.

## **Step 3: Generate the Results**

Everything below happens inside JupyterLab. Choose **one** of the two ways; both run the same code and give identical results.

**Option A: the notebook.** Open `workflow.ipynb` and run all cells (see [run.md](run.md#option-a-the-notebook)). Figures are shown inline as each stage finishes.

**Option B: the terminal.** Open a terminal in JupyterLab (**File → New → Terminal**) and run:

```bash
jgi-integrate run
```

This runs every stage without showing figures (they are saved to `output_data`), using the settings in `input_data/config`. You can run it from any folder. When it finishes, it prints the command to explore the run. See [run.md](run.md) for partial runs, resuming a run, and running on an HPC cluster or under slurm.

Either way, the last stage precomputes everything the explorer needs into the run's `explorer/` folder.

## **Step 4: Explore the Results**

Start the explorer in one of these ways, then open **http://localhost:8050** in your browser.

**From the notebook.** The last cell of `workflow.ipynb` starts the explorer for the run you just made:

```python
from tools.explorer_launch import start_explorer, stop_explorer
start_explorer(project.analysis_dir)
```

It runs in the background, so you can keep using the notebook, and it keeps running if you restart or close the notebook. Run `stop_explorer()` to stop it.

**From a terminal.** Paste the command printed at the end of `jgi-integrate run`. It has this form:

```bash
jgi-integrate explore -d <data hash> -a <analysis hash>
```

The terminal stays busy while the explorer runs; press **Ctrl+C** to stop it. To find the hashes of earlier runs, run `jgi-integrate list`.

Only one explorer can use port 8050 at a time. To switch runs, stop the current one first (re-running `start_explorer` in the notebook does this for you). See [explorer.md](explorer.md) for what each page shows.
