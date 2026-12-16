import os
import sys
import yaml
import glob
import pandas as pd
import shutil
from typing import Dict, Any, List, Optional, Tuple
import platform
import subprocess
from datetime import datetime
import tools.helpers as hlp
import tools.preprocessing as prep
import tools.metadata as md
import tools.design as dz
import logging
import hashlib
import json
from pathlib import Path

log = logging.getLogger(__name__)
if not log.handlers:
    handler = logging.StreamHandler(sys.stdout)
    fmt = "\033[47m%(levelname)s - %(message)s\033[0m"
    handler.setFormatter(logging.Formatter(fmt))
    log.addHandler(handler)
    log.setLevel(logging.INFO)

# Config keys that no longer exist. Ignoring them would silently change the analysis a config describes,
# so a config that still sets one is refused with its replacement.
_REMOVED_DATASET_KEYS = {
    "replicate_handling": "removed: it filtered features on their within-group SD over the labels later tested, "
                          "which biased the tests. Use normalization_parameters.outlier_filter (method: grubbs, "
                          "params.alpha: 0.01), which removes features with one replicate departing from its "
                          "replicate group without biasing the tests.",
    "devariancing": "removed: a variance filter makes limma's p-values too small with few replicates, and the "
                    "features grouped are already the most variable ones (analysis.feature_selection, "
                    "params.max_features). Delete the devariancing block.",
    "transformation_method": "removed: raw counts become voom log2-CPM and raw MS/proteomics values become log2 "
                             "with non-detects set to 2/3 of the table minimum (normalization_parameters.imputation); nothing to choose.",
    "pseudocount": "removed with transformation_method (log2-CPM uses a fixed offset of 0.5 counts).",
}
_REMOVED_ENRICHMENT_KEYS = {
    "background": "removed: the background is every counting unit (one per compound) that carries at least one "
                  "term of the type; very broad terms are limited with max_term_fraction.",
}
# Keys that no longer change anything: the removed enrich stage's heatmap settings and the size limits of
# the removed term-in-group enrichment test. A config that still sets them is accepted with a warning.
_OBSOLETE_ENRICHMENT_KEYS = ("alpha", "bipartite_only", "top_n", "rank_by", "trend_sort_by", "trend_collapse_by",
                             "trend_agg", "selected_pathways", "label_max_chars", "trend_cmap", "missing_token",
                             "min_features_per_pathway", "min_features_per_group")


def obsolete_config_keys(config: Dict[str, Any]) -> List[str]:
    """Keys of ``analysis.pathway_enrichment`` that no longer change anything, still present in a merged
    configuration."""
    pe = (config.get('analysis') or {}).get('pathway_enrichment') or {}
    return [f"analysis.pathway_enrichment.{k}" for k in _OBSOLETE_ENRICHMENT_KEYS if k in pe]


def removed_config_keys(config: Dict[str, Any]) -> List[str]:
    """Return one message per removed key still present in a merged configuration."""
    found = []
    for ds, ds_cfg in (config.get('datasets') or {}).items():
        norm = (ds_cfg or {}).get('normalization_parameters') or {}
        found += [f"datasets.{ds}.normalization_parameters.{k} ({msg})"
                  for k, msg in _REMOVED_DATASET_KEYS.items() if k in norm]
    pe = (config.get('analysis') or {}).get('pathway_enrichment') or {}
    found += [f"analysis.pathway_enrichment.{k} ({msg})" for k, msg in _REMOVED_ENRICHMENT_KEYS.items() if k in pe]
    return found


class ConfigManager:
    """Manages configuration files with automatic hash-based tagging."""
    
    def __init__(self, config_dir: str, data_processing_hash: str = None, analysis_hash: str = None):
        self.config_dir = Path(glob.glob(config_dir)[0])
        self.target_data_hash = data_processing_hash
        self.target_analysis_hash = analysis_hash

        # Set up config file paths
        self.project_config_file = self.config_dir / "project.yml"
        self.data_processing_config_file = self.config_dir / "data_processing.yml"

        if self.target_data_hash and self.target_analysis_hash:
            # Persistent configs are restored onto the standard names in config_dir
            self.analysis_config_file = self.config_dir / "analysis.yml"
            self._load_from_persistent_configs()
        else:
            self.analysis_config_file = self._detect_analysis_config_file()
            if not self._standard_configs_exist():
                raise FileNotFoundError(
                    f"Expected project.yml, data_processing.yml and analysis.yml in {self.config_dir}"
                )

    def _detect_analysis_config_file(self) -> Path:
        """
        Detect the analysis config file in the config directory.

        Raises ``FileNotFoundError`` if ``analysis.yml`` is not found.
        """
        candidate = self.config_dir / "analysis.yml"
        if candidate.exists():
            log.info(f"Using analysis config: {candidate.name}")
            return candidate
        raise FileNotFoundError(
            f"No analysis config file found in {self.config_dir}. "
            "Expected: analysis.yml"
        )

    def _standard_configs_exist(self) -> bool:
        """Check if standard config files exist."""
        return all([
            self.project_config_file.exists(),
            self.data_processing_config_file.exists(),
            self.analysis_config_file.exists(),
        ])

    def _load_from_persistent_configs(self):
        """Load from persistent config files with specified hashes."""
        log.info(f"Loading persistent configs for hashes: {self.target_data_hash}, {self.target_analysis_hash}")

        # Look for persistent config files with the exact hash pattern
        pattern = f"Dataset_Processing--{self.target_data_hash}_Analysis--{self.target_analysis_hash}_*_config.yml"
        config_files = list(self.config_dir.glob(pattern))

        if not config_files:
            log.error(f"No persistent config files found for pattern: {pattern}")
            raise FileNotFoundError(f"Cannot find configs for the specified hashes in {self.config_dir}")

        # Group by config type
        config_mapping = {
            'project': self.project_config_file,
            'data': self.data_processing_config_file,
            'analysis': self.analysis_config_file,
        }

        found_configs = {}
        for config_file in config_files:
            name_parts = config_file.stem.split('_')
            if len(name_parts) >= 3:
                config_type = name_parts[-2]  # e.g., 'project', 'data', 'analysis'

                # Handle both 'data' and 'data_processing' naming
                if config_type in ('data', 'processing'):
                    config_type = 'data'

                if config_type in config_mapping:
                    found_configs[config_type] = config_file

        # Check if we have all required configs
        required_types = ['project', 'data', 'analysis']
        missing_types = [t for t in required_types if t not in found_configs]

        if missing_types:
            log.error(f"Missing config types: {missing_types}")
            raise FileNotFoundError(f"Cannot find all required config types for specified hashes")

        # Copy persistent configs to standard names
        for config_type, target_file in config_mapping.items():
            if config_type in found_configs:
                source_file = found_configs[config_type]
                shutil.copy2(source_file, target_file)
                log.info(f"Loaded {config_type} config from: {source_file.name}")

    def load_configs(self) -> Tuple[Dict[str, Any], str, str]:
        """
        Load all config files and generate hashes.

        ``analysis.yml`` must have a top-level ``analysis:`` key.  The sub-dict
        is extracted so that ``combined_config['analysis']`` contains the flat
        config that ``Analysis.__init__`` reads via ``self.project.config['analysis']``.
        """
        # Snapshot the exact config text that is hashed. The run record writes these
        # snapshots (not the files on disk, which may be edited while a run is going),
        # so a persistent config always hashes to the name it is saved under.
        self.config_texts = {}
        for kind, path in (('project', self.project_config_file),
                           ('data_processing', self.data_processing_config_file),
                           ('analysis', self.analysis_config_file)):
            with open(path, 'r') as f:
                self.config_texts[kind] = f.read()

        project_config = yaml.safe_load(self.config_texts['project'])
        data_processing_config = yaml.safe_load(self.config_texts['data_processing'])
        data_processing_hash = self._generate_config_hash(data_processing_config)
        raw_analysis_config = yaml.safe_load(self.config_texts['analysis'])
        analysis_hash = self._generate_config_hash(raw_analysis_config)

        # Extract the flat 'analysis' sub-dict
        if not (isinstance(raw_analysis_config, dict) and 'analysis' in raw_analysis_config):
            raise ValueError(
                f"analysis.yml must have a top-level 'analysis:' key. "
                f"Check {self.analysis_config_file}."
            )
        analysis_config = raw_analysis_config['analysis']

        # Verify hashes match if they were specified
        if self.target_data_hash and data_processing_hash != self.target_data_hash:
            log.warning(f"Data processing hash mismatch! Expected: {self.target_data_hash}, Got: {data_processing_hash}")

        if self.target_analysis_hash and analysis_hash != self.target_analysis_hash:
            log.warning(f"Analysis hash mismatch! Expected: {self.target_analysis_hash}, Got: {analysis_hash}")

        # Combine all configs; 'analysis' key holds the flat branch config dict
        combined_config = {
            **project_config,
            **data_processing_config,
            'analysis': analysis_config,
        }

        return combined_config, data_processing_hash, analysis_hash
    
    def _generate_config_hash(self, config: Dict[str, Any], length: int = 8) -> str:
        """Generate a deterministic hash from config parameters."""
        # Convert to JSON string with sorted keys for deterministic hashing
        config_str = json.dumps(config, sort_keys=True, separators=(',', ':'))
        
        # Generate SHA-256 hash
        hash_obj = hashlib.sha256(config_str.encode('utf-8'))
        full_hash = hash_obj.hexdigest()
        
        # Return truncated hash
        return full_hash[:length]
    
    def check_config_changes(self, previous_data_hash: Optional[str] = None, 
                           previous_analysis_hash: Optional[str] = None) -> Dict[str, bool]:
        """Check if configs have changed compared to previous hashes."""
        _, current_data_hash, current_analysis_hash = self.load_configs()
        
        changes = {
            'data_processing_changed': previous_data_hash != current_data_hash,
            'analysis_changed': previous_analysis_hash != current_analysis_hash,
            'current_data_hash': current_data_hash,
            'current_analysis_hash': current_analysis_hash
        }
        
        return changes
    
    def get_hash_info(self) -> Dict[str, str]:
        """Get current hash information for both configs."""
        _, data_hash, analysis_hash = self.load_configs()
        return {
            'data_processing_hash': data_hash,
            'analysis_hash': analysis_hash
        }
    
class Project:
    """Project configuration and directory management with hash-based tagging.

    Parameters
    ----------
    config_dir
        Directory holding ``project.yml``, ``data_processing.yml`` and ``analysis.yml``
        for a fresh run, or the project's persistent ``configs/`` directory
        (``<results_path>/<project_name>/configs``) when resuming a run by hash.
    data_processing_hash, analysis_hash
        Both or neither. When given, the hash-tagged persistent configs in
        ``config_dir`` are restored and used.
    """

    def __init__(self, config_dir: str, data_processing_hash: str = None, analysis_hash: str = None,
                 overwrite: bool = False):
        log.info("Initializing Project")
        if (data_processing_hash is None) != (analysis_hash is None):
            raise ValueError("Both data processing hash and analysis hash must be provided together.")
        if not config_dir or not os.path.isdir(config_dir):
            raise FileNotFoundError(f"Configuration directory not found: {config_dir}")

        # Initialize config manager
        self.config_manager = ConfigManager(config_dir, data_processing_hash, analysis_hash)
        self.config, self.data_processing_hash, self.analysis_hash = self.config_manager.load_configs()
        
        # Log configuration info
        if data_processing_hash and analysis_hash:
            log.info(f"Loading existing configuration:")
            log.info(f"  Requested data processing hash: {data_processing_hash}")
            log.info(f"  Requested analysis hash: {analysis_hash}")
        else:
            log.info(f"Using current configuration:")
        
        log.info(f"  Data processing tag: {self.data_processing_hash}")
        log.info(f"  Analysis tag: {self.analysis_hash}")
        
        # Set up project attributes
        self.overwrite = overwrite
        self.project_config = self.config['project']
        self.user_settings = self.config['user_settings']
        removed = removed_config_keys(self.config)
        if removed:
            raise ValueError("The configuration sets keys that no longer exist; remove them:\n  - "
                             + "\n  - ".join(removed))
        obsolete = obsolete_config_keys(self.config)
        if obsolete:
            log.warning(f"No longer used: {', '.join(obsolete)}. Only exclude_global_maps and max_term_fraction "
                        "remain in analysis.pathway_enrichment; these keys can be deleted from analysis.yml.")
        self.PI_name = self.project_config['PI_name']
        self.proposal_ID = self.project_config['proposal_ID']
        self.data_types = self.project_config['dataset_list']
        # Optional experimental design for the metadata tests and plots (see tools/design.py); when
        # absent, an additive model of every non-ID metadata column is used
        self.design_config = self.user_settings.get('design') or None
        if 'variable_list' in self.user_settings:
            log.warning("user_settings.variable_list is no longer used. Describe the experiment in "
                        "user_settings.design (factors, block, contrasts); see project_config_parameters_explained.md.")
        self.project_name = self.user_settings['project_name']
        self.output_dir = self.project_config['results_path']
        self.cache_dir = self.project_config['results_path'] + "/cache"
        self.raw_data_dir = self.project_config['raw_data_path']
        self.project_dir = f"{self.output_dir}/{self.project_name}"
        os.makedirs(self.project_dir, exist_ok=True)
        log.info(f"Project directory: {self.project_dir}")
        self._validate_directory_structure()

    @property
    def run_basename(self) -> str:
        return f"Dataset_Processing--{self.data_processing_hash}_Analysis--{self.analysis_hash}"

    @property
    def analysis_dir(self) -> str:
        return os.path.join(self.project_dir, f"Dataset_Processing--{self.data_processing_hash}",
                            f"Analysis--{self.analysis_hash}")

    def save_run_record(self, notebook_path: Optional[str] = None, stage_timings: Optional[Dict[str, float]] = None,
                        argv: Optional[List[str]] = None) -> Dict[str, Any]:
        """Persist the hash-tagged configs, a ``run_manifest.json`` and (optionally) a notebook copy.

        Configs go to ``<project_dir>/configs/<run_basename>_{project,data_processing,analysis}_config.yml``
        so the run can be resumed or explored by hash. The manifest is written into the
        analysis directory and records how/where/when the run was produced.
        """
        config_dir = os.path.join(self.project_dir, "configs")
        os.makedirs(config_dir, exist_ok=True)
        saved = {}
        for config_type, text in self.config_manager.config_texts.items():
            dest_path = os.path.join(config_dir, f"{self.run_basename}_{config_type}_config.yml")
            with open(dest_path, 'w') as fh:
                fh.write(text)
            saved[config_type] = dest_path
            log.info(f"Configuration saved to: {dest_path}")

        if notebook_path:
            notebooks_dir = os.path.join(self.project_dir, "notebooks")
            os.makedirs(notebooks_dir, exist_ok=True)
            if os.path.exists(notebook_path):
                dest = os.path.join(notebooks_dir, f"{self.run_basename}_notebook.ipynb")
                shutil.copy2(notebook_path, dest)
                log.info(f"Notebook saved to: {dest}")
            else:
                log.warning(f"Notebook not found at {notebook_path}; only configs were saved.")

        # Release images carry their build commit in JGI_GIT_SHA (they have no .git); a checkout asks git.
        git_sha = os.environ.get("JGI_GIT_SHA") or None
        if git_sha is None:
            try:
                repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                git_sha = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], capture_output=True,
                                         text=True, timeout=10).stdout.strip() or None
            except Exception:
                pass
        manifest = {
            "project_name": self.project_name,
            "data_processing_hash": self.data_processing_hash,
            "analysis_hash": self.analysis_hash,
            "written_at": datetime.now().isoformat(timespec="seconds"),
            "argv": argv,
            "git_sha": git_sha,
            "host": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "stage_timings_sec": stage_timings or {},
            "configs": saved,
        }
        os.makedirs(self.analysis_dir, exist_ok=True)
        with open(os.path.join(self.analysis_dir, "run_manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=2)
        return manifest

    def _validate_directory_structure(self) -> Dict[str, Any]:
        """Validate the overall directory structure for consistency."""
        validation_info = {
            'data_processing_dirs': [],
            'analysis_dirs_by_data_hash': {},
            'duplicate_analysis_hashes': {},
            'issues': [],
            'current_config_valid': True
        }
        
        # Only validate if project directory exists
        if not os.path.exists(self.project_dir):
            log.info("Project directory doesn't exist yet - skipping validation.")
            return validation_info
        
        # Find all data processing directories
        data_processing_pattern = os.path.join(self.project_dir, "Dataset_Processing--*")
        data_dirs = glob.glob(data_processing_pattern)
        
        if not data_dirs:
            log.info("No existing data processing directories found.")
            return validation_info
        
        log.info(f"Validating directory structure with {len(data_dirs)} data processing directories...")
        
        for data_dir in data_dirs:
            try:
                data_hash = os.path.basename(data_dir).split('--')[1]
                validation_info['data_processing_dirs'].append(data_hash)
                
                # Find analysis directories under this data processing directory
                analysis_pattern = os.path.join(data_dir, "Analysis--*")
                analysis_dirs = glob.glob(analysis_pattern)
                
                analysis_hashes = []
                for analysis_dir in analysis_dirs:
                    try:
                        analysis_hash = os.path.basename(analysis_dir).split('--')[1]
                        analysis_hashes.append(analysis_hash)
                        
                        # Track where each analysis hash appears
                        if analysis_hash not in validation_info['duplicate_analysis_hashes']:
                            validation_info['duplicate_analysis_hashes'][analysis_hash] = []
                        validation_info['duplicate_analysis_hashes'][analysis_hash].append(data_hash)
                            
                    except Exception as e:
                        log.warning(f"Could not parse analysis directory {analysis_dir}: {e}")
                        validation_info['issues'].append(f"Invalid analysis directory format: {analysis_dir}")
                
                validation_info['analysis_dirs_by_data_hash'][data_hash] = analysis_hashes
                
            except Exception as e:
                log.warning(f"Could not parse data processing directory {data_dir}: {e}")
                validation_info['issues'].append(f"Invalid data processing directory format: {data_dir}")
        
        # Check for legitimate duplicate analysis hashes (same analysis under different data processing)
        duplicates = {ah: data_hashes for ah, data_hashes in validation_info['duplicate_analysis_hashes'].items() 
                    if len(data_hashes) > 1}
        
        if duplicates:
            log.info("Directory structure analysis:")
            for analysis_hash, data_hashes in duplicates.items():
                if len(data_hashes) > 1:
                    log.info(f"  Analysis hash {analysis_hash} exists under data processing hashes: {data_hashes}")
                    # This is normal behavior, not an issue
        
        # Check current configuration validity
        if hasattr(self, 'data_processing_hash') and hasattr(self, 'analysis_hash'):
            expected_dir = os.path.join(
                self.project_dir,
                f"Dataset_Processing--{self.data_processing_hash}",
                f"Analysis--{self.analysis_hash}"
            )
            
            if not os.path.exists(os.path.dirname(expected_dir)):
                log.info(f"Current data processing directory will be created: Dataset_Processing--{self.data_processing_hash}")
            
            if not os.path.exists(expected_dir):
                log.info(f"Current analysis directory will be created: Analysis--{self.analysis_hash}")
        
        # Report validation results
        if validation_info['issues']:
            log.warning(f"Found {len(validation_info['issues'])} directory structure issues:")
            for issue in validation_info['issues']:
                log.warning(f"  - {issue}")
            validation_info['current_config_valid'] = False
        else:
            log.info("Directory structure validation passed - no issues found.")

        return validation_info

class BaseDataHandler:
    """Base class with common data handling functionality."""
    
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self._cache = {}
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load data from file, inferring format from extension."""
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        if ext in [".tsv", ".tab", ".txt"]:
            return pd.read_csv(file_path, sep='\\t', index_col=0)
        elif ext == ".csv":
            return pd.read_csv(file_path, sep=',', index_col=0)
        elif ext == ".xlsx":
            return pd.read_excel(file_path, index_col=0)
        else:
            raise ValueError(f"Unsupported file format: {ext}")
    
    @staticmethod
    def _has_meaningless_index(data: pd.DataFrame) -> bool:
        """An unnamed integer index (RangeIndex or a filtered copy of one) carries no information."""
        idx = data.index
        return idx.name is None and not isinstance(idx, pd.MultiIndex) and pd.api.types.is_integer_dtype(idx)

    @staticmethod
    def drop_unnamed_index_columns(data: pd.DataFrame) -> pd.DataFrame:
        """Remove leading ``Unnamed: N`` columns produced by writing a meaningless index."""
        drop = [c for c in data.columns if str(c).startswith("Unnamed:")]
        return data.drop(columns=drop) if drop else data

    def save_data(self, data: pd.DataFrame, output_dir: str, filename: str, indexing: bool = True) -> str:
        """Save DataFrame to disk. Unnamed integer indexes are never written."""
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, filename)
        data.to_csv(file_path, index=indexing and not self._has_meaningless_index(data))
        return file_path
    
    def check_and_load_attribute(self, attribute_name: str, filename: str, overwrite: bool = False) -> bool:
        """Standard pattern for checking/loading cached attributes."""

        file_path = os.path.join(self.output_dir, filename)
  
        # Check cache first
        cached = self._cache.get(attribute_name)
        cache_valid = cached is not None and not (isinstance(cached, pd.DataFrame) and cached.empty)
        if cache_valid and not overwrite:
            setattr(self, attribute_name, self._cache[attribute_name])
            if hasattr(self, 'dataset_name'):
                log.info(f"{attribute_name} already loaded in memory for {self.dataset_name}. Using cached attribute.")
            else:
                log.info(f"{attribute_name} already loaded in memory. Using cached attribute.")
            return True
            
        # Check disk
        if os.path.exists(file_path) and not overwrite:
            self.clear_cache(attribute_name)
            setattr(self, attribute_name, getattr(self, attribute_name))
            if hasattr(self, 'dataset_name'):
                log.info(f"{attribute_name} file found on disk for {self.dataset_name}. Loading from file.")
            else:
                log.info(f"{attribute_name} file found on disk. Loading from file.")
            return True
            
        if overwrite:
            if hasattr(self, 'dataset_name'):
                log.info(f"{attribute_name} exists for {self.dataset_name} but overwrite=True. Regenerating...")
            else:
                log.info(f"{attribute_name} exists but overwrite=True. Regenerating...")

        return False
    
    def clear_cache(self, key: str):
        """Clear specific cache entry."""
        if key in self._cache:
            del self._cache[key]


class Dataset(BaseDataHandler):
    """Simplified Dataset class using hash-based tagging."""

    def __init__(self, dataset_name: str, project: Project, overwrite: bool = False):
        self.project = project
        log.info("Initializing Datasets")
        self.dataset_name = dataset_name
        self.datasets_config = self.project.config['datasets']
        self.dataset_config = self.datasets_config[self.dataset_name]
        self.overwrite = self.project.overwrite

        # Use hash-based tag for output directory
        self.data_processing_tag = project.data_processing_hash
        dataset_outdir = self.set_up_dataset_outdir(self.project, self.data_processing_tag,
                                                    self.dataset_config, self.dataset_name,
                                                    overwrite=self.overwrite)
        self.output_dir = dataset_outdir
        self.dataset_raw_dir = os.path.join(self.project.raw_data_dir, self.dataset_config['dataset_dir'])
        os.makedirs(self.output_dir, exist_ok=True)
        
        log.info(f"Dataset: {self.dataset_name}")
        log.info(f"Processing tag: {self.data_processing_tag}")
        log.info(f"Output directory: {self.output_dir}")
        
        super().__init__(self.output_dir)

        # Set up filename attributes
        self._setup_dataset_filenames()

        # Configuration
        self.normalization_params = self.dataset_config.get('normalization_parameters', {}) or {}
        self.data_type = dataset_name
        if self.data_type not in prep.DATA_TYPES:
            raise ValueError(f"Dataset name must be one of {list(prep.DATA_TYPES)}, got '{dataset_name}'.")
        self.input_state = self.dataset_config.get('input_state', 'raw')
        if self.input_state not in prep.INPUT_STATES:
            raise ValueError(
                f"datasets.{dataset_name}.input_state must be one of {list(prep.INPUT_STATES)}, got '{self.input_state}'."
            )
        self._input_report = None

    @staticmethod
    def set_up_dataset_outdir(project: Project, data_processing_tag: str, dataset_config: dict, dataset_name: str, overwrite: bool = False) -> str:
        """Check if the Dataset_Processing--[hash] directory already exists."""
        processing_dir = os.path.join(
            project.project_dir,
            f"Dataset_Processing--{data_processing_tag}",
            dataset_config['dataset_dir']
        )
        if os.path.exists(processing_dir):
            log.info(f"Dataset processing directory already exists. Proceeding with output directory as {processing_dir}")
            return processing_dir
        else:
            log.info(f"Set up {dataset_name} dataset output directory: {processing_dir}")
            return processing_dir

    def _setup_dataset_filenames(self):
        """Setup all dataset filename attributes."""
        manual_file_storage = {
            'raw_data': 'raw_data.csv',
            'linked_data': 'linked_data.csv',
            'filtered_data': 'filtered_data.csv',
            'normalized_data': 'normalized_data.csv',
            'detected_mask': 'detected_mask.csv',
            'log_data': 'log_data.csv',
            'effective_library_size': 'effective_library_size.csv',
            'outlier_filtered_data': 'outlier_filtered_data.csv',
            'scaled_data': 'scaled_data.csv',
            'pca_grid': 'pca_grid.pdf',
            'annotation_table': 'annotation_table.csv',
            'molecular_network': 'molecular_network.csv',   # mx: GNPS2 molecular network edges
            'gene_coordinates': 'gene_coordinates.csv',     # tx/px: genome coordinates of every GFF gene
        }
        for attr, filename in manual_file_storage.items():
            setattr(self, f"_{attr}_filename", filename)
    
    def _create_property(self, attr_name, filename_attr):
        """Create property with getter/setter pattern."""
        def getter(self):
            return self._get_df(attr_name, getattr(self, filename_attr))
        
        def setter(self, df):
            self._set_df(attr_name, getattr(self, filename_attr), df)
        
        return property(getter, setter)
    
    def _get_df(self, key, filename):
        """Get DataFrame from cache or disk."""
        if key not in self._cache:
            file_path = os.path.join(self.output_dir, filename) if filename else None
            if file_path and os.path.exists(file_path):
                self._cache[key] = self.load_data(file_path)
            else:
                self._cache[key] = pd.DataFrame()
        return self._cache[key]
    
    def _set_df(self, key, filename, df):
        """Set DataFrame to cache and disk."""
        if filename:
            self.save_data(df, self.output_dir, filename, indexing=True)
        self._cache[key] = df

    def get_input_report(self) -> dict:
        """Validate input_state against linked_data and detect its value scale (cached as input_report.json)."""
        if self._input_report is not None:
            return self._input_report
        report_path = os.path.join(self.output_dir, "input_report.json")
        if os.path.exists(report_path) and not self.overwrite:
            with open(report_path) as fh:
                report = json.load(fh)
            if report.get("input_state") == self.input_state:
                self._input_report = report
                return report
        report = prep.inspect_input(self.linked_data, self.data_type, self.input_state)
        with open(report_path, "w") as fh:
            json.dump(report, fh, indent=2)
        self._input_report = report
        return report

    @property
    def sample_to_group(self) -> dict:
        """Mapping of linked sample name (unique_group) to its condition label.

        Built from the Analysis-level integrated_metadata (link table) filtered
        to the samples actually present in this dataset's linked_data columns.
        """
        if not hasattr(self, '_integrated_metadata') or self._integrated_metadata is None:
            raise RuntimeError(
                f"Dataset '{self.dataset_name}' has no integrated_metadata reference. "
                "Ensure Analysis.link_data() has been called."
            )
        meta = self._integrated_metadata
        if 'group' not in meta.columns:
            raise ValueError(
                "integrated_metadata (link table) must contain a 'group' column "
                "for sample_to_group mapping."
            )
        # Only include samples present in this dataset's linked_data
        linked_cols = set(self.linked_data.columns) if not self.linked_data.empty else set()
        subset = meta[meta['unique_group'].isin(linked_cols)] if linked_cols else meta
        return dict(zip(subset['unique_group'], subset['group']))

    def _require(self, attr: str, step: str) -> pd.DataFrame:
        df = getattr(self, attr)
        if df is None or df.empty:
            log.error(f"Dataset '{self.dataset_name}' has no {attr}. Run {step} first.")
            sys.exit(1)
        return df

    def filter_data(self, overwrite: bool = False, **kwargs) -> None:
        """Validate/detect the input scale, then apply raw presence/magnitude filters (raw input only)."""
        if self.check_and_load_attribute('filtered_data', self._filtered_data_filename, self.overwrite):
            return

        report = self.get_input_report()
        log.info(f"{self.dataset_name}: input_state='{self.input_state}', detected scale='{report['detected_scale']}'")
        result = prep.run_filter(self.linked_data, self.input_state, self.normalization_params, self.dataset_name)
        if result.empty:
            log.error(f"Filtering resulted in empty dataset for {self.dataset_name}. Please adjust filtering parameters.")
            sys.exit(1)
        self.filtered_data = result
        log.info(f"Created table: {self._filtered_data_filename}")
        log.info("Created attribute: filtered_data")

    def normalize_data(self, overwrite: bool = False, **kwargs) -> None:
        """Sample normalization (raw only) and log2 transform into log_data.

        tx: voom log2-CPM (raw tx also writes ``effective_library_size.csv``); mx/px: log2 with
        non-detects (zeros) set to 2/3 of the lowest detected value of their table. ``detected_mask.csv`` is 1 where observed, 0 where zero/filled.
        """
        if self.check_and_load_attribute('log_data', self._log_data_filename, self.overwrite):
            self.check_and_load_attribute('normalized_data', self._normalized_data_filename, False)
            self.check_and_load_attribute('detected_mask', self._detected_mask_filename, False)
            if self.data_type == 'tx' and self.input_state == 'raw':
                self.check_and_load_attribute('effective_library_size', self._effective_library_size_filename, False)
            return

        report = self.get_input_report()
        result = prep.run_normalize(
            self._require('filtered_data', 'filter_data()'),
            self.data_type, self.input_state, report['detected_scale'], self.normalization_params,
        )
        self.normalized_data = result['normalized']
        self.detected_mask = result['detected'].astype(int)
        self.log_data = result['log']
        created = [self._normalized_data_filename, self._detected_mask_filename, self._log_data_filename]
        if result['effective_library_size'] is not None:
            self.effective_library_size = result['effective_library_size'].to_frame()
            created.append(self._effective_library_size_filename)
        log.info(f"Created tables: {', '.join(created)}")
        log.info("Created attributes: " + ", ".join(os.path.splitext(f)[0] for f in created))

    def outlier_filter_data(self, overwrite: bool = False, **kwargs) -> None:
        """Remove features with one replicate departing from its replicate group (link-table ``group``).

        The result is the feature set of everything downstream: the integration and the explorer's tests."""
        if self.check_and_load_attribute('outlier_filtered_data', self._outlier_filtered_data_filename, self.overwrite):
            return

        result = prep.run_outlier_filter(
            self._require('log_data', 'normalize_data()'),
            self.normalization_params, self.sample_to_group,
            detected=self.detected_mask if not self.detected_mask.empty else None,
            dataset_name=self.dataset_name,
        )
        if result.empty:
            log.error(f"Outlier filtering resulted in empty dataset for {self.dataset_name}. Please adjust outlier_filter parameters.")
            sys.exit(1)
        self.outlier_filtered_data = result
        log.info(f"Created table: {self._outlier_filtered_data_filename}")
        log.info("Created attribute: outlier_filtered_data")

    def scale_data(self, pairing: str, robust: bool = False, overwrite: bool = False, **kwargs) -> None:
        """Build the integration representation: sample z-scores (paired) or condition profiles (unpaired)."""
        self._scaled_data_filename = f"scaled_data_{pairing}.csv"
        self.clear_cache('scaled_data')
        if self.check_and_load_attribute('scaled_data', self._scaled_data_filename, self.overwrite):
            log.info(f"\tScaled data already exists for {self.dataset_name} ({pairing}).")
            return

        result = prep.represent(
            self._require('outlier_filtered_data', 'outlier_filter_data()'),
            pairing, self.sample_to_group, robust=robust,
        )
        self.scaled_data = result
        log.info(f"Created table: {self._scaled_data_filename} "
                 f"({result.shape[0]} features x {result.shape[1]} {'samples' if pairing == 'paired' else 'conditions'})")
        log.info("Created attribute: scaled_data")

# Set up properties for Dataset class
manual_file_storage = {
    'raw_data': 'raw_data.csv',
    'linked_data': 'linked_data.csv',
    'filtered_data': 'filtered_data.csv',
    'normalized_data': 'normalized_data.csv',
    'detected_mask': 'detected_mask.csv',
    'log_data': 'log_data.csv',
    'effective_library_size': 'effective_library_size.csv',
    'outlier_filtered_data': 'outlier_filtered_data.csv',
    'scaled_data': 'scaled_data.csv',
    'pca_grid': 'pca_grid.pdf',
    'annotation_table': 'annotation_table.csv',
    'molecular_network': 'molecular_network.csv',
    'gene_coordinates': 'gene_coordinates.csv',
}
for attr, filename in manual_file_storage.items():
    setattr(Dataset, attr, Dataset._create_property(None, attr, f'_{attr}_filename'))

class MX(Dataset):
    """Metabolomics dataset with specific configuration."""
    def __init__(self, project: Project, overwrite: bool = False):
        super().__init__("mx", project, overwrite)
        self.chromatography = hlp.normalize_mx_config_values(
            self.dataset_config.get("chromatography"), "chromatography"
        )
        self.polarity = hlp.normalize_mx_polarities(
            self.dataset_config.get("polarity")
        )
        # The method's result files sit in raw_data/<dataset_dir>/<method>/<chromatography>/...
        self.method = prep.mx_method(self.dataset_config)
        self.dataset_raw_dir = os.path.join(self.dataset_raw_dir, self.method)
        if self.method == "everything_bagel":
            self.blank_filter = hlp.blank_filter_settings(self.dataset_config.get('blank_filter'))
        else:
            self.blank_filter = None
            if self.dataset_config.get('blank_filter') is not None:
                log.info("datasets.mx.blank_filter is ignored for method 'standard': JGI standard tables "
                         "arrive already filtered against the extraction controls.")
        log.info(f"MX method: {self.method} ({prep.MX_METHOD_QUANTITY[self.method]}), "
                 f"input folder {self.dataset_raw_dir}")
        if 'metabolite_fraction' in self.dataset_config:
            self.metabolite_fraction = self.dataset_config['metabolite_fraction']
            log.info(f"Using only metabolite fraction '{self.metabolite_fraction}' for MX dataset.")
        else:
            self.metabolite_fraction = None
        ann_cols = self.dataset_config.get('annotation_columns', {})
        if not ann_cols or 'inchikey_col' not in ann_cols:
            raise ValueError(
                "MX dataset config is missing required 'annotation_columns' key: "
                "'inchikey_col' must be specified under "
                "datasets.mx.annotation_columns in data_processing.yml."
            )
        self.inchikey_col = ann_cols['inchikey_col']
        self.library_filter = hlp.library_filter_settings(self.dataset_config.get('library_filter'))
        self.compound_matching = hlp.compound_matching_settings(self.dataset_config.get('compound_matching'))
        self._get_raw_data(overwrite=self.overwrite)
        self._generate_annotation_table(overwrite=self.overwrite)
        self._generate_molecular_network()

    def _generate_molecular_network(self) -> None:
        """GNPS2 molecular-network edges between the dataset's features (``hlp.read_mx_network``);
        an empty table when no network file was supplied."""
        log.info("Reading the Molecular Network (MX)")
        if self.check_and_load_attribute('molecular_network', self._molecular_network_filename, self.overwrite):
            log.info(f"\tMolecular network with {len(self.molecular_network)} edges.")
            return
        self.molecular_network = hlp.read_mx_network(self.dataset_raw_dir, self.chromatography, self.polarity,
                                                     self.method, feature_ids=self.annotation_table.index)
        log.info(f"Created table: {self._molecular_network_filename} ({len(self.molecular_network)} edges)")

    def _get_raw_data(self, overwrite: bool = False) -> None:
        log.info("Getting Raw Data (MX)")
        if self.check_and_load_attribute('raw_data', self._raw_data_filename, self.overwrite):
            log.info(f"\t{self.dataset_name} data file with {self.raw_data.shape[0]} samples and {self.raw_data.shape[1]} features.")
            return

        result = hlp.get_mx_data(
            input_dir=self.dataset_raw_dir,
            output_dir=self.output_dir,
            output_filename=self._raw_data_filename,
            chromatography=self.chromatography,
            polarity=self.polarity,
            method=self.method,
            blank_filter=self.blank_filter,
        )
        if result is None or result.empty:
            raise FileNotFoundError(
                f"No MX results data found under {self.dataset_raw_dir}/"
                f"{self.chromatography} for polarity={self.polarity}."
            )

        self.raw_data = result
        log.info(f"\tCreated raw data for MX with {self.raw_data.shape[1]} samples and {self.raw_data.shape[0]} features.")
        log.info(f"Created table: {self._raw_data_filename}")
        log.info("Created attribute: raw_data")

    def _generate_annotation_table(self, overwrite: bool = False) -> None:
        """Generate metabolite ID to annotation mapping table for metabolomics data."""
        log.info("Generating Metabolite Annotation Mapping")
        if self.check_and_load_attribute('annotation_table', self._annotation_table_filename, self.overwrite):
            log.info(f"\tAnnotation mapping with {self.annotation_table.shape[0]} rows and {self.annotation_table.shape[1]} columns.")
            return

        call_params = {
            'raw_data': self.raw_data,
            'dataset_raw_dir': self.dataset_raw_dir,
            'polarity': self.polarity,
            'output_dir': self.output_dir,
            'output_filename': self._annotation_table_filename,
            'inchikey_col': self.inchikey_col,
            'chromatography': self.chromatography,
            'library_filter': self.library_filter,
            'compound_matching': self.compound_matching,
            'method': self.method,
            'blank_filter': self.blank_filter,
        }

        result = hlp.generate_mx_annotation_table(**call_params)
        if result.empty:
            log.error(f"No annotation mapping generated for MX dataset with chromatography={self.chromatography} and polarity={self.polarity}. Please check your raw data files.")
            sys.exit(1)
        self.annotation_table = result
        log.info(f"Created table: {self._annotation_table_filename}")
        log.info("Created attribute: annotation_table")

class _GeneCoordinates:
    """tx/px: genome coordinates of every GFF gene (genome context in the explorer)."""

    def _generate_gene_coordinates(self) -> None:
        log.info(f"Generating Gene Coordinates ({self.dataset_name.upper()})")
        if self.check_and_load_attribute('gene_coordinates', self._gene_coordinates_filename, self.overwrite):
            log.info(f"\tGene coordinates of {len(self.gene_coordinates)} genes.")
            return
        self.gene_coordinates = hlp.gene_coordinates(self.gff_table, self.gff_quant_id or self.identifier_column,
                                                     self.dataset_name, self.annotation_table)
        if self.gene_coordinates.empty:
            log.info(f"No GFF genes: {self.dataset_name} features get no genome context.")
        log.info(f"Created table: {self._gene_coordinates_filename} ({len(self.gene_coordinates)} genes)")


class TX(_GeneCoordinates, Dataset):
    """Transcriptomics dataset with specific configuration."""
    def __init__(self, project: Project, overwrite: bool = False):
        super().__init__("tx", project, overwrite)
        self.index = 1 # Currently only index 1 supported, not configurable
        self.datatype = "counts" # Currently only counts supported, not configurable
        self.gff_quant_id = self.dataset_config.get('gff_quant_id', None)
        self.gff_annot_id = self.dataset_config.get('gff_annot_id', None)
        self.gff_feature_type = self.dataset_config.get('gff_feature_type', None) or None
        ann_cols = self.dataset_config.get('annotation_columns', {})
        if not ann_cols or not ann_cols.get('ec_number_col'):
            raise ValueError(
                "TX dataset config is missing the required 'annotation_columns.ec_number_col' key "
                "under datasets.tx in data_processing.yml (kegg_id_col is optional)."
            )
        self.ec_number_col = ann_cols['ec_number_col']
        self.kegg_id_col = ann_cols.get('kegg_id_col') or None
        self.ec_delimiter = ann_cols.get('ec_delimiter', ',')
        self.kegg_id_delimiter = ann_cols.get('kegg_id_delimiter', ',')
        self._get_raw_data(overwrite=self.overwrite)
        self.gff_table = hlp.read_gff(self.dataset_raw_dir, self.gff_feature_type, self.dataset_name.upper())
        self._generate_annotation_table(overwrite=self.overwrite)
        self._generate_gene_coordinates()

    def _get_raw_data(self, overwrite: bool = False) -> None:
        log.info("Getting Raw Data (TX)")
        counts_path = Path(self.dataset_raw_dir) / f"{self.datatype}.csv"
        # gff_quant_id from config takes precedence; fall back to the counts.csv first-column header
        if self.gff_quant_id:
            self.identifier_column = self.gff_quant_id
        else:
            self.identifier_column = (
                pd.read_csv(counts_path, nrows=0).columns[0]
                if counts_path.is_file()
                else None
            )
        if self.check_and_load_attribute('raw_data', self._raw_data_filename, self.overwrite):
            if self.identifier_column is None:
                self.identifier_column = self.raw_data.columns[0]
            log.info(f"\t{self.dataset_name} data file with {self.raw_data.shape[0]} samples and {self.raw_data.shape[1]} features.")
            return

        result = hlp.get_tx_data(
            input_dir=self.dataset_raw_dir,
            output_dir=self.output_dir,
            output_filename=self._raw_data_filename,
            type=self.datatype,
            overwrite=overwrite
        )
        if result is None or result.empty:
            raise FileNotFoundError(
                f"No TX {self.datatype} file found under {self.dataset_raw_dir}."
            )
        if self.identifier_column is None:
            self.identifier_column = result.columns[0]
        self.raw_data = result
        log.info(f"\tCreated raw data for TX with {self.raw_data.shape[1]} samples and {self.raw_data.shape[0]} features.")
        log.info(f"Created table: {self._raw_data_filename}")
        log.info("Created attribute: raw_data")

    def _generate_annotation_table(self, overwrite: bool = False) -> None:
        """Generate gene annotation table for transcriptomics data."""
        log.info("Generating Gene Annotation Table")
        if self.check_and_load_attribute('annotation_table', self._annotation_table_filename, self.overwrite):
            log.info(f"\tAnnotation table with {self.annotation_table.shape[0]} rows and {self.annotation_table.shape[1]} columns.")
            return

        call_params = {
            'raw_data': self.raw_data,
            'raw_data_dir': self.dataset_raw_dir,
            'output_dir': self.output_dir,
            'output_filename': self._annotation_table_filename,
            'gff_quant_id': self.gff_quant_id or self.identifier_column,
            'gff_annot_id': self.gff_annot_id or self.gff_quant_id or self.identifier_column,
            'ec_number_col': self.ec_number_col,
            'kegg_id_col': self.kegg_id_col,
            'ec_delimiter': self.ec_delimiter,
            'kegg_id_delimiter': self.kegg_id_delimiter,
            'gff_table': self.gff_table,
        }

        result = hlp.generate_tx_annotation_table(**call_params)
        if result.empty:
            log.error(f"No annotation table generated for TX dataset. Please check your raw data files.")
            sys.exit(1)
        self.annotation_table = result
        log.info(f"Created table: {self._annotation_table_filename}")
        log.info("Created attribute: annotation_table")

class PX(_GeneCoordinates, Dataset):
    """Proteomics (peak-height) dataset; same layout as MX data and same annotation files/formats as TX."""
    def __init__(self, project: Project, overwrite: bool = False):
        super().__init__("px", project, overwrite)
        self.datatype = "peak-height"
        self.gff_quant_id = self.dataset_config.get('gff_quant_id', None)
        self.gff_annot_id = self.dataset_config.get('gff_annot_id', None)
        self.gff_feature_type = self.dataset_config.get('gff_feature_type', None) or None
        ann_cols = self.dataset_config.get('annotation_columns', {})
        if not ann_cols or not ann_cols.get('ec_number_col'):
            raise ValueError(
                "PX dataset config is missing the required 'annotation_columns.ec_number_col' key "
                "under datasets.px in data_processing.yml (kegg_id_col is optional)."
            )
        self.ec_number_col = ann_cols['ec_number_col']
        self.kegg_id_col = ann_cols.get('kegg_id_col') or None
        self.ec_delimiter = ann_cols.get('ec_delimiter', ',')
        self.kegg_id_delimiter = ann_cols.get('kegg_id_delimiter', ',')
        self._get_raw_data(overwrite=self.overwrite)
        self.gff_table = hlp.read_gff(self.dataset_raw_dir, self.gff_feature_type, self.dataset_name.upper())
        self._generate_annotation_table(overwrite=self.overwrite)
        self._generate_gene_coordinates()

    def _get_raw_data(self, overwrite: bool = False) -> None:
        log.info("Getting Raw Data (PX)")
        px_path = Path(self.dataset_raw_dir) / f"{self.datatype}.csv"
        # gff_quant_id from config takes precedence; fall back to the peak-height.csv first-column header
        if self.gff_quant_id:
            self.identifier_column = self.gff_quant_id
        else:
            self.identifier_column = (
                pd.read_csv(px_path, nrows=0).columns[0] if px_path.is_file() else None
            )
        if self.check_and_load_attribute('raw_data', self._raw_data_filename, self.overwrite):
            if self.identifier_column is None:
                self.identifier_column = self.raw_data.columns[0]
            log.info(f"\t{self.dataset_name} data file with {self.raw_data.shape[0]} features and {self.raw_data.shape[1]} columns.")
            return

        result = hlp.get_px_data(
            input_dir=self.dataset_raw_dir,
            output_dir=self.output_dir,
            output_filename=self._raw_data_filename,
            datatype=self.datatype,
        )
        if result is None or result.empty:
            raise FileNotFoundError(f"No PX {self.datatype}.csv file found under {self.dataset_raw_dir}.")
        if self.identifier_column is None:
            self.identifier_column = result.columns[0]
        self.raw_data = result
        log.info(f"\tCreated raw data for PX with {self.raw_data.shape[1]} columns and {self.raw_data.shape[0]} features.")
        log.info(f"Created table: {self._raw_data_filename}")
        log.info("Created attribute: raw_data")

    def _generate_annotation_table(self, overwrite: bool = False) -> None:
        """Generate protein annotation table using the TX annotation files and formats."""
        log.info("Generating Protein Annotation Table")
        if self.check_and_load_attribute('annotation_table', self._annotation_table_filename, self.overwrite):
            log.info(f"\tAnnotation table with {self.annotation_table.shape[0]} rows and {self.annotation_table.shape[1]} columns.")
            return

        result = hlp.generate_tx_annotation_table(
            raw_data=self.raw_data,
            raw_data_dir=self.dataset_raw_dir,
            output_dir=self.output_dir,
            output_filename=self._annotation_table_filename,
            gff_quant_id=self.gff_quant_id or self.identifier_column,
            gff_annot_id=self.gff_annot_id or self.gff_quant_id or self.identifier_column,
            ec_number_col=self.ec_number_col,
            kegg_id_col=self.kegg_id_col,
            ec_delimiter=self.ec_delimiter,
            kegg_id_delimiter=self.kegg_id_delimiter,
            prefix="px",
            gff_table=self.gff_table,
        )
        if result.empty:
            log.error("No annotation table generated for PX dataset. Please check your annotation files.")
            sys.exit(1)
        self.annotation_table = result
        log.info(f"Created table: {self._annotation_table_filename}")
        log.info("Created attribute: annotation_table")

class Analysis(BaseDataHandler):
    """Analysis class with hash-based tagging."""
    
    def __init__(self, project: Project, datasets: list = None, overwrite: bool = False):
        self.project = project
        log.info("Initializing Analysis")
        self.datasets_config = self.project.config['datasets']
        self.analysis_config = self.project.config['analysis']
        self.link_table_path = self.project.project_config.get('link_table')
        self.overwrite = self.project.overwrite

        # Use hash-based tags for output directory
        self.data_processing_tag = project.data_processing_hash
        self.analysis_tag = project.analysis_hash
        analysis_outdir = self._set_up_analysis_outdir(self.project, self.data_processing_tag,
                                                      self.analysis_tag, overwrite=self.overwrite)
        self.output_dir = analysis_outdir
        os.makedirs(self.output_dir, exist_ok=True)

        log.info(f"Analysis object created")
        log.info(f"Data processing tag: {self.data_processing_tag}")
        log.info(f"Analysis tag: {self.analysis_tag}")
        log.info(f"Output directory: {self.output_dir}")

        super().__init__(self.output_dir)
        self._setup_analysis_filenames()

        self.datasets = datasets or []
        if not self.link_table_path:
            raise ValueError("project.link_table must point to the link_table.csv file.")
        self.integrated_metadata = hlp.load_link_table(self.link_table_path)
        self._validate_design()

        # Propagate the link table to each dataset so sample_to_group works.
        for ds in self.datasets:
            ds._integrated_metadata = self.integrated_metadata

        self.replicate_pairing = self.analysis_config.get('replicate_pairing')
        if self.replicate_pairing not in prep.PAIRINGS:
            raise ValueError(
                f"analysis.replicate_pairing must be one of {list(prep.PAIRINGS)}, got '{self.replicate_pairing}'."
            )
        self._integration_mode: str = (
            "sample_resolution" if self.replicate_pairing == "paired" else "condition_resolution"
        )
        log.info(f"replicate_pairing='{self.replicate_pairing}' -> track '{self._integration_mode}'")
        for ds in self.datasets:
            ds._scaled_data_filename = f"scaled_data_{self.replicate_pairing}.csv"
            ds.clear_cache('scaled_data')

        log.info(f"Created analysis with {len(self.datasets)} datasets.")
        for ds in self.datasets:
            log.info(f"\t- {ds.dataset_name} with output directory: {ds.output_dir}")

    @property
    def analysis_parameters(self) -> dict:
        """
        Returns the flat analysis config dict directly so that all
        ``self.analysis_parameters.get(...)`` calls work without modification.
        """
        return self.analysis_config

    def _validate_design(self) -> None:
        """Stop at the start of a run, not at the explorer stage, when user_settings.design does not
        fit the link table (unknown columns or levels, bad contrast syntax, no residual df)."""
        cfg = self.project.design_config
        if not cfg:
            return
        meta = self.integrated_metadata.drop_duplicates('unique_group').set_index('unique_group', drop=False)
        meta.index = meta.index.astype(str)
        meta.index.name = None
        try:
            spec = dz.spec_from_config(cfg, meta, self.project.data_types)
            model = dz.build_model(spec, meta, meta.index)
        except ValueError as exc:
            raise ValueError(f"user_settings.design in project.yml: {exc}") from exc
        log.info(f"Design: {model.spec.formula()}; {len(model.comparisons)} comparisons"
                 + (f"; not estimable: {model.skipped}" if model.skipped else ""))

    @property
    def dataset_names(self) -> List[str]:
        return [ds.dataset_name for ds in self.datasets] or list(self.project.data_types)

    @property
    def metadata_variables(self) -> List[str]:
        """Variables for plots: ``user_settings.design.factors`` if a design is given, else every
        non-ID metadata column (including ``group``)."""
        factors = (self.project.design_config or {}).get('factors')
        factors = [factors] if isinstance(factors, str) else list(factors or [])
        return md.infer_metadata_variables(self.integrated_metadata, self.dataset_names, requested=factors)

    @property
    def integration_mode(self) -> str:
        """
        Track derived from ``analysis.replicate_pairing``.

        * ``paired`` -> ``"sample_resolution"``: replicates are matched across data types;
          columns are samples and each dataset is z-scored per feature across samples.
        * ``unpaired`` -> ``"condition_resolution"``: replicates are not matched; columns are
          conditions (per-feature z-scored group medians on the log scale).

        All downstream methods use ``self.integrated_data_selected`` as their
        quantitative input regardless of which track is active.
        """
        return self._integration_mode

    @integration_mode.setter
    def integration_mode(self, value: str) -> None:
        valid = {"sample_resolution", "condition_resolution"}
        if value not in valid:
            raise ValueError(f"integration_mode must be one of {valid}, got '{value}'")
        self._integration_mode = value

    def _metadata_for_integrated_data(self) -> pd.DataFrame:
        """Align the sample-level link table to sample or condition columns."""
        data = self.integrated_data
        columns = data.columns if isinstance(data, pd.DataFrame) and not data.empty else None
        pairing = "paired" if self.integration_mode == "sample_resolution" else "unpaired"
        return md.align_metadata(self.integrated_metadata, columns, pairing)

    @staticmethod
    def _set_up_analysis_outdir(project: Project, data_processing_tag: str, analysis_tag: str, overwrite: bool = False) -> str:
        """Check if the Analysis output directory already exists."""
        analysis_dir = os.path.join(
            project.project_dir,
            f"Dataset_Processing--{data_processing_tag}",
            f"Analysis--{analysis_tag}"
        )
        if os.path.exists(analysis_dir):
            log.info(f"Analysis directory already exists. Proceeding with output directory as {analysis_dir}")
            return analysis_dir
        else:
            log.info(f"Set up analysis output directory: {analysis_dir}")
            return analysis_dir

    def _setup_analysis_filenames(self):
        """Setup analysis filename attributes."""
        manual_file_storage = {
            'integrated_metadata': 'integrated_metadata.csv',
            'integrated_data': 'integrated_data.csv',
            'feature_annotation_table': 'feature_annotation_table.csv',
            'integrated_data_selected': 'integrated_data_selected.csv',
            'feature_correlation_table': 'feature_correlation_table.csv',
            'feature_network_graph': 'feature_network_graph.graphml',
            'feature_network_edge_table': 'feature_network_edge_table.csv',
            'feature_network_node_table': 'feature_network_node_table.csv',
        }
        for attr, filename in manual_file_storage.items():
            setattr(self, f"_{attr}_filename", filename)

    def _create_property(self, attr_name, filename_attr):
        """Create property with getter/setter pattern for Analysis class."""
        def getter(self):
            return self._get_df(attr_name, getattr(self, filename_attr))
        
        def setter(self, df):
            self._set_df(attr_name, getattr(self, filename_attr), df)
        
        return property(getter, setter)

    # Tables whose rows are records (ID stored in a column), not matrices indexed by feature
    RECORD_TABLES = {'integrated_metadata', 'feature_annotation_table', 'feature_correlation_table',
                     'feature_network_edge_table'}

    def _get_df(self, key, filename):
        """Get DataFrame from cache or disk."""
        if key not in self._cache:
            file_path = os.path.join(self.output_dir, filename) if filename else None
            if file_path and os.path.exists(file_path):
                if key in self.RECORD_TABLES:
                    df = pd.read_csv(file_path, low_memory=False)
                    self._cache[key] = self.drop_unnamed_index_columns(df)
                else:
                    self._cache[key] = self.load_data(file_path)
            else:
                self._cache[key] = pd.DataFrame()
        return self._cache[key]
    
    def _set_df(self, key, filename, df):
        """Set DataFrame to cache and disk."""
        if key in self.RECORD_TABLES and isinstance(df, pd.DataFrame):
            df = self.drop_unnamed_index_columns(df)
        if filename:
            self.save_data(df, self.output_dir, filename, indexing=True)
        self._cache[key] = df

    def filter_all_datasets(self, overwrite: bool = False, **kwargs) -> None:
        """Apply filtering to all datasets in the analysis."""
        log.info("Filtering Data")
        for ds in self.datasets:
            log.info(f"Filtering {ds.dataset_name} dataset...")
            ds.filter_data(overwrite=self.overwrite, **kwargs)

    def normalize_all_datasets(self, overwrite: bool = False, **kwargs) -> None:
        """Sample-normalize and log-transform all datasets (tx: log2-CPM; mx/px: log2, non-detects at 2/3 of the table minimum)."""
        log.info("Normalizing and Transforming Data")
        for ds in self.datasets:
            log.info(f"Normalizing {ds.dataset_name} dataset (input_state='{ds.input_state}')...")
            ds.normalize_data(overwrite=self.overwrite, **kwargs)

    def outlier_filter_all_datasets(self, overwrite: bool = False, **kwargs) -> None:
        """Remove single-sample-driven features from all datasets in the analysis."""
        log.info("Removing Features With Inconsistent Replicates")
        for ds in self.datasets:
            log.info(f"Outlier filtering {ds.dataset_name} dataset (output: outlier_filtered_data)...")
            ds.outlier_filter_data(overwrite=self.overwrite, **kwargs)

    def scale_all_datasets(
        self,
        overwrite: bool = False,
        robust: bool = False,
        **kwargs,
    ) -> None:
        """
        Build each dataset's integration representation from its log-scale ``outlier_filtered_data``.

        * **paired** — per-feature z-score across samples (``ds.scaled_data``: features x samples).
        * **unpaired** — per-condition medians on the log scale, z-scored across conditions
          (``ds.scaled_data``: features x conditions).

        ``robust=True`` uses a MAD-based z-score (scale floored at half the SD).
        After this step, ``integrate_data()`` concatenates ``scaled_data`` across datasets.
        """
        log.info(f"Scaling Data (replicate_pairing='{self.replicate_pairing}')")
        for ds in self.datasets:
            ds.scale_data(
                pairing=self.replicate_pairing,
                robust=robust,
                overwrite=overwrite or self.overwrite,
                **kwargs,
            )

    def link_data(self, overlap_only: bool = True, overwrite: bool = False) -> None:
        """Rename raw_data columns using the link table and store as linked_data."""
        log.info("Linking analysis datasets along shared samples")

        # Check if all datasets already have linked data
        datasets_to_process = [
            ds for ds in self.datasets
            if not ds.check_and_load_attribute('linked_data', ds._linked_data_filename, self.overwrite)
        ]
        if not datasets_to_process:
            return

        # Use integrated_metadata (the full link table) loaded during Analysis.__init__
        linked_data = hlp.link_data_across_datasets(
            datasets=self.datasets,
            integrated_metadata=self.integrated_metadata,
            overlap_only=overlap_only,
        )

        # Set results back to datasets
        for ds in self.datasets:
            if linked_data[ds.dataset_name].empty:
                log.error(f"Linking data resulted in empty table for {ds.dataset_name}. Please check your datasets and link table.")
                sys.exit(1)
            ds.linked_data = linked_data[ds.dataset_name]
            log.info(f"Created linked_data for {ds.dataset_name} with {ds.linked_data.shape[1]} samples and {ds.linked_data.shape[0]} features.")
            log.info(f"Created table: {ds._linked_data_filename}")
            log.info("Created attribute: linked_data")

    def plot_dataset_distributions(
        self,
        bins: int = 50,
        transparency: float = 0.5,
        xlog: bool = False,
        ylog: bool = False,
    ) -> None:
        """Plot histograms of feature values for each dataset in the analysis."""
        log.info("Plotting feature value distributions for all datasets")
        dataframes = {ds.dataset_name: ds.scaled_data for ds in self.datasets if hasattr(ds, "scaled_data")}

        hlp.plot_data_variance_histogram(
            dataframes=dataframes,
            output_dir=self.output_dir,
            bins=bins,
            transparency=transparency,
            xlog=xlog,
            ylog=ylog
        )

    def plot_integrated_pca(self) -> None:
        """Plot histograms of feature values for each dataset in the analysis."""
        log.info("Plotting PCA of integrated features")

        hlp.plot_simple_pca(
            df=self.integrated_data_selected,
            metadata=self._metadata_for_integrated_data(),
            metadata_variables=self.metadata_variables,
            title="Integrated Data PCA",
            output_dir=self.output_dir,
        )

    def integrate_data(
        self,
        overlap_only: bool = True,
        overwrite: bool = False,
    ) -> None:
        """
        Concatenate per-dataset scaled matrices into a single integrated matrix.

        Both tracks are handled symmetrically — ``scale_all_datasets()`` performs
        all transformation logic; this method only concatenates:

        * **sample_resolution** — concatenates ``ds.scaled_data``
          (features x samples) across datasets.
        * **condition_resolution** — concatenates ``ds.scaled_data``
          (features x contrasts) across datasets.
        """
        track = self.integration_mode

        if self.check_and_load_attribute(
            "integrated_data",
            self._integrated_data_filename,
            overwrite or self.overwrite
        ):
            log.info(
                f"\tIntegrated data object 'integrated_data' with "
                f"{self.integrated_data.shape[0]} features and {self.integrated_data.shape[1]} columns."
            )
            self.integration_mode = track
            return

        if track == 'sample_resolution':
            data_attr = 'scaled_data'
            log.info("Integrating data matrices (paired: concatenating per-sample scaled_data)...")
        else:
            data_attr = 'scaled_data'
            log.info("Integrating data matrices (unpaired: concatenating per-condition scaled_data)...")
        for ds in self.datasets:
            if not hasattr(ds, 'scaled_data') or ds.scaled_data is None or ds.scaled_data.empty:
                raise RuntimeError(
                    f"Dataset '{ds.dataset_name}' has no scaled_data. "
                    "Run analysis.scale_all_datasets() before integrate_data()."
                )

        result = hlp.integrate_data(
            datasets=self.datasets,
            overlap_only=overlap_only,
            output_filename=self._integrated_data_filename,
            output_dir=self.output_dir,
            data_attr=data_attr,
        )

        if result.empty:
            log.error("Integrating data resulted in empty table. Please check datasets and parameters.")
            sys.exit(1)

        self.integrated_data = result
        self.integration_mode = track
        log.info(
            f"Created integrated data table with {self.integrated_data.shape[0]} features "
            f"and {self.integrated_data.shape[1]} columns."
        )
        log.info(f"track set to '{self.integration_mode}'")
        log.info(f"Created table: {self._integrated_data_filename}")
        log.info("Created attribute: integrated_data")

    def annotate_integrated_features(self, overlap_only: bool = True, overwrite: bool = False) -> pd.DataFrame:
        """Hybrid: Class orchestration + external annotate_integrated_features function."""
        log.info("Annotating integrated features")
        if self.check_and_load_attribute('feature_annotation_table', self._feature_annotation_table_filename, self.overwrite):
            log.info(f"\tAnnotated features object 'feature_annotation_table' with {self.feature_annotation_table.shape[0]} features and {self.feature_annotation_table.shape[1]} samples.")
            return

        annotation_df = hlp.annotate_integrated_features(
            integrated_data=pd.DataFrame(index=self._tested_feature_index()),
            datasets=self.datasets,
            output_dir=self.output_dir,
            cache_dir=self.project.cache_dir,
            output_filename=self._feature_annotation_table_filename,
            annotation_config=self.analysis_parameters.get('annotation'),
        )

        if annotation_df.empty:
            log.error(f"Annotating integrated features resulted in empty table. Please check your datasets and annotation maps.")
            sys.exit(1)
        self.feature_annotation_table = annotation_df
        log.info(f"Created an annotated integrated features table with {self.feature_annotation_table.shape[0]} entries ({len(self.feature_annotation_table['feature_id'].unique())} unique features) and {self.feature_annotation_table.shape[1]} samples.")
        log.info(f"Created table: {self._feature_annotation_table_filename}")
        log.info("Created attribute: feature_annotation_table")

    def perform_feature_selection(self, overwrite: bool = False, **kwargs) -> None:
        """Hybrid: Class parameter setup + external hlp.perform_feature_selection function."""
        if self.check_and_load_attribute('integrated_data_selected', self._integrated_data_selected_filename, self.overwrite):
            log.info(f"\tFeature selection data object 'integrated_data_selected' with {self.integrated_data_selected.shape[0]} features and {self.integrated_data_selected.shape[1]} samples.")
            return

        feature_selection_params = self.analysis_parameters.get('feature_selection', {})
        log.info(f"Subsetting Features using the {feature_selection_params.get('method', 'unspecified')} method with parameters: {feature_selection_params.get('params', {})}")
        call_params = {
            'data': self.integrated_data,
            'metadata': self.integrated_metadata,
            'config': feature_selection_params,
            'output_dir': self.output_dir,
            'output_filename': self._integrated_data_selected_filename,
            'datasets': self.datasets,
        }
        call_params.update(kwargs)

        result = hlp.perform_feature_selection(**call_params)

        if result.empty:
            log.error(f"Feature selection resulted in empty table. Please check your integrated data and feature selection parameters.")
            sys.exit(1)
        self.integrated_data_selected = result
        log.info(f"Created a subset of the integrated data with {self.integrated_data_selected.shape[0]} samples and {self.integrated_data_selected.shape[1]} features for network analysis.")
        log.info(f"Created table: {self._integrated_data_selected_filename}")
        log.info("Created attribute: integrated_data_selected")

    def calculate_correlated_features(self, overwrite: bool = False, **kwargs) -> None:
        """Hybrid: Class validation + external hlp.calculate_correlated_features function."""
        log.info("Calculating Correlated Features")

        feature_grouping_params = self.analysis_parameters.get('feature_grouping', {})
        selected_method = feature_grouping_params.get('method', 'network_modules')
        correlation_params = feature_grouping_params.get('params', {})

        if selected_method != 'network_modules':
            log.info(f"Selected feature grouping method is '{selected_method}'; skipping correlation computation (not required).")
            return

        if self.check_and_load_attribute('feature_correlation_table', self._feature_correlation_table_filename, self.overwrite):
            log.info(f"\tFeature correlation table object 'feature_correlation_table' with {self.feature_correlation_table.shape[0]} feature pairs.")
            return

        call_params = {
            'data': self.integrated_data_selected,
            'output_filename': self._feature_correlation_table_filename,
            'output_dir': self.output_dir,
            'feature_prefixes': [ds.dataset_name + "_" for ds in self.datasets],
            'method': correlation_params.get('corr_method', 'pearson'),
            'cutoff': correlation_params.get('corr_cutoff', 0.5),
            'keep_negative': correlation_params.get('keep_negative', False),
            'block_size': correlation_params.get('block_size', 500),
            'n_jobs': correlation_params.get('cores', -1),
            'corr_mode': correlation_params.get('corr_mode', 'full'),
        }
        call_params.update(kwargs)

        result = hlp.calculate_correlated_features(**call_params)

        if result.empty:
            log.error(f"Calculating correlated features resulted in empty table. Please check your integrated data and correlation parameters.")
            sys.exit(1)
        self.feature_correlation_table = result
        log.info(f"Created a feature correlation table with {self.feature_correlation_table.shape[0]} feature pairs.")
        log.info(f"Created table: {self._feature_correlation_table_filename}")
        log.info("Created attribute: feature_correlation_table")

    def group_features_step(self, overwrite: bool = False, **kwargs) -> None:
        """Unified feature grouping dispatcher supporting network_modules, hierarchical_clustering, hdbscan, nmf, leiden_knn, wgcna."""
        log.info("Grouping Features")
        submodule_subdir = "submodules"
        submodule_dir = os.path.join(self.output_dir, submodule_subdir)
        os.makedirs(submodule_dir, exist_ok=True)

        feature_grouping_params = self.analysis_parameters.get('feature_grouping', {})
        selected_method = feature_grouping_params.get('method', 'network_modules')
        method_params = feature_grouping_params.get('params', {})

        # Check if outputs already exist
        if self.check_and_load_attribute('feature_network_node_table', self._feature_network_node_table_filename, self.overwrite) and \
            self.check_and_load_attribute('feature_network_edge_table', self._feature_network_edge_table_filename, self.overwrite):
            if selected_method == 'network_modules':
                log.info("Displaying existing network visualization...")
                hlp.display_existing_network(
                    graph_file=self._feature_network_graph_filename,
                    node_table=self.feature_network_node_table,
                    edge_table=self.feature_network_edge_table,
                    network_layout=method_params.get('network_layout', None)
                )
            else:
                log.info(f"Feature grouping table already exists ({selected_method}). Loaded from disk.")
            return
        else:
            hlp.clear_directory(submodule_dir)

        output_filenames = {
            'graph': self._feature_network_graph_filename,
            'node_table': self._feature_network_node_table_filename,
            'edge_table': self._feature_network_edge_table_filename,
            'submodule_path': submodule_dir
        }

        # For network_modules, feature_correlation_table must exist
        feature_correlation_table = None
        if selected_method == 'network_modules':
            if not hasattr(self, 'feature_correlation_table') or self.feature_correlation_table is None:
                log.error("feature_correlation_table is required for network_modules grouping. Run calculate_correlated_features() first.")
                sys.exit(1)
            feature_correlation_table = self.feature_correlation_table

        call_params = {
            'data': self.integrated_data_selected,
            'method': selected_method,
            'method_params': method_params,
            'output_dir': self.output_dir,
            'output_filenames': output_filenames,
            'datasets': self.datasets,
            'annotation_df': self.feature_annotation_table,
            'integrated_data': self.integrated_data_selected,
            'integrated_metadata': self._metadata_for_integrated_data(),
            'feature_correlation_table': feature_correlation_table,
        }
        call_params.update(kwargs)

        node_table, edge_table = hlp.group_features(**call_params)

        if node_table.empty:
            log.error(f"Feature grouping resulted in empty node table. Please check your data and grouping parameters.")
            sys.exit(1)

        self.feature_network_node_table = node_table
        self.feature_network_edge_table = edge_table

        log.info(f"Created table: {self._feature_network_node_table_filename}")
        log.info("Created attribute: feature_network_node_table")
        log.info(f"Created table: {self._feature_network_edge_table_filename}")
        log.info("Created attribute: feature_network_edge_table")

    def group_features(self, overwrite: bool = False, **kwargs) -> None:
        """
        Public entry point for feature grouping.

        Reads ``feature_grouping.method`` from the analysis config and dispatches
        to the appropriate grouping backend:

        * ``network_modules``         - pairwise Pearson/Spearman correlation → graph →
          Louvain/Leiden community detection.  Requires
          ``calculate_correlated_features()`` to have been run first (called
          automatically if not yet present).
        * ``hierarchical_clustering`` - scipy agglomerative clustering on feature vectors.
        * ``hdbscan``                 - HDBSCAN density-based clustering.
        * ``nmf``                     - Non-negative Matrix Factorization with automatic
          component count selection via reconstruction-error elbow.
        * ``leiden_knn``              - Leiden community detection on an approximate
          k-nearest-neighbor graph (pynndescent); resolution auto-selected by
          maximising graph modularity.
        * ``wgcna``                   - Weighted Gene Co-expression Network Analysis.
          Builds a soft-thresholded adjacency matrix, computes the Topological
          Overlap Matrix (TOM), clusters features, and detects modules.  Writes
          full WGCNA diagnostic outputs (soft-threshold plot, dendrogram,
          module eigengenes, kME, kIN)
          to ``<output_dir>/wgcna_results/``.

        All methods write a node table (``feature_network_node_table``) with a
        unified ``group`` column and an edge table (``feature_network_edge_table``)
        to disk, and store them as attributes on the Analysis object.

        For ``network_modules`` the correlation step is run automatically if
        ``feature_correlation_table`` is not yet present.  For all other methods
        (including ``wgcna``) the correlation step is skipped.
        """
        feature_grouping_params = self.analysis_parameters.get('feature_grouping', {})
        selected_method = feature_grouping_params.get('method', 'network_modules')

        # For network_modules, run the correlation step first if needed
        if selected_method == 'network_modules':
            if not hasattr(self, 'feature_correlation_table') or \
               (hasattr(self, 'feature_correlation_table') and self.feature_correlation_table.empty):
                log.info("network_modules selected — running calculate_correlated_features() first...")
                self.calculate_correlated_features(overwrite=overwrite)

        self.group_features_step(overwrite=overwrite, **kwargs)

    def _tested_feature_index(self) -> pd.Index:
        """Integrated features plus every feature of each dataset's ``log_data`` (the features the
        explorer tests against the design), with dataset-prefixed IDs."""
        ids = pd.Index(self.integrated_data.index.astype(str))
        means = self._mean_log_abundance()
        return ids.append(pd.Index(means.index).difference(ids))

    def _mean_log_abundance(self) -> pd.Series:
        """Mean log2 abundance per feature (prefixed IDs); breaks ties between compound representatives."""
        parts = []
        for ds in self.datasets:
            ds.check_and_load_attribute('log_data', ds._log_data_filename, False)
            df = getattr(ds, 'log_data', None)
            if df is None or df.empty:
                continue
            m = df.mean(axis=1)
            m.index = [i if i.startswith(f"{ds.dataset_name}_") else f"{ds.dataset_name}_{i}"
                       for i in m.index.astype(str)]
            parts.append(m)
        return pd.concat(parts) if parts else pd.Series(dtype=float)

    def latent_factors(self, overwrite: bool = False) -> dict:
        """Fit MOFA+ shared latent factors (``<analysis_dir>/latent_factors/``; label-free)."""
        from tools import latent_factors as lf
        return lf.run_stage(self.output_dir, {ds.dataset_name: ds.output_dir for ds in self.datasets},
                            self.replicate_pairing, self.analysis_parameters.get('latent_factors'),
                            overwrite=overwrite or self.overwrite)

    def build_explorer(self, explorer_config: Optional[dict] = None, force: bool = False) -> str:
        """Precompute the explorer bundle (``<analysis_dir>/explorer/``) for the Dash app."""
        from tools.explorer_bundle.build import build_explorer_bundle
        return build_explorer_bundle(self.output_dir, explorer_config=explorer_config,
                                     dataset_names=self.dataset_names,
                                     design_config=self.project.design_config,
                                     term_filter_config=self.analysis_parameters.get('pathway_enrichment'),
                                     datasets_config=self.datasets_config,
                                     run_info={
                                         "project_name": self.project.project_name,
                                         "data_processing_hash": self.data_processing_tag,
                                         "analysis_hash": self.analysis_tag,
                                         "replicate_pairing": self.replicate_pairing,
                                         "grouping_method": self.analysis_parameters.get(
                                             'feature_grouping', {}).get('method'),
                                         "grouping_params": self.analysis_parameters.get(
                                             'feature_grouping', {}).get('params', {}),
                                     },
                                     force=force)

# Create properties for Analysis class
manual_file_storage = {
    'integrated_metadata': 'integrated_metadata.csv',
    'integrated_data': 'integrated_data.csv',
    'feature_annotation_table': 'feature_annotation_table.csv',
    'integrated_data_selected': 'integrated_data_selected.csv',
    'feature_correlation_table': 'feature_correlation_table.csv',
    'feature_network_graph': 'feature_network_graph.graphml',
    'feature_network_edge_table': 'feature_network_edge_table.csv',
    'feature_network_node_table': 'feature_network_node_table.csv',
}
#for attr in config['analysis']['file_storage']:
for attr, filename in manual_file_storage.items():
    setattr(Analysis, attr, Analysis._create_property(None, attr, f'_{attr}_filename'))