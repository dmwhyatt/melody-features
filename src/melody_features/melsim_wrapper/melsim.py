"""
This is a Python wrapper for the R package 'melsim' (https://github.com/sebsilas/melsim).
This wrapper allows the user to easily interface with the melsim package using numpy arrays
representing melodies.

Melsim is a package for computing similarity between melodies, and is being developed by
Sebastian Silas (https://sebsilas.com/) and Klaus Frieler
(https://www.aesthetics.mpg.de/en/the-institute/people/klaus-frieler.html).

Melsim is based on SIMILE, which was written by Daniel Müllensiefen and Klaus Frieler in 2006.
This package is used to compare two or more melodies pairwise across a range of similarity measures.
Not all similarity measures are implemented in melsim, but the ones that are can be used here.

All of the following similarity measures are implemented and functional in melsim:
Please be aware that the names of the similarity measures are case-sensitive.

Num:        Name:
1           Jaccard
2       Kulczynski2
3            Russel
4             Faith
5          Tanimoto
6              Dice
7            Mozley
8            Ochiai
9            Simpson
10           cosine
11          angular
12      correlation
13        Tschuprow
14           Cramer
15            Gower
16        Euclidean
17        Manhattan
18         supremum
19         Canberra
20            Chord
21         Geodesic
22             Bray
23          Soergel
24           Podani
25        Whittaker
26         eJaccard
27            eDice
28   Bhjattacharyya
29       divergence
30        Hellinger
31    edit_sim_utf8
32         edit_sim
33      Levenshtein
34          sim_NCD
35            const
36          sim_dtw
37           opti3

The following similarity measures are not currently functional in melsim:
1    count_distinct (set-based)
2          tversky (set-based)
3   simple matching
4   braun_blanquet (set-based)
5        minkowski (vector-based)
6           ukkon (distribution-based)
7      sum_common (distribution-based)
8       distr_sim (distribution-based)
9   stringdot_utf8 (sequence-based)
10            pmi (special)
11       sim_emd (special)

Further to the similarity measures, melsim allows the user to specify which domain the
similarity should be calculated for. This is referred to as a "transformation" in melsim,
and all of the following transformations are implemented and functional:

Num:        Name:
1           pitch
2           int
3           fuzzy_int
4           parsons
5           pc
6           ioi_class
7           duration_class
8           int_X_ioi_class
9           implicit_harmonies

The following transformations are not currently functional in melsim:

Num:        Name:
1           ioi
2           phrase_segmentation

"""


import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
from itertools import combinations
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# List of available similarity measures that use built-in similarity_measures$
BUILTIN_SIMILARITY_MEASURES = {
    "opti3", "Jaccard", "Kulczynski2", "Russel", "Faith", "Tanimoto", "Dice",
    "Mozley", "Ochiai", "Simpson", "cosine", "angular", "correlation",
    "Tschuprow", "Cramer", "Gower", "Euclidean", "Manhattan", "supremum",
    "Canberra", "Chord", "Geodesic", "Bray", "Soergel", "Podani", "Whittaker",
    "eJaccard", "eDice", "Bhjattacharyya", "divergence", "Hellinger",
    "edit_sim_utf8", "edit_sim", "Levenshtein", "sim_NCD", "const", "sim_dtw"
}

r_cran_packages = [
    "tibble",
    "R6",
    "remotes",
    "dplyr",
    "magrittr",
    "proxy",
    "purrr",
    "purrrlyr",
    "tidyr",
    "yaml",
    "stringr",
    "emdist",
    "dtw",
    "ggplot2",
    "cba",
    "jsonlite",
]
r_github_packages = ["melsim"]
github_repos = {
    "melsim": "sebsilas/melsim",
}


# The R snippets below take their data from ``commandArgs()``. Package names
# and repositories are passed as arguments after the script, never pasted
# into R source.
_R_MISSING_PACKAGES = """
packages <- commandArgs(trailingOnly = TRUE)
missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
cat(missing, sep = "\n")
"""

_R_INSTALL_CRAN = """
packages <- commandArgs(trailingOnly = TRUE)
utils::chooseCRANmirror(ind = 1)
utils::install.packages(packages, dependencies = TRUE)
"""

_R_INSTALL_GITHUB = """
repos <- commandArgs(trailingOnly = TRUE)
if (!requireNamespace("remotes", quietly = TRUE)) {
    utils::chooseCRANmirror(ind = 1)
    utils::install.packages("remotes")
}
for (repo in repos) {
    remotes::install_github(repo, upgrade = "always", dependencies = TRUE)
}
"""

# The batch runner that every similarity call goes through.
_BATCH_SCRIPT = Path(__file__).with_name("melsim_batch.R")


def _missing_r_packages(packages: Sequence[str]) -> List[str]:
    """Return the packages in ``packages`` that R cannot load."""
    result = subprocess.run(
        ["Rscript", "-e", _R_MISSING_PACKAGES, *packages],
        capture_output=True,
        text=True,
        check=True,
        stdin=subprocess.DEVNULL,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def check_r_packages_installed(install_missing: bool = False, n_retries: int = 3):
    """Check if required R packages are installed."""
    from tenacity import RetryError, Retrying, stop_after_attempt, wait_exponential

    try:
        missing_packages = _missing_r_packages(r_cran_packages + r_github_packages)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Error checking R packages: {e.stderr}")

    if not missing_packages:
        return
    if not install_missing:
        raise ImportError(
            f"Packages {missing_packages} are required but not installed. "
            "You can install them by running: install_dependencies()"
        )
    for package in missing_packages:
        try:
            for attempt in Retrying(
                stop=stop_after_attempt(n_retries),
                wait=wait_exponential(multiplier=1, min=1, max=10),
            ):
                with attempt:
                    install_r_package(package)
        except RetryError as e:
            raise RuntimeError(
                f"Failed to install R package '{package}' after {n_retries} attempts. "
                "See above for the traceback."
            ) from e


def install_r_package(package: str):
    """Install an R package."""
    logger = logging.getLogger("melody_features")
    if package in r_cran_packages:
        logger.info(f"Installing CRAN package '{package}'...")
        subprocess.run(
            ["Rscript", "-e", _R_INSTALL_CRAN, package], check=True, stdin=subprocess.DEVNULL
        )
    elif package in r_github_packages:
        logger.info(f"Installing GitHub package '{package}'...")
        subprocess.run(
            ["Rscript", "-e", _R_INSTALL_GITHUB, github_repos[package]],
            check=True,
            stdin=subprocess.DEVNULL,
        )
    else:
        raise ValueError(f"Unknown package type for '{package}'")


def install_dependencies():
    """Install all required R packages."""
    logger = logging.getLogger("melody_features")

    try:
        missing_cran = _missing_r_packages(r_cran_packages)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Error checking CRAN packages: {e.stderr}")
    if missing_cran:
        logger.info("Installing missing CRAN packages...")
        subprocess.run(
            ["Rscript", "-e", _R_INSTALL_CRAN, *missing_cran], check=True, stdin=subprocess.DEVNULL
        )
    else:
        logger.info("Skipping install: All CRAN packages are already installed.")

    try:
        missing_github = _missing_r_packages(r_github_packages)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Error checking GitHub packages: {e.stderr}")
    if missing_github:
        logger.info("Installing missing GitHub packages...")
        repos = [github_repos[package] for package in missing_github]
        for repo in repos:
            logger.info(f"Installing {repo}...")
        subprocess.run(
            ["Rscript", "-e", _R_INSTALL_GITHUB, *repos], check=True, stdin=subprocess.DEVNULL
        )
    else:
        logger.info("Skipping install: All GitHub packages are already installed.")

    # install.packages only warns when a package fails, so check again.
    still_missing = _missing_r_packages(r_cran_packages + r_github_packages)
    if still_missing:
        raise RuntimeError(f"These R packages could not be installed: {still_missing}")
    logger.info("All dependencies are installed and up to date.")


def get_similarity_from_midi(
    midi_path1: Union[str, Path, List[Union[str, Path]]],
    midi_path2: Union[str, Path] = None,
    method: Union[str, List[str]] = "opti3",
    transformation: Union[str, List[str]] = None,
    output_file: Union[str, Path] = None,
    n_cores: int = None,
    batch_size: int = 100,
    r_timeout: int = 300,
) -> Union[float, Dict[Tuple[str, str, str, str], float]]:
    """Calculate similarity between MIDI files using melsim.

    This function directly calls melsim's read_midi and similarity functions
    for consistency.

    Parameters
    ----------
    midi_path1 : Union[str, Path, List[Union[str, Path]]]
        Path to first MIDI file, directory containing MIDI files, or list of MIDI file paths
    midi_path2 : Union[str, Path], optional
        Path to second MIDI file. Ignored if midi_path1 is a directory or list
    method : Union[str, List[str]], default="opti3"
        Name of the similarity method(s) to use. Can be a single method or a list of methods.
        Use built-in measures like "opti3", "Jaccard", "edit_sim", etc.
    transformation : Union[str, List[str]], optional
        Transformation to apply (only used for non-opti3 measures).
        Options: "pitch", "int", "fuzzy_int", "parsons", "pc", etc.
    output_file : Union[str, Path], optional
        If provided and doing pairwise comparisons, save results to this file.
    n_cores : int, optional
        Number of CPU cores to use for parallel processing. Defaults to all available cores.
    batch_size : int, default=100
        Number of comparisons to process in each R batch call
    r_timeout : int, default=300
        Seconds before an R subprocess is killed and a RuntimeError is raised.
        Guards against indefinite hangs.

    Returns
    -------
    Union[float, Dict[Tuple[str, str, str, str], float]]
        If comparing two files, returns similarity value.
        If comparing multiple files, returns dictionary mapping tuples of
        (file1, file2, method, transformation) to their similarity values
    """
    logger = logging.getLogger("melody_features")
    
    # Convert single method to list
    methods = [method] if isinstance(method, str) else list(method)
    
    # Handle transformation (only needed for certain measures)
    transformations = None
    if transformation is not None:
        transformations = [transformation] if isinstance(transformation, str) else list(transformation)

    # Determine file list
    if isinstance(midi_path1, list):
        midi_files = [Path(f) for f in midi_path1]
        is_pairwise = True
    else:
        midi_path1 = Path(midi_path1)
        if midi_path1.is_dir():
            midi_files = list(midi_path1.glob("*.mid")) + list(midi_path1.glob("*.midi"))
            is_pairwise = True
        else:
            if midi_path2 is None:
                raise ValueError("midi_path2 is required when midi_path1 is a single file")
            midi_files = None
            is_pairwise = False

    if is_pairwise:
        # Pairwise comparison of multiple files
        if not midi_files or len(midi_files) < 2:
            raise ValueError("Need at least 2 MIDI files for pairwise comparison")
        
        return _compute_pairwise_similarities(
            midi_files, methods, transformations, output_file, batch_size, logger,
            r_timeout=r_timeout,
        )
    else:
        # Single pair comparison
        return _compute_single_similarity(
            midi_path1, Path(midi_path2), methods[0],
            transformations[0] if transformations else None,
            r_timeout=r_timeout,
        )


# Composite measures that can be accessed directly via similarity_measures$
COMPOSITE_MEASURES = {"opti3"}


class MelsimError(RuntimeError):
    """A melsim comparison could not be computed."""


def _check_name(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _file_spec(path: Union[str, Path]) -> Dict[str, str]:
    return {"path": str(Path(path).resolve())}


def _notes_spec(name: str, pitches, starts, ends) -> Dict[str, Any]:
    pitches = np.asarray(pitches, dtype=float)
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    if not (pitches.ndim == starts.ndim == ends.ndim == 1):
        raise ValueError(f"{name}: pitches, starts and ends must be one-dimensional")
    if not (len(pitches) == len(starts) == len(ends)):
        raise ValueError(
            f"{name}: pitches, starts and ends must have the same length "
            f"(got {len(pitches)}, {len(starts)}, {len(ends)})"
        )
    durations = ends - starts
    for label, values in (("pitches", pitches), ("starts", starts), ("ends", ends)):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name}: {label} must be finite numbers")
    return {
        "name": name,
        "onset": starts.tolist(),
        "pitch": pitches.tolist(),
        "duration": durations.tolist(),
    }


def _validate_response(entry: Any, position: int) -> Dict[str, Any]:
    """Check one entry of the R response and return it in normal form.

    Every entry has a ``status`` of ``"ok"``, ``"undefined"`` or ``"failed"``.
    ``score`` is a finite float for ``"ok"`` and ``None`` otherwise.
    """
    if not isinstance(entry, dict):
        raise MelsimError(f"R response entry {position} is not an object: {entry!r}")
    status = entry.get("status")
    score = entry.get("score")
    error = entry.get("error")
    if status == "ok":
        if isinstance(score, bool) or not isinstance(score, Real) or not math.isfinite(score):
            raise MelsimError(f"R response entry {position} has an invalid score: {score!r}")
        return {"status": "ok", "score": float(score), "error": None}
    if status in ("undefined", "failed"):
        if score is not None:
            raise MelsimError(
                f"R response entry {position} has status {status!r} but a score: {score!r}"
            )
        return {"status": status, "score": None, "error": str(error) if error else status}
    raise MelsimError(f"R response entry {position} has an unknown status: {status!r}")


_UTF8_LOCALE = re.compile(r"utf-?8", re.IGNORECASE)


def _utf8_environment(environ) -> Dict[str, str]:
    """Return a copy of ``environ`` in which R's character locale is UTF-8.

    Paths reach R as UTF-8 text, and R needs a UTF-8 locale to open them.
    The effective locale is LC_ALL if set, else LC_CTYPE, else LANG. When it
    is not UTF-8, LC_ALL is set to a UTF-8 locale that exists on the host:
    ``en_US.UTF-8`` on macOS, where ``C.UTF-8`` is missing on older
    releases, and ``C.UTF-8`` elsewhere.
    """
    env = dict(environ)
    effective = env.get("LC_ALL") or env.get("LC_CTYPE") or env.get("LANG") or ""
    if not _UTF8_LOCALE.search(effective):
        env["LC_ALL"] = "en_US.UTF-8" if sys.platform == "darwin" else "C.UTF-8"
    return env


def _run_melsim(
    melodies: List[Dict[str, Any]],
    comparisons: List[Dict[str, Any]],
    r_timeout: int = 300,
) -> List[Dict[str, Any]]:
    """Run ``melsim_batch.R`` and return one validated entry per comparison.

    The request and response are JSON files in a private temporary
    directory. The R script reads every path, name and note value as data,
    so nothing from the caller becomes R source code.
    """
    if not comparisons:
        return []

    with tempfile.TemporaryDirectory(prefix="melsim_") as tmp:
        request_path = Path(tmp) / "request.json"
        response_path = Path(tmp) / "response.json"
        try:
            request_path.write_text(
                json.dumps(
                    {"melodies": melodies, "comparisons": comparisons},
                    allow_nan=False,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except UnicodeEncodeError as e:
            raise ValueError(
                "melsim needs file names that are valid UTF-8; this one is not: "
                f"{e.object[max(e.start - 40, 0):e.end + 40]!r}"
            ) from None
        env = _utf8_environment(os.environ)
        try:
            subprocess.run(
                ["Rscript", "--vanilla", str(_BATCH_SCRIPT), str(request_path), str(response_path)],
                capture_output=True,
                text=True,
                check=True,
                stdin=subprocess.DEVNULL,
                timeout=r_timeout,
                env=env,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"R batch process timed out after {r_timeout}s ({len(comparisons)} comparisons)."
            )
        except subprocess.CalledProcessError as e:
            stderr_snippet = (e.stderr or "").strip()[-2000:]
            raise RuntimeError(
                "R batch process exited with error.\n"
                f"R stderr (last 2000 chars):\n{stderr_snippet or '(empty)'}"
            )

        try:
            raw = json.loads(response_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise RuntimeError("R batch process wrote no response file.")
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Error parsing R JSON output: {e}")

    if not isinstance(raw, list) or len(raw) != len(comparisons):
        got = len(raw) if isinstance(raw, list) else type(raw).__name__
        raise MelsimError(
            f"R returned {got} results for {len(comparisons)} comparisons; "
            "results cannot be matched to their comparisons."
        )
    return [_validate_response(entry, i) for i, entry in enumerate(raw)]


def _single_score(entry: Dict[str, Any], description: str) -> float:
    """The score for a one-comparison call: a float, NaN if undefined."""
    if entry["status"] == "ok":
        return entry["score"]
    if entry["status"] == "undefined":
        logging.getLogger("melody_features").warning(
            "melsim gave no score for %s: %s", description, entry["error"]
        )
        return float("nan")
    raise RuntimeError(f"Error calculating similarity ({description}): {entry['error']}")


def _compute_single_similarity(
    file1: Path,
    file2: Path,
    method: str,
    transformation: str = None,
    r_timeout: int = 300,
) -> float:
    """Compute similarity between two MIDI files with a single R call.

    Returns NaN (with a warning) when melsim gives no score for the pair,
    and raises ``RuntimeError`` when the comparison cannot run.
    """
    method = _check_name(method, "method")
    trans = _check_name(transformation or "pitch", "transformation")
    [entry] = _run_melsim(
        [_file_spec(file1), _file_spec(file2)],
        [{"i1": 0, "i2": 1, "method": method, "transformation": trans}],
        r_timeout=r_timeout,
    )
    return _single_score(entry, f"{Path(file1).name} vs {Path(file2).name}, {method}/{trans}")


def _compute_pairwise_similarities(
    midi_files: List[Path],
    methods: List[str],
    transformations: List[str] = None,
    output_file: Union[str, Path] = None,
    batch_size: int = 100,
    logger = None,
    r_timeout: int = 300,
) -> Dict[Tuple[str, str, str, str], float]:
    """Compute pairwise similarities between multiple MIDI files.
    
    Uses batched R calls for efficiency - one R process handles many comparisons.
    """
    from tqdm import tqdm
    
    if logger is None:
        logger = logging.getLogger("melody_features")
    
    # Default transformation
    if transformations is None:
        transformations = ["pitch"]
    
    # Generate all pairs and method/transformation combinations
    file_pairs = list(combinations(midi_files, 2))
    
    all_comparisons = []
    for f1, f2 in file_pairs:
        for method in methods:
            for trans in transformations:
                all_comparisons.append((f1, f2, method, trans))
    
    logger.info(f"Computing {len(all_comparisons)} similarity comparisons...")
    
    # Process in batches
    results = {}
    for i in tqdm(range(0, len(all_comparisons), batch_size), desc="Processing batches"):
        batch = all_comparisons[i:i + batch_size]
        batch_results = _compute_batch_similarities(batch, r_timeout=r_timeout)
        results.update(batch_results)
    
    # Save to file if requested
    if output_file:
        _save_results(results, output_file, logger)
    
    return results


def _compute_batch_similarities(
    comparisons: List[Tuple[Path, Path, str, str]],
    r_timeout: int = 300,
) -> Dict[Tuple[str, str, str, str], float]:
    """Compute a batch of similarities in a single R process.

    Parameters
    ----------
    comparisons : List[Tuple[Path, Path, str, str]]
        List of (file1, file2, method, transformation) tuples

    Returns
    -------
    Dict[Tuple[str, str, str, str], float]
        ``(file1 name, file2 name, method, transformation)`` to score, for
        every comparison that produced a score. A comparison that fails
        (missing or unreadable file, unknown measure) or for which melsim
        gives no score is left out and logged; it never affects the scores
        of the other comparisons.
    """
    if not comparisons:
        return {}

    file_index: Dict[str, int] = {}
    melodies: List[Dict[str, str]] = []
    requests = []
    for f1, f2, method, trans in comparisons:
        indices = []
        for f in (f1, f2):
            spec = _file_spec(f)
            if spec["path"] not in file_index:
                file_index[spec["path"]] = len(melodies)
                melodies.append(spec)
            indices.append(file_index[spec["path"]])
        requests.append({
            "i1": indices[0],
            "i2": indices[1],
            "method": _check_name(method, "method"),
            "transformation": _check_name(trans or "pitch", "transformation"),
        })

    entries = _run_melsim(melodies, requests, r_timeout=r_timeout)

    results = {}
    problems = []
    for (f1, f2, method, trans), entry in zip(comparisons, entries):
        key = (Path(f1).name, Path(f2).name, method, trans)
        if entry["status"] == "ok":
            results[key] = entry["score"]
        else:
            problems.append(f"{key}: {entry['error']}")

    if problems:
        shown = "\n  ".join(problems[:10])
        more = f"\n  ... and {len(problems) - 10} more" if len(problems) > 10 else ""
        logging.getLogger("melody_features").warning(
            "%d of %d melsim comparisons gave no score:\n  %s%s",
            len(problems), len(comparisons), shown, more,
        )
    return results


def _save_results(
    results: Dict[Tuple, float],
    output_file: Union[str, Path],
    logger
):
    """Save results to a JSON file."""
    import pandas as pd
    
    # Handle both 3-tuple (file1, file2, method) and 4-tuple (file1, file2, method, transformation) keys
    rows = []
    for key, sim in results.items():
        if len(key) == 3:
            f1, f2, m = key
            rows.append({"file1": f1, "file2": f2, "method": m, "similarity": sim})
        elif len(key) == 4:
            f1, f2, m, trans = key
            rows.append({"file1": f1, "file2": f2, "method": m, "transformation": trans, "similarity": sim})
        else:
            # Fallback for unexpected key formats
            rows.append({"key": str(key), "similarity": sim})
    
    df = pd.DataFrame(rows)
    
    output_file = Path(output_file)
    if not output_file.suffix:
        output_file = output_file.with_suffix(".json")
    
    df.to_json(output_file, orient="records", indent=2)
    logger.info(f"Results saved to {output_file}")


# Legacy function for backward compatibility
def get_similarity(
    melody1_pitches: np.ndarray,
    melody1_starts: np.ndarray,
    melody1_ends: np.ndarray,
    melody2_pitches: np.ndarray,
    melody2_starts: np.ndarray,
    melody2_ends: np.ndarray,
    method: str,
    transformation: str = "pitch",
    r_timeout: int = 300,
) -> float:
    """Calculate similarity between two melodies using the specified method.

    This is a legacy function that accepts pre-parsed melody data.
    For better performance, use get_similarity_from_midi() which uses
    melsim's built-in MIDI reader.

    Returns NaN (with a warning) when melsim gives no score, and raises
    ``RuntimeError`` when the comparison cannot run.
    """
    method = _check_name(method, "method")
    trans = _check_name(transformation or "pitch", "transformation")
    melodies = [
        _notes_spec("melody1", melody1_pitches, melody1_starts, melody1_ends),
        _notes_spec("melody2", melody2_pitches, melody2_starts, melody2_ends),
    ]
    [entry] = _run_melsim(
        melodies,
        [{"i1": 0, "i2": 1, "method": method, "transformation": trans}],
        r_timeout=r_timeout,
    )
    return _single_score(entry, f"{method}/{trans}")


def load_midi_file(
    file_path: Union[str, Path]
) -> Tuple[List[int], List[float], List[float]]:
    """Load MIDI file and extract melody attributes.

    Parameters
    ----------
    file_path : Union[str, Path]
        Path to MIDI file

    Returns
    -------
    Tuple[List[int], List[float], List[float]]
        Tuple of (pitches, start_times, end_times)
    """
    from melody_features.io.midi import import_midi
    
    midi_data = import_midi(str(file_path))

    if midi_data is None:
        raise ValueError(f"Could not import MIDI file: {file_path}")

    return midi_data["pitches"], midi_data["starts"], midi_data["ends"]


# ============================================================================
# Legacy functions for backwards compatibility
# ============================================================================

def check_python_package_installed(package: str):
    """Check if a Python package is installed."""
    try:
        __import__(package)
    except ImportError:
        raise ImportError(
            f"Package '{package}' is required but not installed. "
            f"Please install it using pip: pip install {package}"
        )


def _convert_strings_to_tuples(d: Dict) -> Dict:
    """Convert string keys back to tuples where needed."""
    result = {}
    for k, v in d.items():
        if isinstance(v, dict):
            result[k] = _convert_strings_to_tuples(v)
        else:
            result[k] = v
    return result


def _compute_similarity(args: Tuple) -> float:
    """Compute similarity between two melodies using R script.

    Legacy function for backwards compatibility.

    Parameters
    ----------
    args : Tuple
        Tuple containing (melody1_data, melody2_data, method, transformation)
        where melody_data is a tuple of (pitches, starts, ends)

    Returns
    -------
    float
        Similarity value
    """
    melody1_data, melody2_data, method, transformation = args
    
    return get_similarity(
        np.array(melody1_data[0]),
        np.array(melody1_data[1]),
        np.array(melody1_data[2]),
        np.array(melody2_data[0]),
        np.array(melody2_data[1]),
        np.array(melody2_data[2]),
        method,
        transformation,
    )


def _batch_compute_similarities(args_list: List[Tuple]) -> List[float]:
    """Compute similarities for a batch of melody pairs.

    Legacy function - now uses the optimized batch processing internally.

    Parameters
    ----------
    args_list : List[Tuple]
        List of argument tuples for _compute_similarity

    Returns
    -------
    List[float]
        List of similarity values
    """
    if not args_list:
        return []
    
    # Extract unique method (assuming all use the same method)
    method = args_list[0][2]
    
    # Build comparisons for batch processing
    # Create temp files and use the batch approach
    results = []
    for args in args_list:
        melody1_data, melody2_data, method, transformation = args
        result = get_similarity(
            np.array(melody1_data[0]),
            np.array(melody1_data[1]),
            np.array(melody1_data[2]),
            np.array(melody2_data[0]),
            np.array(melody2_data[1]),
            np.array(melody2_data[2]),
            method,
            transformation,
        )
        results.append(result)
    
    return results
