from melody_features.utils.warnings import suppress_common_melody_warnings

suppress_common_melody_warnings()

"""
Module for computing corpus-based features from melodic n-grams, similar to FANTASTIC's
implementation. This module handles the corpus analysis and saves statistics to JSON.
Runtime corpus-dependent feature calculations are handled in corpus_features.py.
"""
import hashlib
import json
import logging
import math
from collections import Counter
from numbers import Integral, Real
import os
import tempfile
import multiprocessing as mp
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Optional, Set, Union

from natsort import natsorted
from tqdm import tqdm

from melody_features.io.midi import import_midi, list_midi_files, load_midi
from melody_features.melody_tokenizer import FantasticTokenizer, FANTASTIC_TOKENIZER_VERSION
from melody_features.ngram_counter import NGramCounter
from melody_features.core.representations import Melody, read_midijson

# Corpus paths for easy access
try:
    essen_corpus = resources.files("melody_features") / "corpora" / "essen_folksong_collection"
    pearce_default_idyom = resources.files("melody_features") / "corpora" / "pearce_default_idyom"
except ImportError:
    # Fallback for development or when package is not installed
    essen_corpus = Path(__file__).parent / "corpora" / "essen_folksong_collection"
    pearce_default_idyom = Path(__file__).parent / "corpora" / "pearce_default_idyom"

# Version of the corpus statistics file layout. 2: per-n-gram term-frequency
# sums (for global weights), a fingerprint of the corpus files and the
# `parity` setting (#19, #23, D17).
CORPUS_STATS_FORMAT_VERSION = 2


def melody_ngram_counts(
    melody: Melody,
    n_range: Tuple[int, int] = (1, 5),
    phrase_gap: float = 1.5,
    parity: bool = False,
) -> Dict[tuple, int]:
    """Within-phrase m-type n-gram counts of one melody, for orders in ``n_range``."""
    counter = NGramCounter()
    counter.count_sequences(
        FantasticTokenizer(parity=parity).tokenize_phrases(melody, phrase_gap),
        max_order=n_range[1],
    )
    return {
        ngram: count
        for ngram, count in counter.get_counts().items()
        if len(ngram) >= n_range[0]
    }


def process_melody_ngrams(args) -> Dict[tuple, int]:
    """Within-phrase n-gram counts for a single melody (worker entry point).

    Parameters
    ----------
    args : tuple
        ``(melody, n_range)``, ``(melody, n_range, phrase_gap)`` or
        ``(melody, n_range, phrase_gap, parity)``; phrase_gap defaults to
        1.5 and parity to False.

    Returns
    -------
    dict
        Each n-gram found in the melody, with its count
    """
    suppress_common_melody_warnings()

    if not 2 <= len(args) <= 4:
        raise ValueError(
            "process_melody_ngrams expects (melody, n_range[, phrase_gap[, parity]])"
        )
    melody, n_range, phrase_gap, parity = tuple(args) + (1.5, False)[len(args) - 2:]
    return melody_ngram_counts(melody, n_range, phrase_gap, parity)


def corpus_stats_from_counts(
    documents: Iterable[Dict[tuple, int]],
    n_range: Tuple[int, int] = (1, 5),
    phrase_gap: float = 1.5,
    parity: bool = False,
    n_melodies: Optional[int] = None,
) -> Dict:
    """Corpus statistics from the n-gram counts of each corpus melody.

    A melody with no n-grams is not a document, as in FANTASTIC (it is left
    out of `corpus_size`). For each n-gram the file stores its document
    frequency (``count``), its total frequency over the corpus (``total``) and
    ``tf_log_tf``, the sum of ``tf * log2(tf)`` over the documents that
    contain it. Together these give FANTASTIC's global weight, which needs
    each document's term frequency (#23).
    """
    entries: Dict[str, Dict[str, float]] = {}
    corpus_size = 0
    n_seen = 0
    for counts in documents:
        n_seen += 1
        if not counts:
            continue
        corpus_size += 1
        for ngram, tf in counts.items():
            entry = entries.setdefault(str(ngram), {"count": 0, "total": 0, "tf_log_tf": 0.0})
            entry["count"] += 1
            entry["total"] += int(tf)
            entry["tf_log_tf"] += float(tf) * math.log2(tf)

    return {
        "format_version": CORPUS_STATS_FORMAT_VERSION,
        "tokenizer_version": FANTASTIC_TOKENIZER_VERSION,
        "phrase_gap": phrase_gap,
        "n_range": list(n_range),
        "parity": bool(parity),
        "corpus_size": corpus_size,
        "n_melodies": n_seen if n_melodies is None else n_melodies,
        "document_frequencies": entries,
    }


def compute_corpus_ngrams(
    melodies: List[Melody],
    n_range: Tuple[int, int] = (1, 5),
    phrase_gap: float = 1.5,
    njobs: Optional[int] = -1,
    parity: bool = False,
) -> Dict:
    """Compute n-gram statistics across a corpus using multiprocessing.

    Parameters
    ----------
    melodies : List[Melody]
        List of Melody objects to analyze
    n_range : Tuple[int, int]
        Inclusive range of n-gram lengths to consider (min, max)
    phrase_gap : float
        Phrase-gap threshold in quarter-note units used by tokenization.
    parity : bool
        Tokenize as the FANTASTIC R code does (see ``FantasticTokenizer``).

    Returns
    -------
    Dict
        Corpus statistics; see :func:`corpus_stats_from_counts`
    """
    suppress_common_melody_warnings()

    processes = _determine_processes(njobs)
    args = [(melody, n_range, phrase_gap, parity) for melody in melodies]

    results: List[Dict[tuple, int]] = []
    if processes == 1 or len(args) < 2:
        results = [process_melody_ngrams(a) for a in args]
    else:
        try:
            with _get_mp_context().Pool(processes=processes) as pool:
                # imap keeps the corpus order, so the result does not depend on scheduling.
                for res in tqdm(
                    pool.imap(process_melody_ngrams, args, chunksize=16),
                    total=len(args),
                    desc="Computing n-grams",
                ):
                    results.append(res)
        except (OSError, RuntimeError, AttributeError):
            results = [
                process_melody_ngrams(a)
                for a in tqdm(args, total=len(args), desc="Computing n-grams (seq)")
            ]

    return corpus_stats_from_counts(
        results, n_range=n_range, phrase_gap=phrase_gap, parity=parity,
        n_melodies=len(melodies),
    )


def corpus_fingerprint(directory: Union[str, os.PathLike]) -> str:
    """SHA-256 over the names and contents of the MIDI files in ``directory``.

    Any added, removed, renamed or edited file changes it (#19).
    """
    # Name each file by its path inside the folder, not by where a link
    # points, so a corpus of links to files kept elsewhere works. An
    # unreadable file is fingerprinted by name only (loading skips it).
    directory = Path(directory)
    digest = hashlib.sha256()
    for path in natsorted(list_midi_files(directory, resolve=False)):
        path = Path(path)
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        except OSError:
            digest.update(b"unreadable")
    return digest.hexdigest()


def save_corpus_stats(stats: Dict, filename: str) -> None:
    """Save corpus statistics to a JSON file.

    Parameters
    ----------
    stats : Dict
        Corpus statistics from compute_corpus_ngrams
    filename : str
        Path to save JSON file
    """
    # Ensure filename has .json extension
    if not filename.endswith(".json"):
        filename = filename + ".json"

    # Ensure the directory exists
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file and rename it, so that another process
    # reading the same cache never sees a half-written file.
    fd, tmp = tempfile.mkstemp(
        prefix=Path(filename).name + ".", suffix=".tmp", dir=Path(filename).parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        os.replace(tmp, filename)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def validate_corpus_stats(
    stats: Dict,
    *,
    phrase_gap: Optional[float] = None,
    max_ngram_order: Optional[int] = None,
    parity: Optional[bool] = None,
) -> None:
    """Reject statistics incompatible with the current FANTASTIC vocabulary.

    Raw JSON loading remains available for inspection. Consumers must validate
    before matching numeric token codes, whose meanings changed in tokenizer
    versions 2 and 3, and the file layout changed in format version 2.
    When provided, settings must match the phrase gap and parity setting and
    be covered by n_range.
    """
    if stats is None:
        raise ValueError(
            "No FANTASTIC corpus statistics given: pass corpus_stats (see make_corpus_stats)"
        )
    reason = None
    if not isinstance(stats, dict) or stats.get("tokenizer_version") != FANTASTIC_TOKENIZER_VERSION:
        reason = f"tokenizer_version must be {FANTASTIC_TOKENIZER_VERSION}"
    elif stats.get("format_version") != CORPUS_STATS_FORMAT_VERSION:
        reason = f"format_version must be {CORPUS_STATS_FORMAT_VERSION}"
    else:
        gap = stats.get("phrase_gap")
        n_range = stats.get("n_range")
        size = stats.get("corpus_size")
        if not isinstance(gap, Real) or math.isnan(gap) or gap < 0:
            reason = "phrase_gap metadata is missing or invalid"
        elif phrase_gap is not None and gap != phrase_gap:
            reason = f"phrase_gap {gap} does not match requested {phrase_gap}"
        elif (not isinstance(n_range, (list, tuple)) or len(n_range) != 2
              or not all(isinstance(n, Integral) and not isinstance(n, bool) for n in n_range)
              or not 1 <= n_range[0] <= n_range[1]):
            reason = "n_range metadata is missing or invalid"
        elif max_ngram_order is not None and not (n_range[0] == 1 and n_range[1] >= max_ngram_order):
            reason = f"n_range {n_range} does not cover requested orders 1..{max_ngram_order}"
        elif not isinstance(stats.get("parity"), bool):
            reason = "parity metadata is missing or invalid"
        elif parity is not None and stats["parity"] != bool(parity):
            reason = f"parity {stats['parity']} does not match requested {bool(parity)}"
        elif not isinstance(size, Integral) or isinstance(size, bool) or size < 0:
            reason = "corpus_size is missing or invalid"
        elif not isinstance(stats.get("document_frequencies"), dict):
            reason = "document_frequencies is missing or invalid"
    if reason is not None:
        raise ValueError(
            f"Incompatible FANTASTIC corpus statistics: {reason}. "
            "Regenerate with make_corpus_stats using the current tokenizer and "
            "matching phrase_gap/n_range/parity; do not relabel old statistics."
        )


def load_corpus_stats(filename: str) -> Dict:
    """Load corpus statistics from a JSON file.

    Parameters
    ----------
    filename : str
        Path to JSON file. If no extension is provided, .json will be added.

    Returns
    -------
    Dict
        Raw corpus statistics dictionary, including legacy files for inspection.
        Compatibility is checked when statistics are used for feature computation.
    """
    # Ensure filename has .json extension
    if not filename.endswith(".json"):
        filename = filename + ".json"

    with open(filename, encoding="utf-8") as f:
        stats = json.load(f)

    return stats


def load_melody(idx: int, filename: str) -> Melody:
    """Load a single melody from a JSON file.

    Parameters
    ----------
    idx : int
        Index of melody to load
    filename : str
        Path to JSON file

    Returns
    -------
    Melody
        Loaded melody object
    """
    melody_data = read_midijson(filename)
    if idx >= len(melody_data):
        raise IndexError(
            f"Index {idx} is out of range for file with {len(melody_data)} melodies"
        )
    return Melody(melody_data[idx])


def load_midi_melody(midi_path: str) -> Melody:
    """Load a melody from a MIDI file.

    Parameters
    ----------
    midi_path : str
        Path to MIDI file

    Returns
    -------
    Melody or None
        Loaded melody object, or None if the file could not be loaded
    """
    suppress_common_melody_warnings()
    return load_midi(midi_path)


def _load_melody_index(args: Tuple[int, str]) -> Melody:
    """Helper to load a melody by index from a JSON file (for multiprocessing)."""
    idx, filename = args
    return load_melody(idx, filename)


def _determine_processes(njobs: Optional[int]) -> int:
    if njobs in (None, 0, -1):
        return os.cpu_count() or 1
    return max(1, int(njobs))


def _get_mp_context():
    try:
        return mp.get_context("fork")
    except ValueError:
        return mp.get_context()


def load_melodies_from_directory(
    directory: str, file_type: str = "json", njobs: Optional[int] = -1
) -> List[Melody]:
    """Load melodies from a directory containing either JSON or MIDI files.

    Parameters
    ----------
    directory : str
        Path to directory containing melody files
    file_type : str
        Type of files to load ("json" or "midi")

    Returns
    -------
    List[Melody]
        List of loaded melody objects
    """
    logger = logging.getLogger("melody_features")
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    if file_type == "json":
        # For JSON, we expect a single file containing multiple melodies
        json_files = list(directory.glob("*.json"))
        if not json_files:
            raise FileNotFoundError(f"No JSON files found in {directory}")
        if len(json_files) > 1:
            raise ValueError(
                f"Multiple JSON files found in {directory}. Please specify a single file."
            )

        melody_data = read_midijson(str(json_files[0]))
        num_melodies = len(melody_data)
        logger.info(f"Found {num_melodies} melodies in {json_files[0]}")

        indices = list(range(num_melodies))
        args = [(i, str(json_files[0])) for i in indices]
        melodies = []
        context = _get_mp_context()
        processes = _determine_processes(njobs)
        try:
            with context.Pool(processes=processes) as pool:
                for melody in tqdm(
                    pool.imap(_load_melody_index, args),
                    total=len(args),
                    desc="Loading melodies",
                ):
                    melodies.append(melody)
        except (OSError, RuntimeError, AttributeError):
            # Fallback to sequential loading
            for a in tqdm(args, total=len(args), desc="Loading melodies (seq)"):
                melodies.append(_load_melody_index(a))

    elif file_type == "midi":
        # For MIDI, we expect multiple files, each containing one melody
        midi_files = natsorted(list_midi_files(directory))
        if not midi_files:
            raise FileNotFoundError(f"No MIDI files found in {directory}")

        logger.info(f"Found {len(midi_files)} MIDI files")

        context = _get_mp_context()
        processes = _determine_processes(njobs)
        melodies = []
        try:
            with context.Pool(processes=processes) as pool:
                for melody in tqdm(
                    pool.imap(load_midi_melody, [str(p) for p in midi_files]),
                    total=len(midi_files),
                    desc="Loading MIDI files",
                ):
                    melodies.append(melody)
        except (OSError, RuntimeError, AttributeError):
            # Fallback to sequential loading
            for p in tqdm(midi_files, total=len(midi_files), desc="Loading MIDI files (seq)"):
                melodies.append(load_midi_melody(str(p)))
    else:
        raise ValueError("file_type must be either 'json' or 'midi'")

    return melodies


def make_corpus_stats(
    midi_dir: str,
    output_file: str,
    n_range: Tuple[int, int] = (1, 5),
    phrase_gap: float = 1.5,
    parity: bool = False,
) -> None:
    """Process a directory of MIDI files and save corpus statistics.

    Parameters
    ----------
    midi_dir : str
        Path to directory containing MIDI files
    output_file : str
        Path where to save the corpus statistics JSON file
    n_range : Tuple[int, int], optional
        Inclusive range of n-gram lengths (min, max), by default (1, 5)
    phrase_gap : float, optional
        Phrase-gap threshold in quarter-note units used by tokenization.
    parity : bool, optional
        Tokenize as the FANTASTIC R code does.

    The file records the corpus directory and a fingerprint of its files, so
    a cached file can be checked against the corpus before it is reused.
    """
    logger = logging.getLogger("melody_features")
    fingerprint = corpus_fingerprint(midi_dir)
    # Load melodies from MIDI files
    melodies = load_melodies_from_directory(midi_dir, file_type="midi")
    # Filter out None values
    melodies = [m for m in melodies if m is not None]
    if not melodies:
        raise ValueError(
            "No valid melodies could be processed from the directory. Check if the files are valid MIDI files."
        )
    logger.info(f"Processing {len(melodies)} valid melodies")

    # Compute corpus statistics
    corpus_stats = compute_corpus_ngrams(
        melodies, n_range=n_range, phrase_gap=phrase_gap, njobs=-1, parity=parity
    )
    corpus_stats["source"] = {
        "path": str(Path(midi_dir).resolve()),
        "fingerprint": fingerprint,
    }

    # Save to JSON
    save_corpus_stats(corpus_stats, output_file)

    # Load and verify
    loaded_stats = load_corpus_stats(output_file)
    logger.info("Corpus statistics saved and loaded successfully.")
    logger.info(f"Corpus size: {loaded_stats['corpus_size']} melodies")
    logger.info(f"N-gram lengths: {loaded_stats['n_range']}")


def make_corpus_stats_from_json(
    json_file: str,
    output_file: str,
    n_range: Tuple[int, int] = (1, 5),
    phrase_gap: float = 1.5,
    parity: bool = False,
) -> None:
    """Process a JSON file containing melody data and save corpus statistics.

    Parameters
    ----------
    json_file : str
        Path to JSON file containing melody data
    output_file : str
        Path where to save the corpus statistics JSON file
    n_range : Tuple[int, int], optional
        Inclusive range of n-gram lengths (min, max), by default (1, 5)
    phrase_gap : float, optional
        Phrase-gap threshold in quarter-note units used by tokenization.
    """
    logger = logging.getLogger("melody_features")
    # Load melody data from JSON
    logger.info(f"Loading melodies from JSON file: {json_file}")
    melody_data = read_midijson(json_file)

    if not melody_data:
        logger.error("No melody data found in JSON file")
        exit(1)

    logger.info(f"Found {len(melody_data)} melodies in JSON file")

    # Convert to Melody objects
    melodies = []
    for i, data in enumerate(tqdm(melody_data, desc="Converting to Melody objects")):
        try:
            melody = Melody(data)
            melodies.append(melody)
        except Exception as e:
            logger.warning(f"Error creating Melody object from entry {i}: {str(e)}")
            continue

    # Filter out None values
    melodies = [m for m in melodies if m is not None]
    if not melodies:
        raise ValueError("No valid melodies could be processed from the JSON file.")
    logger.info(f"Processing {len(melodies)} valid melodies")

    # Compute corpus statistics
    corpus_stats = compute_corpus_ngrams(
        melodies, n_range, phrase_gap=phrase_gap, parity=parity
    )

    # Save to JSON
    save_corpus_stats(corpus_stats, output_file)

    # Load and verify
    loaded_stats = load_corpus_stats(output_file)
    logger.info("Corpus statistics saved and loaded successfully.")
    logger.info(f"Corpus size: {loaded_stats['corpus_size']} melodies")
    logger.info(f"N-gram lengths: {loaded_stats['n_range']}")


def get_corpus_path(corpus_name: str) -> Path:
    """Get the path to a bundled corpus.

    Parameters
    ----------
    corpus_name : str
        Name of the corpus. Currently supports: 'essen', 'pearce_default_idyom'.
    Returns
    -------
    Path
        Path to the corpus directory

    Raises
    ------
    ValueError
        If the corpus name is not recognized
    FileNotFoundError
        If the corpus directory does not exist
    """
    corpus_paths = {"essen": essen_corpus, "pearce_default_idyom": pearce_default_idyom}

    if corpus_name not in corpus_paths:
        available = ", ".join(corpus_paths.keys())
        raise ValueError(
            f"Unknown corpus '{corpus_name}'. Available corpora: {available}"
        )

    corpus_path = corpus_paths[corpus_name]

    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_path}")

    return corpus_path


def get_corpus_files(corpus_name: str, max_files: int = None) -> List[Path]:
    """Get a list of MIDI files from a bundled corpus.

    Parameters
    ----------
    corpus_name : str
        Name of the corpus. Currently supports: 'essen', 'pearce_default_idyom'.
    max_files : int, optional
        Maximum number of files to return. If None, returns all files.

    Returns
    -------
    List[Path]
        List of MIDI file paths

    Raises
    ------
    ValueError
        If the corpus name is not recognized
    FileNotFoundError
        If the corpus directory does not exist
    """
    corpus_path = get_corpus_path(corpus_name)
    
    midi_files = list(corpus_path.glob("*.mid"))
    midi_files.extend(corpus_path.glob("*.midi"))
    
    # Sort files naturally
    midi_files = natsorted(midi_files)
    
    if max_files is not None:
        midi_files = midi_files[:max_files]
    
    return midi_files


def list_available_corpora() -> List[str]:
    """List all available bundled corpora.

    Returns
    -------
    List[str]
        List of available corpus names
    """
    return ["essen", "pearce_default_idyom"]
