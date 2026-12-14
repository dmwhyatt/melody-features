# Changelog

All notable changes to melody-features are recorded here. Earlier versions are
described in the [GitHub release notes](https://github.com/dmwhyatt/melody-features/releases).

## [Unreleased]

### Changed

- Python 3.10 or later is now required; 3.9 reached end of life in
  October 2025. CI now tests Python 3.10–3.13 on Linux and 3.12 on macOS.

### Fixed

- melsim: every call now goes through one fixed R script
  (`melsim_wrapper/melsim_batch.R`) that reads file paths, note lists and
  measure names from a JSON file, so any UTF-8 file name works, including
  ones with quotes, backslashes, newlines or non-ASCII characters (#32). A
  file name that is not valid UTF-8 raises a ValueError. The R packages now
  include jsonlite, and `install_dependencies()` raises if a package is
  still missing afterwards.
- melsim: a missing or unreadable file, an unknown measure or an undefined
  score in a batch no longer discards the other scores. Each comparison gets
  its own result in order; failed ones are left out of the result dict and
  logged with R's reason. Scores are checked on the way back and keep full
  precision (the batch path previously rounded to 4 decimal places) (#31).
- melsim: a single comparison raises `RuntimeError` with R's reason when it
  cannot run, and returns NaN with a warning when melsim gives no score.
- melsim: works with melsim 0.13, whose `read_midi` returns a list.
- melsim: temporary R files are written to a private temporary directory,
  not into the installed package.

### Testing

- A stored baseline of every feature value from 1.3.4, for a fixed sample of
  60 Essen melodies and a set of purpose-built MIDI test files. Any change to
  a feature value now fails the tests until the baseline is deliberately
  updated, and `tests/baseline/baseline.py report` lists what changed.
- Each reproducible open bug is a test that is expected to fail
  (`tests/test_known_issues.py`), so fixes are detected as they land.
- The jSymbolic, MUST and MIDI Toolbox reference tests now fail on an
  unexpected NaN, a missing reference value, or any deviation not listed
  explicitly, instead of accepting a 95% pass rate (#34). This exposed one
  further deviation: `Minor_Major_Melodic_Third_Ratio` is NaN for
  `brabant1.mid` where jSymbolic gives 0.
- Property-based tests with Hypothesis and hand-worked examples (#35).
- Warnings are no longer suppressed globally in the test configuration, and
  pull requests now build the documentation.
- CI runs the melsim tests against real R and melsim (pinned), and runs
  IDyOM end to end in the repository's Docker image weekly and on changes to
  the IDyOM code (#42).

## [1.3.4] - 2026-11-18

This release packages the code used to extract features for the accompanying
paper. Its source tree is identical to commit `7850776` on the
`complexity-optimization` branch.

### Feature values

With IDyOM skipped, `get_all_features` returns identical values to 1.3.3: all
280 columns matched on 60 randomly sampled Essen melodies. The only change that
can alter a feature value is the IDyOM fix below.

### Fixed

- IDyOM information-content results are now matched to melodies by name rather
  than by position. Previously, files with unpadded numeric names (`m_1`, `m_2`,
  `m_10`) were read back in a different order from the one in which they were
  submitted, so IDyOM values could be assigned to the wrong melody
  ([#9](https://github.com/dmwhyatt/melody-features/pull/9)).
- `get_corpus_files` is now exported from the package root, so the documented
  `mf.get_corpus_files(...)` call works. It was previously importable only from
  `melody_features.corpus`.
- `install_idyom.sh` is now included in the wheel and sdist, so
  `melody_features.idyom.interface.install_idyom()` works after `pip install`
  ([#42](https://github.com/dmwhyatt/melody-features/issues/42)).

### Changed

- Faster complexity, MUST and m-type tokenization code, and more responsive
  progress reporting during parallel extraction. Results are collected
  as they finish and re-sorted by `melody_num`.
- `get_all_features` is annotated and documented as returning `None` when no
  valid melodies can be loaded, which it already did in 1.3.3. It returns an
  empty `DataFrame` when melodies load but no features can be extracted.

### Added

- A Sphinx documentation site with an interactive feature catalogue, API
  reference, and pages on IDyOM setup, configuration, key estimation, contours,
  corpora and melsim ([#8](https://github.com/dmwhyatt/melody-features/pull/8)).
- `CITATION.cff` and this changelog.
- A GitHub Actions workflow that publishes to PyPI when a GitHub release is
  published.

### Documentation

- Citations for Müllensiefen & Frieler / SIMILE use 2006 throughout.
- Expanded docstrings for `Config`, `FantasticConfig` and `IDyOMConfig`.

[1.3.4]: https://github.com/dmwhyatt/melody-features/compare/v1.3.3...v1.3.4
