# Changelog

All notable changes to melody-features are recorded here. Earlier versions are
described in the [GitHub release notes](https://github.com/dmwhyatt/melody-features/releases).

## [Unreleased]

### Fixed

- Tempo changes read from MIDI files now have their times in seconds. They
  were converted from ticks a second time, so every change after the start
  landed within the first few milliseconds (#11).
- Features measured in quarter notes now follow the tempo map instead of
  the first tempo: rhythmic values, `durdist1`/`durdist2`, `npvi`, the MUST
  duration features (`ddist*`, `d*_entropy`), step contour,
  `note_density_per_quarter_note`, `syncopicity`, `complebm` rhythm terms,
  the jSymbolic rest and beat-histogram features, and the MIDI written for
  IDyOM from `Melody` objects. Files without tempo changes give the same
  values as before (#36).
- In a MIDI file with several tracks, drum tracks are skipped and the pitched
  track with the highest mean pitch is analysed, with a warning naming it.
  Previously the first track with notes was used, even a bass line or drums.
  `load_midi` and `import_midi` take a `track` argument (index or name) to
  choose another (#37).
- IDyOM scores are joined to the right melody. IDyOM now runs on exactly the
  melodies the feature pipeline keeps, in the same order, so reordered
  input lists, skipped files and duplicate file names no longer shift
  scores between rows (#12).
- `mean_tempo` ignores tempo changes after the last note, which could give a
  mean outside the tempi present (660 BPM from 120 and 60) once #11 was
  fixed (#27).

### Changed

- Python 3.10 or later is now required; 3.9 reached end of life in
  October 2025. CI now tests Python 3.10–3.13 on Linux and 3.12 on macOS.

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
