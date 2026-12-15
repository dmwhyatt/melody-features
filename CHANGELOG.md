# Changelog

All notable changes to melody-features are recorded here. Earlier versions are
described in the [GitHub release notes](https://github.com/dmwhyatt/melody-features/releases).

## [Unreleased]

### Fixed

- Tempo changes read from MIDI files have their times in seconds. They were
  converted from ticks a second time, so every change after the start landed
  within the first few milliseconds (#11).
- Minor key signatures report their own number of sharps or flats (A minor
  0, C minor −3), which tonal tension reads (#13).
- `proportion_of_time_in_first_meter` is read from imported files; it was
  always 0 because the importer stored it as `metric_stability` (#14). Data
  saved with the old name is still read.
- `Melody.from_notes(..., time_signature="6/8")` sets the meter (#15).
- A tempo passed to `Melody(midi_data, tempo=...)` that differs from the
  stored one replaces the tempo map and is kept in `midi_data`, so batch
  processing no longer reverts it (#30).
- Directory discovery finds `.MID`, `.MIDI` and other mixed-case
  extensions (#33).
- MIDI import (#37): drum tracks are skipped; with several pitched tracks
  the first is used and a warning names it; `load_midi`/`import_midi` take
  `track=` (index or name). Notes are ordered by onset. Overlaps of up to a
  1/32 note (`max_legato_overlap`, in quarter notes) are trimmed instead of
  making the file count as polyphonic; larger overlaps and notes that start
  together are still rejected. `Melody` applies the same sorting and
  trimming to notes given as a dict, JSON or `Melody.from_notes`, using
  the import's `max_legato_overlap` when there was one, so every input path
  gives features the same notes.
- IDyOM is given the melody's own notes (the selected track, sorted and
  trimmed), written with its tempo map, time signature and key signature,
  not a copy of the source MIDI file (#37).
- Tempo changes at the same time: the last one in the file applies, not the
  fastest. A `track=` that is not an int or a name raises
  `TrackSelectionError`. A stored time signature that cannot be read falls
  back to 4/4 with a warning, as before 1.4.0.
- `Melody.from_notes` rejects pitches outside 0–127, durations that are not
  positive, onsets before 0 or out of order, non-positive tempi, tempo
  changes at negative or non-finite times and malformed time signatures
  (#37).
- The default tempo is 120 BPM everywhere; `Melody` used 100 (#38).

### Added

- `Melody.beat_starts` and `Melody.beat_ends`: note positions in quarter
  notes, following the tempo map (#36). Features do not use them yet.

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
