# Changelog

All notable changes to melody-features are recorded here. Earlier versions are
described in the [GitHub release notes](https://github.com/dmwhyatt/melody-features/releases).

## [1.4.0] - 2026-12-16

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
- IDyOM scores are joined to melodies by `melody_num`, which every input is
  given once when it is read. A list of paths in an order other than sorted,
  or a skipped (e.g. polyphonic or unreadable) file in a directory, gave
  later melodies another melody's IDyOM score (#12). IDyOM is now run only
  on the melodies the feature pipeline analyses, and also for JSON input,
  which used to get no IDyOM columns; pass `skip_idyom=True` to leave them
  out.
- Melodies with the same `melody_id` keep separate rows and numbers; the
  second one used to take over the first one's `melody_num` (#22). With
  `one_row_per_input=True`, a melody without an ID is named by its position
  among all inputs, so a skipped and a kept melody cannot share a name. A
  JSON melody without an `ID` is analysed under its `melody_N` name instead
  of failing.
- Inferring a key for IDyOM (`key_estimation="always_infer"`, or
  `"infer_if_necessary"` for a file without a key signature) no longer moves
  later notes: the time of a removed key signature is kept (#16).
- If the worker pool fails, only melodies that have not finished are
  processed again, so no row is duplicated (#17). A melody that raises in a
  worker is logged and skipped without stopping the pool.
- A one-note or empty melody no longer stops the whole batch (#21, #39).
  Its numeric interpolation-contour features are NaN and its contour class
  label and global direction are None (fewer than two notes); other
  features are computed as for any melody. A bad `n_jobs` is reported
  before any melody is loaded.
- Feature collectors pass `phrase_gap`, `max_ngram_order` and
  `corpus_stats` to features that take a `Melody`, so
  `get_fantastic_features` includes `get_mtype_features` and the corpus
  features it used to drop (#18).
- `to_long_format(..., metadata=...)` accepts a metadata table without a
  `family` column (#29).
- Quarter-note timing features follow the tempo map (#36): the rhythmic
  value, duration, run-length and offset features, `durdist1`/`durdist2`,
  `npvi`, the duration-transition features, the MUST duration tokens
  (`ddist*`), the complete-rest features, the beat histogram,
  `note_density_per_quarter_note` (and its variability) and `syncopicity`.
  They used the first tempo for the whole file. Functions that take
  `starts, ends, tempo` accept `tempo_changes=`; the pipeline passes it.
  Durations measured through a tempo change are rounded to 1e-9 quarter
  notes, so notes of equal length still count as equal. Tempo changes at the
  same time keep the last one.
- `mean_tempo` and `tempo_variability` weight each tempo by how long it is in
  force between the first onset and the last offset. A tempo change after the
  last note gave impossible means, e.g. 660 BPM from 120 and 60 BPM (#27).
- `syncopation` follows Longuet-Higgins and Lee: a note followed, before the
  next onset, by a rest or its own continuation on a stronger metrical
  position. The weights were reversed, and the position checked was the next
  note's onset rather than the rest (#28). Notes off the 32nd-note grid
  (triplets, unquantised timing) have no metrical level and are not counted.
- Complete-rest features no longer add a quarter-note rest after the last
  note. The passage runs to the file's stored length, which includes any
  trailing silence (as jSymbolic measures it), or to the last offset for
  melodies built in memory (#38). Rests are read from the note spans instead
  of a per-tick mask (#41).
- `syncopicity` no longer counts the last note as syncopated regardless of
  its length (#38).
- The beat histogram's autocorrelation is computed exactly, so tied bins are
  exactly equal and the strongest-pulse features pick the lowest tied BPM on
  every platform, as jSymbolic does; floating-point noise used to pick
  different bins on different machines (e.g. 40 or 60 BPM), and turned
  "no second pulse" into strength ratios around 10^14. A one-note melody's
  beat-histogram features are 0.
- `ivdirdist1` keeps descending (negative) and balanced (zero) biases; it
  used to drop every bias that was not positive (#20).
- Histogram labels show as many decimals as needed to keep narrow bins
  apart, so close values are no longer merged and counts always add up to
  the number of observations (`ioi_histogram`, `duration_histogram`,
  `tonalness_histogram`) (#25).
- Scalar-passage features count a step only between adjacent scale degrees
  in the same register: 60 → 74 is a leap, not a step. B → C across the
  octave is still a step. Both longest-passage functions give 0 when there
  is no step at all (#26).
- The five `narmour_*` features are the mean over every three-note group;
  they used to describe only the last three notes. They are labelled MIDI
  Toolbox features, not IDyOM ones (#38).
- `mobility` keeps one value per note (NaN where undefined, as in MIDI
  Toolbox) instead of returning an empty list, and `mean_mobility`,
  `mobility_std`, `mean_tessitura` and `tessitura_std` summarise the finite
  values. A melody that opened with a repeated pitch used to get NaN or
  infinity (36% of Essen melodies) (#38).
- Key-finding weights pitch classes by duration (Krumhansl–Schmuckler, MIDI
  Toolbox `kkkey`) instead of counting notes, and spells keys with flats
  where that is usual (`Bb major`, not `A# major`). This affects `key`,
  `mode`, `referent`, `inscale`, `tonalness`, `tonal_clarity`,
  `tonal_spike`, `tonalness_histogram`, the scalar-passage features, tonal
  tension and the key written for IDyOM (#38), and the key profile in
  `temperley_likelihood` and the key correlations in `tonal_entropy` (#56):
  both take an optional `durations` argument, which `get_all_features`
  passes, so their key agrees with `mode`. Called with pitches only, they
  still count notes. A melody
  whose pitch classes are all equally weighted (e.g. a chromatic run) scores
  0 for every key instead of making the tonality features fail, and an
  unknown `key_estimation` raises a ValueError.
- `temperley_likelihood` is deterministic: the central pitch is integrated
  over its prior instead of drawn at random. It still returns a probability;
  `log=True` returns the natural log-likelihood instead, which long melodies
  need because their probability underflows to 0 (#38). It covers the
  whole MIDI range: pitches 120–127 raised an IndexError, and a pitch outside
  0–127 or not a whole number now raises a ValueError.
- Tonal tension reads a melody's own key signature (with the minor-key
  fifths from #13) instead of reading the MIDI file again, so melodies built
  in memory with a key signature use it too.
- Tonality features of an empty melody no longer raise.
- Tensile strain (`mean_tensile_strain`, `std_tensile_strain`,
  `tonal_tension`) measures a minor melody against its own key: the key
  centre was built on the tonic of the relative major, so A minor was
  measured against C minor (#53). The code came from Partitura 1.6.0, which
  has the same bug. `partitura_parity=True` reproduces Partitura's values
  (see "Reproducing Partitura's tonal tension" in the usage guide). Major
  keys, cloud diameter and cloud momentum are unchanged.
- FANTASTIC m-types (#10, #40): interval classes keep their direction and
  group major and minor variants, as in the technical report, and n-grams
  never cross a phrase boundary (Peter Harrison's PR #10). Each m-type pairs
  an interval with the ratio of the durations of the two notes it joins; a
  note's duration runs to the next onset, so a rest extends the note before
  it. The m-type and corpus features change for every melody.
- The m-type statistics are computed per n-gram order and then averaged, as
  the technical report defines them; entropy is normalised by `log2(N)`
  (#23, #24).
- Corpus statistics store each n-gram's total count and `sum(tf log2 tf)`, so
  the global weights are exact; an n-gram missing from the corpus has a
  global weight of 1 (#19). The corpus features count corpus melodies that
  contain at least one n-gram.
- Interpolation contour of 3- and 4-note melodies no longer raises (#44).
  Its global direction is the sign of last pitch minus first pitch, which is
  what the sum of gradients is up to rounding, so it no longer flips between
  platforms.
- `get_interpolation_contour_features` and `get_step_contour_features`
  default to `method="fantastic"` instead of `"amads"`, so their values
  change; pass `method="amads"` for the 1.3 statistics. The
  `InterpolationContour` and `StepContour` classes still default to amads.
- Interpolation contour (FANTASTIC method): every turning point counts. The
  R code ignored a melody's only turning point and any peak or trough whose
  two neighbours share a pitch, so an arch such as 60 62 64 62 60 came out
  flat, and never tested the second or second-to-last note, which now count
  when they are strict local extrema. Each gradient is weighted by the exact duration of its segment,
  instead of sampling 10 times a second and rounding, which made the
  features depend on tempo and dropped segments under 0.05 seconds.
  `gradient_std` is the duration-weighted standard deviation.
- `pitch_entropy`, `interval_entropy` and `duration_entropy` are divided by
  log2 of the number of notes (intervals), the largest entropy they can
  have, so they run from 0 to 1 for a melody of any length. They were in
  bits. FANTASTIC's fixed divisors (log2 of 24, 23 and 24) are used only
  with `fantastic_parity=True`.
- `half_duration_transitions` counts a note half or twice as long as the
  one before, and `dotted_duration_transitions` one a third or three times
  as long. Both used to count any ratio that rounds to 2 or 3, so a dotted
  note followed by its plain value (1.5) was a "half" transition. Ratios are
  compared up to rounding error, also for `equal_duration_transitions`.
- `tonal_spike` is the largest key correlation divided by the sum of the
  positive correlations, as in FANTASTIC; it divided by the sum of all of
  them.
- The Huron contour compares the first and last notes with the unweighted
  mean of the notes in between. The polynomial contour selects powers by
  stepwise BIC in both directions, as FANTASTIC does, and a melody on one
  pitch gives zeros. The step contour reads durations from the tempo map.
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

### Added

- `Melody.beat_starts` and `Melody.beat_ends`: note positions in quarter
  notes, following the tempo map (#36).
- `get_all_features(n_jobs=...)`: number of worker processes (default: one
  per core). With one worker, or one melody, no pool is started. The global
  multiprocessing start method is no longer changed (#41).
- Output options for 1.4.0, off by default; each becomes the default in
  2.0.0, and a `FutureWarning` is raised when the old default changed the
  result (#39):
  - `nan_for_undefined=True`: values a melody has no result for are NaN
    instead of 0.0, None or the feature's own sentinel: -1 for `referent`;
    -1.0 for `proportion_inscale`, `melodic_embellishment`,
    `melodic_large_intervals`, `variable_melodic_intervals`,
    `direction_of_melodic_motion` and the interval-proportion helpers; 5.0
    for `compltrans` and the `complebm` features. Called on their own,
    these features still return the sentinel (an `int`/`float` that
    `melody_features.feature_utils.is_undefined` recognises).
  - `one_row_per_input=True`: one row per input, in the order given (a
    directory is naturally sorted), with a `status` column (`ok`,
    `skipped_polyphonic`, `skipped_not_midi`, `load_failed`,
    `extraction_failed`).
  - `return_empty_dataframe=True`: an empty DataFrame instead of None when
    nothing can be analysed.
  - `scalars_only=True`: leave out dict, list and array columns.
- `anacrusis` (the pickup length in quarter notes, default 0) for
  `Melody.from_notes`, `load_midi` and `import_midi`, and
  `Melody.anacrusis`. `syncopicity` measures metrical positions from the
  first downbeat, so a melody with a pickup is no longer read as shifted
  by it. MIDI files do not record an anacrusis, so the default keeps the
  1.3.4 results (#38).
- `fantastic_parity=True` in `get_all_features` and the FANTASTIC feature
  functions reproduces FANTASTIC 1.0's R code, quirks included: phrases of 3
  to 23 notes only, summary features averaged over phrases, and the R code's
  lexical statistics. Checked against the R code on 29 reference
  melodies (`tests/fantastic_reference`). By default the documented
  definitions are used over the whole melody, and none of the R code's bugs
  is copied. The R code's known bugs that parity reproduces (e.g.
  `modal_interval` and `modal_duration` are table positions, not values)
  are listed in the usage guide. `get_fantastic_features` applies the
  phrase-averaged contour features too, as `get_all_features` does.
- Corpus statistics accept a relative or symlinked corpus directory, and the
  cache file is written through a unique temporary file that is removed if
  writing fails. Phrases cut from a melody keep its tempo map.
- `phrase_gap` is now measured in quarter notes, following the tempo map, as
  the documentation always said. Before 1.4.0 the onsets were compared in
  seconds, so at 120 BPM the default of 1.5 meant 3 quarter notes. With the
  default, an inter-onset interval longer than a dotted quarter now starts a
  phrase; pass a larger `phrase_gap` to keep long notes inside phrases.
  Corpus statistics record the gap and must be regenerated.
- Corpus features `df_mean_entropy`, `df_mean_productivity`,
  `df_simpsons_d`, `df_yules_k`, `df_sichels_s`, `df_honores_h`,
  `tfidf_mean_entropy`, `tfidf_yules_k` and `tfidf_simpsons_d`, completing
  FANTASTIC's 20 m-type corpus features.
- `get_feature_metadata()` has four new columns (#38, #39, #42):
  `sd_convention` says whether each standard deviation is the sample SD
  (n − 1) or the population SD (n); `same_quantity_as` links columns that
  measure the same quantity under two toolboxes' definitions (e.g.
  `p1_entropy` and `pitch_entropy`), which differ in units, normalisation
  or binning and so are not duplicates; `fidelity` ("matches reference",
  "known deviation" or "unvalidated") and `fidelity_reference` say how
  each feature compares with the toolbox it reimplements, taken from the
  reference tests, which fail if the table drifts from them. The feature
  catalogue shows the fidelity too.
- Output columns are the union of the features any melody returned, so a
  melody that fails no longer decides the columns, and the first melody is
  no longer computed twice (#21, #41).
- `melody_features.__version__`, read from the installed package's
  metadata.

### Changed

- Corpus statistics are in format 2. Cached statistics in an older format,
  or built from a corpus whose files have changed (by name or content), are
  rebuilt rather than reused; precomputed statistics files must be rebuilt
  with `make_corpus_stats` (D17). Cache files are written atomically.

- `key_estimation` defaults to `"always_infer"` instead of
  `"infer_if_necessary"`: MIDI key signatures are often placeholders (every
  bundled Essen file says major, while 19% are minor by the key finder), so
  `key`, `mode` and the features that depend on them now come from the notes
  unless another strategy is chosen.
- Key correlations and tonal-tension ribbons are computed once per melody
  and reused by every feature that needs them (#41).
- `compltrans` documents that it is not transposition-invariant and how to
  transpose to C first (#38).
- Python 3.10 or later is now required; 3.9 reached end of life in
  October 2025. CI now tests Python 3.10–3.13 on Linux and 3.12 on macOS.
- Runtime dependencies are only what the package imports. Jupyter,
  Matplotlib, pytest, pytest-cov, pytest-env, setuptools and PyYAML are no
  longer installed with it: the test and lint tools are in the `[dev]` extra
  and the notebooks' tools in `[notebooks]` (#42). IDyOM's and melsim's
  dependencies are unchanged.
- Importing melody_features no longer changes the process's warning filters
  or emits warnings. The batch functions (`get_all_features`, `load_midi`
  and the corpus helpers) still silence pretty_midi's and pkg_resources'
  noise, but only while they run (#42). The pre-1.4.0 module paths (for
  example `melody_features.narmour`) still work and now warn when a name is
  read from them, rather than all at once on import. Before Python 3.14 the
  scoped filters are not thread-safe (a limitation of
  `warnings.catch_warnings`); this affects only which warnings are shown.
- Licensing follows the usual layout: `LICENSE` (MIT) covers the package,
  and `THIRD_PARTY_NOTICES.md` gives the source, copyright holder and licence
  of each bundled part that keeps its own terms (the code adapted from
  Partitura, Apache-2.0; the Essen files, CC BY-SA 4.0; the Pearce (2018)
  corpus, licence pending), with the licence texts in `LICENSES/`. All of
  them are installed with the package, whose licence is declared as
  `MIT AND Apache-2.0 AND CC-BY-SA-4.0`.
- The jSymbolic citation is McKay, Cumming & Fujinaga (2018), for jSymbolic 2.2.
- Removed files left over from the Quarto feature table
  (`_quarto.yml`, `docs/quarto_table_build.py` and its no-op workflow); the
  Sphinx feature catalogue replaces them.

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
  IDyOM end to end in the repository's Docker image on changes to the IDyOM
  code (#42).
- CI runs ruff (pyflakes rules) over the package and tests; unused imports
  and two unused variables were removed, and a missing type-checking import
  in the IDyOM runner was added.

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
