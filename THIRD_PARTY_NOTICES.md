# Third-party components

melody-features is licensed under the MIT License (see [LICENSE](LICENSE)).
The parts below are not covered by that licence and keep their own terms.

## Code adapted from Partitura

- Location: `src/melody_features/algorithms/tonal_tension.py`,
  `src/melody_features/algorithms/pitch_spelling.py`
- Source: Partitura, <https://github.com/CPJKU/partitura>
- Copyright: 2022, Maarten Grachten, Carlos Cancino-Chacón, Silvan Peter,
  Emmanouil Karystinaios, Francesco Foscarin
- Licence: Apache License 2.0, see [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)
- Changes: both files have been modified. In particular, `tonal_tension.py`
  places a minor key's centre on its own tonic rather than on that of its
  relative major (the original behaviour is available with
  `partitura_parity=True`).

## Essen Folksong Collection (MIDI conversion)

- Location: `src/melody_features/corpora/essen_folksong_collection/`
- Source: Sebastian Eck, *Essen Folksong Database (Conversion &
  Tokenization)*, Kaggle dataset,
  <https://www.kaggle.com/datasets/sebastianeck/essen-folksong-database-conversion-and-tokenization>
- Original encodings: Helmut Schaffrath, *The Essen Folksong Collection in
  Kern Format* [computer database], D. Huron (ed.), Center for Computer
  Assisted Research in the Humanities, Menlo Park, CA, 1995.
- Licence: Creative Commons Attribution-ShareAlike 4.0 International, see
  [LICENSES/CC-BY-SA-4.0.txt](LICENSES/CC-BY-SA-4.0.txt). If you redistribute
  or adapt these files, or works derived from them, you must keep this
  attribution and share them under the same licence.

## Pearce (2018) reference corpus

- Location: `src/melody_features/corpora/pearce_default_idyom/`
- Source: Marcus Pearce; the 903 Western traditional melodies used for IDyOM
  pretraining (Pearce, 2018).
- Licence: pending confirmation from the author. Please contact the
  maintainers before redistributing these files separately from this
  package.
