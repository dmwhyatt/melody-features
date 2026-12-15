# FANTASTIC reference run

Output of FANTASTIC 1.0 (Müllensiefen, 2009), the R code, on 29 reference
melodies: 24 Essen melodies sampled with a fixed seed and 5 test fixtures.
`tests/test_fantastic_reference.py` checks `fantastic_parity=True` against it.

- `mcsv/`: the melodies as MCSV, the input FANTASTIC reads, written by
  `make_mcsv.py`. The `temperley` column marks phrase ends from
  melody-features' own segmentation (gaps over 1.5 quarter notes), so that
  both programs analyse the same phrases.
- `r_output/`: written by `run_fantastic.R` with R 4.3.3 and MASS:
  - `fantastic_phrase_summary.csv`: summary features of every phrase of 3 to
    23 notes;
  - `fantastic_mtype.csv`: m-type statistics of each melody;
  - `fantastic_mtype_corpus.csv`: m-type corpus features, with the reference
    melodies as the corpus.

Melodies with no phrase of 3 to 23 notes have no m-type or corpus rows
(FANTASTIC stops on them). Where `stepAIC` fails because a polynomial fits a
phrase exactly, the polynomial coefficients are `NA`.

To regenerate (the FANTASTIC source is not redistributed here):

    python tests/fantastic_reference/make_mcsv.py tests/fantastic_reference/mcsv
    Rscript tests/fantastic_reference/run_fantastic.R /path/to/FANTASTIC \
        tests/fantastic_reference/mcsv tests/fantastic_reference/r_output
