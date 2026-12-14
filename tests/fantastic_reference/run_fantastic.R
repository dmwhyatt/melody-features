# Run FANTASTIC 1.0 (Müllensiefen, 2009) on the reference MCSV files.
#
# Usage: Rscript run_fantastic.R FANTASTIC_DIR MCSV_DIR OUTPUT_DIR
#
# FANTASTIC_DIR holds Fantastic.R and the files it sources. The FANTASTIC
# source is not redistributed here. Writes, to OUTPUT_DIR:
#   fantastic_phrase_summary.csv  summary.phr.features for every analysed phrase
#   fantastic_mtype.csv           m-type statistics per melody
#   fantastic_mtype_corpus.csv    m-type corpus features, corpus = the same files
args <- commandArgs(trailingOnly = TRUE)
fantastic.dir <- normalizePath(args[1])
mcsv.dir <- normalizePath(args[2])
out.dir <- normalizePath(args[3], mustWork = FALSE)
dir.create(out.dir, showWarnings = FALSE, recursive = TRUE)

setwd(fantastic.dir)
suppressMessages(source("Fantastic.R"))
suppressMessages(source("M-Type_Corpus_Features.R"))
sink(tempfile())  # FANTASTIC prints progress and stepAIC traces

files <- sort(list.files(mcsv.dir, pattern = "\\.csv$", full.names = TRUE))

# Summary features, phrase by phrase, exactly as compute.features selects them
# (phrases of more than 2 and fewer than 24 notes).
phrase.rows <- NULL
for (f in files) {
  id <- sub("\\.csv$", "", basename(f))
  phrases <- make.phrases.from.melody(f, id)
  for (j in seq_len(length(phrases) - 1)) {
    phr <- phrases[[j + 1]]
    n <- length(phr[, "pitch"])
    if (n <= phr.length.limits[1] | n >= phr.length.limits[2]) next
    # stepAIC stops with an error when a polynomial fits exactly (AIC is
    # -Inf); such phrases are kept with the polynomial coefficients missing.
    feats <- tryCatch(summary.phr.features(phr), error = function(e) {
      f <- summary.phr.features(phr, poly.contour = FALSE)
      data.frame(f, poly.coeff1 = NA, poly.coeff2 = NA, poly.coeff3 = NA)
    })
    feats[] <- lapply(feats, function(x) if (is.factor(x)) as.character(x) else x)
    phrase.rows <- rbind(phrase.rows, data.frame(file.id = id, phrase = j, feats))
  }
}

# M-type statistics of each melody (n.grams.from.melody.main applies the
# same phrase limits and counts n-grams within phrases).
mtype.rows <- NULL
for (f in files) {
  id <- sub("\\.csv$", "", basename(f))
  tab <- n.grams.from.melody.main(f)
  if (any(is.na(tab))) next
  mtype.rows <- rbind(mtype.rows, data.frame(file.id = id, compute.features.from.ngram.table.main(tab)))
}

# Corpus features with the reference melodies as their own corpus. This
# follows compute.m.type.corpus.based.features, which stops at the first
# melody with no analysable phrase; such melodies are left out here.
corp.ngrams.tab <- n.grams.across.melodies(melody.filenames = files)
corp.ngrams.tab.full <- corp.ngrams.tab
corp.ngrams.tab$count <- 1
corpus.rows <- NULL
for (f in files) {
  id <- sub("\\.csv$", "", basename(f))
  if (any(is.na(n.grams.from.melody.main(f)))) next
  res <- compute.stat.ngram.feat.from.melody(corp.ngrams.tab, corp.ngrams.tab.full, f)
  corpus.rows <- rbind(corpus.rows, data.frame(file.id = id, res))
}
corpus.tab <- corpus.rows
sink()

utils::write.csv(phrase.rows, file.path(out.dir, "fantastic_phrase_summary.csv"), row.names = FALSE)
utils::write.csv(mtype.rows, file.path(out.dir, "fantastic_mtype.csv"), row.names = FALSE)
utils::write.csv(corpus.tab, file.path(out.dir, "fantastic_mtype_corpus.csv"), row.names = FALSE)
cat(R.version.string, "\n")
