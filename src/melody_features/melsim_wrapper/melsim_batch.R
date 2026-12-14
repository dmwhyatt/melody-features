# Batch runner for melsim, called from melsim.py.
#
# Usage: Rscript --vanilla melsim_batch.R <request.json> <response.json>
#
# All data (file paths, note lists, measure and transformation names) arrive
# in the request file. Nothing from the caller is ever pasted into R source,
# so any valid file name works, whatever characters it contains.
#
# Request:
#   {"melodies": [{"path": "..."} |
#                 {"name": "...", "onset": [...], "pitch": [...], "duration": [...]}],
#    "comparisons": [{"i1": 0, "i2": 1, "method": "...", "transformation": "..."}]}
#   i1 and i2 are 0-based indices into "melodies".
#
# Response: one entry per comparison, in request order:
#   {"status": "ok", "score": <finite number>, "error": null}
#   {"status": "undefined", "score": null, "error": "<why>"}   melsim gave NA/NaN/Inf
#   {"status": "failed", "score": null, "error": "<why>"}      the comparison could not run
# A failed melody or comparison never removes or shifts another entry.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
    stop("usage: melsim_batch.R <request.json> <response.json>")
}
request_path <- args[[1]]
response_path <- args[[2]]

request <- jsonlite::fromJSON(request_path, simplifyVector = FALSE)

suppressPackageStartupMessages({
    library(melsim)
    library(dplyr)
})

COMPOSITE_MEASURES <- c("opti3")

as_number_vector <- function(x) {
    as.numeric(unlist(lapply(x, function(v) if (is.null(v)) NA_real_ else v)))
}

load_melody <- function(spec) {
    if (!is.null(spec$path)) {
        path <- enc2native(spec$path)
        if (!file.exists(path)) {
            stop(sprintf("file not found: %s", spec$path))
        }
        mel_data <- melsim:::read_midi(path)
        # melsim 0.13 returns list(mel_data = <tibble>, mel_meta = ...);
        # earlier versions return the tibble with a `durations` column.
        if (!is.data.frame(mel_data) && is.list(mel_data) && !is.null(mel_data$mel_data)) {
            mel_data <- mel_data$mel_data
        }
        if ("durations" %in% names(mel_data) && !("duration" %in% names(mel_data))) {
            mel_data <- dplyr::rename(mel_data, duration = durations)
        }
        name <- basename(spec$path)
    } else {
        mel_data <- tibble::tibble(
            onset = as_number_vector(spec$onset),
            pitch = as_number_vector(spec$pitch),
            duration = as_number_vector(spec$duration)
        )
        name <- if (is.null(spec$name)) "melody" else spec$name
    }
    melody_factory$new(mel_data = mel_data, mel_meta = list(name = name))
}

n_melodies <- length(request$melodies)
melodies <- vector("list", n_melodies)
load_errors <- rep(NA_character_, n_melodies)
for (i in seq_len(n_melodies)) {
    loaded <- tryCatch(
        load_melody(request$melodies[[i]]),
        error = function(e) structure(conditionMessage(e), class = "load_error")
    )
    if (inherits(loaded, "load_error")) {
        load_errors[i] <- unclass(loaded)
    } else {
        # Single-bracket assignment keeps the slot even if the value were NULL.
        melodies[i] <- list(loaded)
    }
}

make_measure <- function(method, transformation) {
    if (method %in% COMPOSITE_MEASURES) {
        measure <- similarity_measures[[method]]
        if (is.null(measure)) stop(sprintf("unknown similarity measure: %s", method))
        return(measure)
    }
    sim_measure_factory$new(
        name = method,
        full_name = method,
        transformation = transformation,
        parameters = list(),
        sim_measure = method
    )
}

extract_score <- function(result, method) {
    data <- result$data
    if ("algorithm" %in% names(data)) {
        rows <- data[data$algorithm == method, ]
        if (nrow(rows) > 0) return(rows$sim[1])
    }
    data$sim[1]
}

entry <- function(status, score = NULL, error = NULL) {
    list(status = status, score = score, error = error)
}

compare <- function(comp) {
    i1 <- comp$i1 + 1
    i2 <- comp$i2 + 1
    for (i in c(i1, i2)) {
        if (!is.na(load_errors[i])) {
            return(entry("failed", error = sprintf("could not load melody %d: %s", i - 1, load_errors[i])))
        }
    }
    method <- comp$method
    transformation <- if (is.null(comp$transformation)) "pitch" else comp$transformation
    tryCatch({
        measure <- make_measure(method, transformation)
        result <- melsim(melodies[[i1]], melodies[[i2]], sim_measures = measure,
                         verbose = FALSE, with_progress = FALSE)
        score <- extract_score(result, method)
        if (length(score) == 1 && is.atomic(score) && is.na(score)) {
            entry("undefined", error = "melsim returned NA")
        } else if (!is.numeric(score) || length(score) != 1) {
            entry("failed", error = sprintf("melsim returned a non-numeric score: %s",
                                            paste(format(score), collapse = " ")))
        } else if (!is.finite(score)) {
            entry("undefined", error = sprintf("melsim returned %s", format(score)))
        } else {
            entry("ok", score = as.numeric(score))
        }
    }, error = function(e) entry("failed", error = conditionMessage(e)))
}

responses <- lapply(request$comparisons, compare)

jsonlite::write_json(
    responses, response_path,
    auto_unbox = TRUE, null = "null", na = "null", digits = NA
)
