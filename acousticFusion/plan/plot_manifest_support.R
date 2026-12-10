# Render already counted manifest inventory. No sound or model data are used.
# Rscript plot_manifest_support.R AUDIT.json OUTPUT.pdf
suppressPackageStartupMessages(library(grid))
arguments <- commandArgs(trailingOnly = TRUE)
stopifnot(length(arguments) == 2L)
audit <- jsonlite::fromJSON(arguments[[1]], simplifyVector = FALSE)
dates <- as.Date(names(audit$daily))
blocks <- vapply(audit$daily, function(x) as.integer(x$strict_blocks), integer(1))
parts <- audit$case_study_on_fixed_dates_before_audio_qc
split_for <- function(day) {
  for (part in names(parts)) {
    if (day %in% unlist(parts[[part]]$fixed_utc_days)) return(part)
  }
  "unused"
}
split <- vapply(names(audit$daily), split_for, character(1))
colors <- c(train = "#316C8B", validation = "#AA5B10", test = "#187C72", unused = "#828C93")
ink <- "#19313E"
muted <- "#4B626C"
rule <- "#D8E0E3"
label <- function(text, x, y, size, color = ink, align = "left", bold = FALSE) {
  grid.text(text, x = x, y = y, just = c(align, "centre"),
            gp = gpar(fontfamily = "sans", fontsize = size, col = color,
                      fontface = if (bold) "bold" else "plain"))
}
line <- function(x1, y1, x2, y2, color = rule, width = 1) {
  grid.lines(c(x1, x2), c(y1, y2), gp = gpar(col = color, lwd = width))
}
cairo_pdf(arguments[[2]], width = 8.4, height = 6.1, family = "sans")
grid.newpage()
label("Sampling support in the PORTIA release", .065, .94, 21, bold = TRUE)
label(sprintf("%s eligible blocks across %d dates    |    %s held-out target clips",
              format(sum(blocks), big.mark = ","), sum(blocks > 0),
              format(parts$test$unique_target_ids, big.mark = ",")), .065, .885, 11, muted)
line(.065, .846, .96, .846)
label("Ten-minute blocks with four earlier clips and at least two later clips", .065, .80, 12, bold = TRUE)
left <- .103
right <- .947
bottom <- .505
top <- .72
x <- function(day) left + as.numeric(as.Date(day) - min(dates)) / as.numeric(max(dates) - min(dates)) * (right - left)
y <- function(value) bottom + value / 100 * (top - bottom)
for (tick in c(0, 50, 100)) {
  line(left - .012, y(tick), right + .012, y(tick))
  label(as.character(tick), left - .020, y(tick), 8.3, muted, "right")
}
for (i in seq_along(dates)) {
  at <- x(dates[i])
  if (blocks[i] > 0) {
    grid.rect(at, bottom, width = .0175, height = y(blocks[i]) - bottom,
              just = c("centre", "bottom"), gp = gpar(fill = colors[split[i]], col = NA))
  } else {
    grid.circle(at, bottom, r = unit(.85, "mm"),
                gp = gpar(col = colors["unused"], fill = "white", lwd = 1.3))
  }
}
tick_dates <- c("2025-05-16", "2025-05-23", "2025-05-30", "2025-06-06", "2025-06-12")
tick_labels <- c("May 16", "May 23", "May 30", "Jun 6", "Jun 12")
for (i in seq_along(tick_dates)) label(tick_labels[i], x(tick_dates[i]), .477, 8.7, muted, "centre")
for (i in 1:3) {
  at <- c(.102, .245, .413)[i]
  grid.rect(at, .426, width = .014, height = .016, gp = gpar(fill = unname(colors[i]), col = NA))
  label(c("Training", "Validation", "Held out")[i], at + .015, .426, 9)
}
grid.circle(.573, .426, r = unit(.9, "mm"),
            gp = gpar(fill = "white", col = colors["unused"], lwd = 1.2))
label("Recorded date with zero eligible blocks", .587, .426, 9)
line(.065, .386, .96, .386)
label("Later clips on the five held-out dates", .065, .345, 12, bold = TRUE)
test_dates <- unlist(parts$test$fixed_utc_days)
targets <- vapply(audit$daily[test_dates], function(x) as.integer(x$strict_targets), integer(1))
for (i in seq_along(targets)) {
  at <- .295 - (i - 1) * .043
  end <- .233 + .63 * targets[i] / 250
  label(format(as.Date(test_dates[i]), "%b %d"), .103, at, 9.5)
  line(.233, at, .863, at, "#E8EEEF", 1)
  line(.233, at, end, at, colors["test"], 4)
  grid.circle(end, at, r = unit(.9, "mm"), gp = gpar(col = NA, fill = colors["test"]))
  label(as.character(targets[i]), end + .018, at + .002, 9.7, bold = TRUE)
}
label("UTC dates in 2025. Counts precede WAV integrity checks. Blank dates have no multi-label manifest rows.", .065, .047, 8.3, muted)
invisible(dev.off())
