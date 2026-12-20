# NV014 AIS simulation

This standalone Monte Carlo study measures how often one rule identifies an
unreported source in synthetic directional power maps. The two arms see the
same scenes. The acoustic arm has an empty report feed. The original ICASIS
forecast model, recordings, AIS tracks and GPU are unused.

Read `pass-criteria.md` for the assumptions and decision rule. The local
pre-run record in `design-lock.json` binds that file, the simulator, runner
and analysis to their SHA-256 hashes. The checker and figure renderer came
after the trial.

The original run used ICASIS base commit `b9b41e91db53c01e72831d0bfcf0f758f05dcb2d`.
The simulation files were uncommitted when the design record was created.
This directory now preserves those files and the original record. Generated
results and proposal materials are kept separately.

## Reproduce the results

Run these commands from this directory in a Python 3.8 environment with
the packages in `requirements.txt`. The renderer uses the Lato Regular, Bold
and Heavy TrueType fonts from the Linux fonts-lato package. Supply their
directory with the renderer's `--fonts` option on other systems.

```bash
scratch=$(mktemp -d)
python3 -B run.py replay "$scratch/data" --jobs 4
python3 -B check.py "$scratch/data" --jobs 4 > "$scratch/checks.json"
python3 -B figure.py "$scratch/data" "$scratch/ais-coverage.pdf"
printf 'Reproduction files in %s\n' "$scratch"
```

Replay verifies the pre-run inputs and writes five CSVs to a fresh directory.
If you have the NV014 package, compare the `outputs_sha256` entries in the
new `data/receipt.json` with those in the package's `data/receipt.json`.
The checker recomputes the summary values and independently checks the peak
matching at 90% coverage. Replays use the original seeds.

For a new design in a separate Git working tree, edit the protocol and code,
then run `python3 -B run.py lock /path/to/fresh-data` followed by
`python3 -B run.py run /path/to/fresh-data --jobs 4`. Keep the original
record and outputs unchanged. The checker and plot assume this study's grid.
