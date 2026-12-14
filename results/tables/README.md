# Earlier validation results

The three CSV files in this folder and the figures in `results/figures/` come from the original analysis. It counted missing EAGLE-I coverage as zero outages and compared timestamps without reconciling UTC and local time. These issues affect the reported correlations and county counts.

For current estimates, run the validation scripts with the coverage and data quality records. Each stage writes its tables and a `run_manifest.json` under `results/generated/`. Use the tables from the same run as the manifest.
