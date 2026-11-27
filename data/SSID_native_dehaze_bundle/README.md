# Native Dehazing Benchmark Bundle

This small code bundle runs SSID's native dehazing benchmark on the configured
datasets, including RSID-only evaluation.

- `dehaze_benchmark_config_native.json`: datasets, output locations, and model
  settings.
- `evaluate_dehazing_benchmarks_native.py`: benchmark runner and metric export.
- `model_cab_csam_l1_evalfix.py`: CAB/CSAM evaluation model adapter.
- `run_dehaze_benchmarks_native.sh`: command-line entry point.

The directory was verified as the extracted content of
`SSID_native_dehaze_bundle_rsid_only.zip`; the duplicate archive was removed.
