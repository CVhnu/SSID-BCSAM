# Main Model Weights

These are generator weights for the main SSID-BCSAM model from the
`SSID_CAB_CSAM_h24_g005_bs32` run.

| File | Selection | Notes |
| --- | --- | --- |
| `ssid_bcsam_bs32_gen_best_psnr.pt` | Best validation PSNR | Default weight for `test/evaluate_bs32_rrshid_lhid.py` |
| `ssid_bcsam_bs32_gen_best_ssim.pt` | Best validation SSIM | Selected at the same epoch/iteration as the PSNR checkpoint in the supplied metadata |
| `ssid_bcsam_bs32_gen_final_00012160.pt` | Final generator checkpoint | Stored as a raw training checkpoint with key `gen` |

Validation selection metadata:

```text
epoch:      16
iteration:  2720
average PSNR:  20.41495278
average SSIM:  0.54885433
images:     308
```

These are validation numbers, not test-set PSNR/SSIM/FSIM results. Verify file
integrity with:

```bash
cd weights
sha256sum -c SHA256SUMS
```

All checkpoints are loaded with `strict=True` by the test pipeline.
