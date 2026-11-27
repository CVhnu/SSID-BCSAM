# Main Model Weight

Only the final validation-selected weight is included:

```text
ssid_bcsam_bs32_gen_best_psnr.pt
```

Selection metadata:

```text
epoch:        16
iteration:    2720
average PSNR: 20.41495278
average SSIM: 0.54885433
images:       308
```

These are validation numbers, not test-set PSNR/SSIM/FSIM results.

Verify integrity:

```bash
cd weights
sha256sum -c SHA256SUMS
```

The checkpoint is loaded with `strict=True` by `test/evaluate.py --check-only`.
