# Efficient remote sensing change detection with adaptive frequency masking for pseudo-change suppression

Haesung Oh, Kyoungmin Shin, and Jaesung Lee

**Pattern Analysis and Applications (2026)** · [Paper](https://doi.org/10.1007/s10044-026-01740-w)

## Architecture

The model uses adaptive frequency masking (AFM) to suppress appearance-driven pseudo-change between bi-temporal remote sensing images. Branch-specific amplitude and phase masks refine each input before feature differencing and multi-scale decoding.

![AFM change detection architecture](assets/architecture.png)

*Figure 3 from Oh et al., Pattern Analysis and Applications 2026. *

## Results

Test F1-score and IoU from Table 4, mean ± standard deviation over three independent patch-level splits. Patch-level splitting can place patches from the same scene in different subsets, as noted in the paper.

| Dataset | F1 | IoU |
|---|---:|---:|
| LEVIR-CD+ | 0.891 ± 0.002 | 0.804 ± 0.004 |
| WHU-CD | 0.915 ± 0.003 | 0.844 ± 0.004 |
| CLCD | 0.780 ± 0.009 | 0.639 ± 0.013 |
| S2Looking | 0.515 ± 0.030 | 0.347 ± 0.027 |
| CaBuAr | 0.818 ± 0.019 | 0.692 ± 0.027 |
| SEN1Floods11 | 0.731 ± 0.005 | 0.576 ± 0.006 |

For 256 × 256 inputs, the paper reports 4.13 ms per sample, 242.4 FPS and 6.05 GFLOPs under its stated evaluation setup.

## Citation

```bibtex
@article{oh2026afm,
  title   = {Efficient remote sensing change detection with adaptive frequency masking for pseudo-change suppression},
  author  = {Oh, Haesung and Shin, Kyoungmin and Lee, Jaesung},
  journal = {Pattern Analysis and Applications},
  volume  = {29},
  number  = {3},
  pages   = {158},
  year    = {2026},
  doi     = {10.1007/s10044-026-01740-w}
}
```
