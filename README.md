# mirovia-lesion

Code for Paper 2 (working title):

> **ABID: Ask-Back Intelligent Diffusion — Do Cheaper Diffusion Reconstructions Lose Knee Lesions, and Can Disagreement Tell Us When to Spend More?**

Builds on Paper 1 ("Joules per Slice", `mirovia-bench`), which showed that diffusion energy grows linearly with the number of sampling steps while global PSNR saturates.

## Questions

1. **Study.** When diffusion reconstruction (DDS) gets fewer steps or half precision, does the error inside real lesions (fastMRI+ boxes) grow faster than global PSNR shows? How much of that error lies in the part of k-space the scanner never measured (the null space), where no data-consistency check can see it?
2. **Method (ABID).** Run K cheap DDS samples (for example 50 steps, FP16). Their disagreement in the unmeasured k-space (USD) flags slices whose reconstruction is uncertain. ABID escalates only those slices to more steps, or flags them for a radiologist. Is lesion fidelity per joule better than fixed-step DDS at the same total energy?

## Design

| Part | Detail |
|---|---|
| Data | fastMRI knee validation volumes with focal fastMRI+ boxes (meniscus, cartilage, bone, cysts), excluding Paper 1's volumes; volumes split into calibration (threshold) and test |
| Methods | Zero-filled, E2E-VarNet / U-Net (fastMRI weights), DDS at 20–500 steps, FP32 and FP16, K seeds for the cheap setting |
| Metrics | Lesion-box NMSE/PSNR/SSIM vs global; null-space share of box error (single-coil, exact operator: e_null = (I − A⁺A)e); GPU energy per slice (Paper 1 protocol) |
| ABID | USD from K cheap samples → escalate the top-q slices; compare with fixed-step DDS at matched measured energy, across q |
| Statistics | Per volume; paired Wilcoxon with Holm correction; bootstrap 95% CIs over volumes; report failures (samples agreeing on a wrong structure) |

fastMRI+ boxes were drawn on up/down-flipped DICOM images: use `scripts/lesion_utils.box_rows()`. Box alignment is checked visually on the DGX before any metric is computed. The labels are one radiologist's indication of possible pathology, not ground truth.

## Data rules

The fastMRI data agreement forbids redistribution: `data/`, `results/`, `.h5` and `.npy` are git-ignored. Only aggregate numbers leave the DGX. Images appear only in the paper, with the required citations.

## Status

- [x] Label format checked (fastMRI+ knee: 16,167 boxes; 12,518 focal boxes ≥ 6 px in 908 files)
- [ ] Select slices on the DGX (`scripts/prepare_lesion_slices.py`)
- [ ] Check box alignment (overlay figure, stays on the DGX)
- [ ] Runs: DDS step/precision grid + K seeds; E2E-VarNet; zero-filled (reuses mirovia-bench runner)
- [ ] Analysis: lesion metrics, null-space split, ABID policy vs energy
- [ ] Paper
