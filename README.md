# mirovia-lesion

Code for Paper 2:

> **Hidden in the Null Space: Do Fewer Diffusion Steps Erase Lesions in
> Accelerated Knee MRI?** (target: IEEE IDCCSF 2027, deadline 10 January 2027)

## Question

When diffusion MRI reconstruction is given fewer sampling steps, does the
error inside real lesions grow faster than global PSNR shows, and is that error
in the part of the image the scanner never measured (the null space of the
forward operator), where no k-space consistency check can see it?

## Plan

| Part | Detail |
|---|---|
| Data | fastMRI knee validation slices carrying fastMRI+ lesion boxes (`microsoft/fastmri-plus`) |
| Controlled arm | Small synthetic lesions inserted into fully sampled images, k-space re-simulated |
| Methods | E2E-VarNet, Score-MRI and DPS at 25, 100 and 1000 steps; R = 4 and 8 |
| Metrics | Lesion-box NMSE and SSIM; null-space share of error in each box; lesion erasure rate; global PSNR |
| Hypotheses | H1 lesion ranking differs from PSNR ranking; H2 fewer steps raise null-space error; H3 erasure rate rises at low steps |
| Statistics | Per subject; paired Wilcoxon with Holm correction; bootstrap 95% CIs |

The null-space split uses the exact forward operator A:

    e = x_hat - x,   e_null = (I - A⁺A) e,   e_meas = A⁺A e

Reuses `mirovia-bench` (data loading, method adapters, runner) as a package.
Hypotheses and pass rules go into `PREREGISTRATION.md` and are tagged in git
before the main runs.

## Status

Planned. Work starts after Paper 1 is submitted (15 December 2026).
