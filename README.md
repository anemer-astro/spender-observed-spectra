# SPENDER on Observed Spectra (BPT-guided Representation Learning)

This repository provides a **single-script**, end-to-end workflow to compress **observed** optical spectra using **SPENDER** and evaluate how well the learned embedding separates physically-motivated emission classes (SF / Seyfert / LINER) using **BPT diagnostics** derived from an observed emission-line table (e.g., MaNGA DAP).

> Why this exists: your notebook demonstrated that a compact spectral representation can separate line-excitation regimes and that SPENDER’s internal downsampling attention can highlight the wavelength regions driving the separation. This repo packages that workflow into a clean, reproducible pipeline.

---


## What the workflow does

Given **observed spectra** and a matching **emission-line table**, the script:

1. Loads spectra `spec (N,P)` and wavelength grid `wave (P,)`
2. Applies per-spectrum normalization (min–max by default)
3. Derives robust class labels from BPT diagnostics:
   - **SF**, **Seyfert**, **LINER** (plus an “ambiguous” mask, not used in training)
4. Samples a **balanced** dataset across classes
5. Trains a **SPENDER SpectrumEncoder** to learn a low-dimensional latent embedding
6. Adds a tiny linear head for *principled* 3-class classification (no manual histogram thresholds required)
7. Writes:
   - trained checkpoint (`best_model.pt`)
   - embeddings (`z_test.npy`)
   - confusion matrix + classification report
   - latent scatter/hist plots
   - SPENDER downsampling **attention maps**

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> If you use CUDA, install the PyTorch build appropriate for your system.

---

## Input formats

### Option A: NPZ (recommended)
Create an `npz` with:
- `spec`: float array of shape `(N, P)`
- `wave`: float array of shape `(P,)`
- `id` (optional): identifiers aligned with rows

### Option B: NPY + NPY
- `spec.npy` with shape `(N, P)`
- `wave.npy` with shape `(P,)`

### Emission-line table (optional but recommended)
Provide a FITS table aligned with the spectra rows (same `N`), e.g. a MaNGA DAP `dap_lines_*.fits`.

The script expects common DAP-style columns such as:
- `g_flx_Hb_4862`, `g_flx_err_Hb_4862`, `g_flx_msk_Hb_4862`, etc.
- and similarly for Hα, [OIII], [NII], [SII]6718/6732, [OI]6302.

---

## Run the full workflow

### With labels (BPT-guided, recommended)
```bash
python spender_observed_workflow.py \
  --spectra-npz data/observed_spectra.npz \
  --emline-fits data/dap_lines_table.fits \
  --n-per-class 5000 \
  --n-latent 2 \
  --epochs 25 \
  --outdir run_outputs
```

### Spectra only (unsupervised embedding)
```bash
python spender_observed_workflow.py \
  --spectra-npz data/observed_spectra.npz \
  --n-latent 2 \
  --outdir run_outputs_unsupervised
```

---


## Data (MaNGA) and large files

MaNGA spectra cubes and DAP products are **large** and are **not** included in this repository.
Instead, download them directly from the SDSS MaNGA archive (SAS) or via tools like **Marvin**.

This project expects you to export two aligned inputs locally:

1. `observed_spectra.npz` (or `spec.npy` + `wave.npy`)
2. a matching `dap_lines_table.fits` (emission-line table) aligned row-by-row with the spectra.

A practical way to keep the repo clean:
- Put downloaded data under `data/` locally (gitignored),
- keep only `data/README.md` (tracked) with download pointers and examples.


## Outputs

All outputs are saved under `--outdir`, including:

- `best_model.pt` — encoder + linear head checkpoint (best validation loss)
- `train_history.json` — training curves
- `confusion_matrix.png` and `classification_report.txt`
- `figures/latent_2d_scatter.png` (or `latent_1d_hist.png` if `--n-latent 1`)
- `figures/attention_*.png` — attention maps for example spectra
- `summary.json` — run metadata

---

## Notes / Assumptions

- **Alignment:** the FITS emission-line table must be aligned with the spectra rows (`N` must match).  
  If your table and spectra have different row orderings, add a join key (e.g., `id`) and align prior to running.
- **BPT curves:** the script uses standard demarcation curves (Kauffmann 2003; Kewley 2001/2006-style). If your notebook used a different variant, update the formulas in `bpt_masks_from_manga_dap()`.

---


## Related paper (full citation)

If you're using this pipeline for the same science case, please cite:

- Nemer, A., Katkov, I. Yu., Gelfand, J. D., & Cho, C. (2025). *A Closer Look at the Origin of LINER Emission in Later-type Galaxies and Its Connection to Evolved Stars with a Machine Learning Classification Scheme*. **The Astrophysical Journal**, 984(2), 106. https://doi.org/10.3847/1538-4357/adc57e


## Figures

After running the workflow, the following figures are produced in `run_outputs/`:

- `loss_curve.png`, `val_acc_curve.png`
- `confusion_matrix.png`
- `figures/latent_2d_scatter.png` (or `latent_1d_hist.png` if `--n-latent 1`)
- `figures/attention_*.png`

Tip: once you have a “best run”, copy a few of its PNGs into `figures/` (tracked)
so they render on GitHub, and link them here.


## License
MIT — see `LICENSE`.
