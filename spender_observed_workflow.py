#!/usr/bin/env python3
"""
spender_observed_workflow.py

A single-file, end-to-end workflow that uses **SPENDER** to learn a compact
representation (latent embedding) of **observed** optical spectra.

Typical use case
----------------
You have:
  (1) Observed spectra:      spec (N, P)  and wavelength grid wave (P,)
  (2) (Optional) A matching emission-line table (FITS) for the same spectra rows

If you provide the emission-line table, the script:
  - derives robust BPT-based class labels (SF / Seyfert / LINER),
  - trains a SPENDER SpectrumEncoder end-to-end,
  - evaluates how well the learned embedding separates those classes.

If you *do not* provide the emission-line table, the script:
  - produces an unsupervised embedding (no training; just encodes spectra),
  - and saves the latent vectors for downstream clustering/visualization.

Design goals
------------
- **Reproducible**: fixed seeds, writes a summary.json + selected_indices.json
- **GitHub-friendly**: one script, minimal assumptions, documented I/O
- **Faithful to your notebook**:
    - per-spectrum min–max normalization
    - optional pixel truncation
    - SPENDER attention-map visualization via internal downsampling weights
  while improving one key piece:
    - instead of manual histogram thresholding of a 1D regressor, we use a
      small linear classification head (latent -> logits) for principled evaluation.

License: MIT
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

# --- Core dependencies ---
import torch

# SPENDER
from spender.instrument import BaseInstrument
from spender.model import SpectrumEncoder

# Plotting
import matplotlib.pyplot as plt

# IO for FITS (optional but strongly recommended for BPT labeling)
try:
    from astropy.table import Table
except Exception:
    Table = None

# Metrics + splitting
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report


# =============================================================================
# Reproducibility helpers
# =============================================================================
def set_all_seeds(seed: int = 1) -> None:
    """
    Set seeds for python/random, numpy, and torch.

    Note: torch determinism can reduce performance; we prefer correctness here.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(p: Path) -> None:
    """Create directory if it does not exist."""
    p.mkdir(parents=True, exist_ok=True)


def chunked(it: np.ndarray, chunk: int) -> Iterable[np.ndarray]:
    """Yield slices of an array (helpful for GPU/CPU memory safety)."""
    for i in range(0, len(it), chunk):
        yield it[i : i + chunk]


# =============================================================================
# Basic preprocessing
# =============================================================================
def minmax_per_spectrum(spec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Min–max normalize *each* spectrum independently to [0, 1].

    This matches the notebook approach (robust to absolute scaling), but it
    removes absolute flux calibration information. If you want that, swap
    this for a different normalization strategy.
    """
    mn = np.nanmin(spec, axis=1, keepdims=True)
    mx = np.nanmax(spec, axis=1, keepdims=True)
    return (spec - mn) / (mx - mn + eps)


# =============================================================================
# Data I/O
# =============================================================================
def load_spectra_npz(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Load spectra from a .npz container.

    Expected keys:
      - spec : (N, P) float array
      - wave : (P,) float array
      - id   : (N,) optional row IDs (useful for aligning with external tables)
    """
    data = np.load(path, allow_pickle=True)
    if "spec" not in data or "wave" not in data:
        raise ValueError(f"{path} must contain 'spec' and 'wave' arrays.")
    spec = np.asarray(data["spec"])
    wave = np.asarray(data["wave"])
    ids = np.asarray(data["id"]) if "id" in data else None
    return spec, wave, ids


def load_spectra_npy(spec_path: Path, wave_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load spectra from separate .npy arrays."""
    spec = np.load(spec_path)
    wave = np.load(wave_path)
    return np.asarray(spec), np.asarray(wave)


def load_emline_table_fits(path: Path) -> "Table":
    """
    Load an emission-line table from a FITS file.

    For MaNGA DAP-style tables, this typically includes columns like:
      g_flx_Ha_6564, g_flx_err_Ha_6564, g_flx_msk_Ha_6564, etc.
    """
    if Table is None:
        raise RuntimeError("astropy is required to read FITS tables: pip install astropy")
    return Table.read(str(path))


# =============================================================================
# BPT labeling (observed emission-line tables)
# =============================================================================
@dataclasses.dataclass
class BPTMasks:
    """
    Boolean masks, aligned to the full table length.

    These are *clean* categories meant for training and evaluation:
      - sf:      star-forming (clean)
      - seyfert: AGN/Seyfert (clean)
      - liner:   AGN/LINER (clean)
      - ambiguous: everything else (composites, low-SNR, inconsistent diagrams)
    """
    sf: np.ndarray
    seyfert: np.ndarray
    liner: np.ndarray
    ambiguous: np.ndarray


def _safe_log10_ratio(num: np.ndarray, den: np.ndarray, eps: float = 1e-20) -> np.ndarray:
    """Compute log10((num+eps)/(den+eps)) safely."""
    num = np.asarray(num)
    den = np.asarray(den)
    return np.log10((num + eps) / (den + eps))


def bpt_masks_from_manga_dap(
    t: "Table",
    snr: float = 5.0,
    use_corrected_fluxes: bool = False,
) -> BPTMasks:
    """
    Construct BPT-based masks for SF / Seyfert / LINER from a MaNGA DAP-like table.

    IMPORTANT ASSUMPTION
    --------------------
    The table rows must correspond 1-to-1 with the spectra rows used in training.
    If your spectra are extracted from a cube but your FITS table is flattened in a
    different order, align them before running (e.g., using PLATEIFU + spaxel indices).
    """
    def col(name: str) -> str:
        # Some DAP tables provide reddening-corrected columns with a "_corr" suffix.
        return f"g_flx_{name}" if not use_corrected_fluxes else f"g_flx_{name}_corr"

    def err(name: str) -> str:
        return f"g_flx_err_{name}" if not use_corrected_fluxes else f"g_flx_err_{name}_corr"

    def msk(name: str) -> str:
        # Mask columns usually do not have a "_corr" counterpart.
        return f"g_flx_msk_{name}"

    required = ["Hb_4862", "OIII_5008", "Ha_6564", "NII_6585", "SII_6718", "SII_6732", "OI_6302"]

    # --- quality cuts: good flux, good error, unmasked, and SNR > threshold
    def good(line: str) -> np.ndarray:
        f = np.asarray(t[col(line)])
        e = np.asarray(t[err(line)])
        m = np.asarray(t[msk(line)])
        ok = (m == 0) & np.isfinite(f) & np.isfinite(e) & (f > 0) & (e > 0) & ((f / e) > snr)
        return ok

    ok = np.ones(len(t), dtype=bool)
    for ln in required:
        ok &= good(ln)

    if ok.sum() == 0:
        raise ValueError("No rows pass SNR/mask filters. Lower --snr or check input columns.")

    # --- line ratios
    o3hb = _safe_log10_ratio(t[col("OIII_5008")][ok], t[col("Hb_4862")][ok])
    n2ha = _safe_log10_ratio(t[col("NII_6585")][ok], t[col("Ha_6564")][ok])
    s2ha = _safe_log10_ratio(t[col("SII_6718")][ok] + t[col("SII_6732")][ok], t[col("Ha_6564")][ok])
    o1ha = _safe_log10_ratio(t[col("OI_6302")][ok], t[col("Ha_6564")][ok])

    # --- demarcation curves (standard choices)
    # SF vs composite vs AGN on [NII] BPT:
    ka03 = 0.61 / (n2ha - 0.05) + 1.3    # Kauffmann+2003
    ke01 = 0.61 / (n2ha - 0.47) + 1.19   # Kewley+2001
    is_sf_n2 = o3hb < ka03
    is_agn_n2 = o3hb > ke01

    # AGN on [SII] and [OI] diagrams:
    ke01_s2 = 0.72 / (s2ha - 0.32) + 1.30
    ke01_o1 = 0.73 / (o1ha + 0.59) + 1.33
    is_agn_s2 = o3hb > ke01_s2
    is_agn_o1 = o3hb > ke01_o1

    # Seyfert vs LINER division lines:
    is_sey_s2 = o3hb >= (1.89 * s2ha + 0.76)
    is_sey_o1 = o3hb >= (1.18 * o1ha + 1.30)

    # "Clean" categories: consistent across all relevant diagrams
    is_sf_all = is_sf_n2 & (~is_agn_s2) & (~is_agn_o1)
    is_agn_all = is_agn_n2 & is_agn_s2 & is_agn_o1
    is_sey_all = is_agn_all & is_sey_s2 & is_sey_o1
    is_lin_all = is_agn_all & (~is_sey_s2) & (~is_sey_o1)
    is_amb = ~(is_sf_all | is_sey_all | is_lin_all)

    # lift back to full length
    full_sf = np.zeros(len(t), dtype=bool); full_sf[ok] = is_sf_all
    full_sey = np.zeros(len(t), dtype=bool); full_sey[ok] = is_sey_all
    full_lin = np.zeros(len(t), dtype=bool); full_lin[ok] = is_lin_all
    full_amb = np.zeros(len(t), dtype=bool); full_amb[ok] = is_amb

    return BPTMasks(sf=full_sf, seyfert=full_sey, liner=full_lin, ambiguous=full_amb)


def stratified_sample_indices(mask: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Randomly sample n indices where mask is True."""
    idx = np.where(mask)[0]
    if len(idx) < n:
        raise ValueError(f"Not enough rows to sample {n} (only {len(idx)} available).")
    rng = np.random.default_rng(seed)
    return rng.choice(idx, size=n, replace=False)


# =============================================================================
# SPENDER training and inference
# =============================================================================
@dataclasses.dataclass
class TrainConfig:
    """Training hyperparameters."""
    n_latent: int = 2
    batch_size: int = 256
    lr: float = 3e-4
    epochs: int = 25
    weight_decay: float = 1e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    grad_clip: float = 5.0


def build_encoder(wave: np.ndarray, n_latent: int, device: str) -> SpectrumEncoder:
    """
    Build a SPENDER SpectrumEncoder tied to the provided wavelength grid.

    SPENDER uses an "Instrument" object to define the spectral axis and internal binning.
    """
    instrument = BaseInstrument(torch.tensor(wave, dtype=torch.float32)).to(device)
    model = SpectrumEncoder(instrument, n_latent=n_latent, n_aux=0).to(device)
    return model


def train_encoder_supervised(
    model: SpectrumEncoder,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: TrainConfig,
    outdir: Path,
) -> Dict[str, List[float]]:
    """
    Train SPENDER end-to-end with a small linear classification head.

    This keeps the key idea from the notebook (learn an informative low-dim latent),
    but avoids hand-tuned histogram thresholds by training a lightweight classifier
    on top of the latent representation.
    """
    ensure_dir(outdir)

    head = torch.nn.Linear(cfg.n_latent, 3).to(cfg.device)
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    def make_loader(X, y, shuffle: bool):
        ds = torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        return torch.utils.data.DataLoader(
            ds, batch_size=cfg.batch_size, shuffle=shuffle, drop_last=False
        )

    tr_loader = make_loader(X_train, y_train, True)
    va_loader = make_loader(X_val, y_val, False)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val = float("inf")
    best_state = None

    for epoch in range(1, cfg.epochs + 1):
        # ---- train
        model.train(); head.train()
        running = 0.0
        n = 0
        for xb, yb in tr_loader:
            xb = xb.to(cfg.device)
            yb = yb.to(cfg.device)

            opt.zero_grad(set_to_none=True)
            z = model(xb)               # (B, n_latent)
            logits = head(z)            # (B, 3)
            loss = loss_fn(logits, yb)  # scalar

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(head.parameters()),
                cfg.grad_clip
            )
            opt.step()

            running += loss.item() * len(xb)
            n += len(xb)

        tr_loss = running / max(n, 1)

        # ---- validation
        model.eval(); head.eval()
        running = 0.0
        n = 0
        correct = 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb = xb.to(cfg.device)
                yb = yb.to(cfg.device)
                z = model(xb)
                logits = head(z)
                loss = loss_fn(logits, yb)

                running += loss.item() * len(xb)
                n += len(xb)
                correct += int((logits.argmax(dim=1) == yb).sum().item())

        va_loss = running / max(n, 1)
        va_acc = correct / max(n, 1)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        print(f"Epoch {epoch:03d}/{cfg.epochs} | train {tr_loss:.4f} | val {va_loss:.4f} | acc {va_acc:.3f}")

        # keep best checkpoint by validation loss
        if va_loss < best_val:
            best_val = va_loss
            best_state = {
                "encoder": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                "cfg": dataclasses.asdict(cfg),
            }

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    ckpt_path = outdir / "best_model.pt"
    torch.save(best_state, ckpt_path)
    (outdir / "train_history.json").write_text(json.dumps(history, indent=2))
    print(f"Saved checkpoint: {ckpt_path}")

    # Curves
    fig = plt.figure()
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.tight_layout()
    fig.savefig(outdir / "loss_curve.png", dpi=200)
    plt.close(fig)

    fig = plt.figure()
    plt.plot(history["val_acc"])
    plt.xlabel("epoch"); plt.ylabel("val accuracy"); plt.tight_layout()
    fig.savefig(outdir / "val_acc_curve.png", dpi=200)
    plt.close(fig)

    return history


def load_checkpoint(model: SpectrumEncoder, ckpt_path: Path, device: str) -> torch.nn.Module:
    """Load encoder + head from a saved checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["encoder"])
    head = torch.nn.Linear(model.n_latent, 3).to(device)
    head.load_state_dict(ckpt["head"])
    model.to(device).eval()
    head.to(device).eval()
    return head


@torch.no_grad()
def embed(model: SpectrumEncoder, X: np.ndarray, device: str, chunk: int = 4096) -> np.ndarray:
    """Encode spectra into latent vectors z."""
    zs = []
    for xb in chunked(X, chunk):
        xb_t = torch.tensor(xb, dtype=torch.float32).to(device)
        z = model(xb_t).detach().cpu().numpy()
        zs.append(z)
    return np.vstack(zs)


@torch.no_grad()
def predict(head: torch.nn.Module, model: SpectrumEncoder, X: np.ndarray, device: str, chunk: int = 4096) -> np.ndarray:
    """Predict discrete classes using the trained head."""
    ys = []
    for xb in chunked(X, chunk):
        xb_t = torch.tensor(xb, dtype=torch.float32).to(device)
        logits = head(model(xb_t))
        ys.append(logits.argmax(dim=1).detach().cpu().numpy())
    return np.concatenate(ys)


# =============================================================================
# Plots / reports
# =============================================================================
def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, outdir: Path, labels: List[str]) -> None:
    """Save confusion matrix + a classification report."""
    ensure_dir(outdir)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))

    fig = plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion matrix"); plt.colorbar()

    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha="right")
    plt.yticks(tick_marks, labels)

    thresh = cm.max() / 2 if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, f"{cm[i, j]:d}",
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    fig.savefig(outdir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    report = classification_report(y_true, y_pred, target_names=labels, digits=3)
    (outdir / "classification_report.txt").write_text(report)
    print(report)


def plot_embedding_1d(z: np.ndarray, y: np.ndarray, outdir: Path, labels: List[str]) -> None:
    """For n_latent=1: per-class latent histograms."""
    ensure_dir(outdir)
    fig = plt.figure()
    for k, name in enumerate(labels):
        plt.hist(z[y == k, 0], bins=80, alpha=0.5, density=True, label=name)
    plt.xlabel("latent z0"); plt.ylabel("density"); plt.legend(); plt.tight_layout()
    fig.savefig(outdir / "latent_1d_hist.png", dpi=200)
    plt.close(fig)


def plot_embedding_2d(z: np.ndarray, y: np.ndarray, outdir: Path, labels: List[str], max_points: int = 20000) -> None:
    """For n_latent>=2: 2D scatter of the first two latent dims."""
    ensure_dir(outdir)
    rng = np.random.default_rng(0)
    idx = np.arange(len(z))
    if len(idx) > max_points:
        idx = rng.choice(idx, size=max_points, replace=False)

    fig = plt.figure()
    for k, name in enumerate(labels):
        sel = idx[y[idx] == k]
        plt.scatter(z[sel, 0], z[sel, 1], s=3, alpha=0.35, label=name)
    plt.xlabel("z0"); plt.ylabel("z1"); plt.legend(markerscale=4); plt.tight_layout()
    fig.savefig(outdir / "latent_2d_scatter.png", dpi=200)
    plt.close(fig)


def attention_map(model: SpectrumEncoder, X: np.ndarray, outdir: Path, n_examples: int = 6) -> None:
    """
    Visualize SPENDER's internal downsampling attention weights for a few spectra.

    This mirrors the notebook's approach:
      h, a = model._downsample(spec)
      a = softmax(a)
    and then displays the attention as an image.
    """
    ensure_dir(outdir)
    device = next(model.parameters()).device
    rng = np.random.default_rng(0)
    pick = rng.choice(np.arange(len(X)), size=min(n_examples, len(X)), replace=False)

    for j, i in enumerate(pick):
        x = torch.tensor(X[i:i+1], dtype=torch.float32).to(device)
        _, a = model._downsample(x)
        a = torch.softmax(a, dim=-1)[0].detach().cpu().numpy()

        fig = plt.figure(figsize=(9, 3))
        plt.imshow(a, aspect="auto", interpolation="nearest")
        plt.title(f"Downsampling attention (example {j})")
        plt.xlabel("segment"); plt.ylabel("attention channel")
        plt.tight_layout()
        fig.savefig(outdir / f"attention_{j:02d}.png", dpi=200)
        plt.close(fig)


# =============================================================================
# End-to-end workflow
# =============================================================================
def run_workflow(args: argparse.Namespace) -> None:
    set_all_seeds(args.seed)

    outdir = Path(args.outdir)
    figdir = outdir / "figures"
    ensure_dir(outdir); ensure_dir(figdir)

    # -------------------------------------------------------------------------
    # 1) Load spectra
    # -------------------------------------------------------------------------
    if args.spectra_npz:
        spec, wave, ids = load_spectra_npz(Path(args.spectra_npz))
    else:
        spec, wave = load_spectra_npy(Path(args.spectra_npy), Path(args.wave_npy))
        ids = None

    spec = np.asarray(spec, dtype=np.float32)
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)

    if spec.ndim != 2:
        raise ValueError(f"Spectra must be 2D (N, P). Got {spec.shape}")
    if wave.ndim != 1 or wave.shape[0] != spec.shape[1]:
        raise ValueError(f"wave must be length P matching spectra. Got {wave.shape} vs P={spec.shape[1]}")

    # Optional truncation
    if args.max_pixels is not None and args.max_pixels < spec.shape[1]:
        spec = spec[:, : args.max_pixels]
        wave = wave[: args.max_pixels]

    # -------------------------------------------------------------------------
    # 2) Preprocess spectra
    # -------------------------------------------------------------------------
    if args.normalize == "minmax":
        X = minmax_per_spectrum(spec)
    elif args.normalize == "none":
        X = spec.copy()
    else:
        raise ValueError(f"Unknown normalize='{args.normalize}'")

    # -------------------------------------------------------------------------
    # 3) (Optional) Create labels from emission-line FITS table
    # -------------------------------------------------------------------------
    y = None
    label_names = ["SF", "Seyfert", "LINER"]

    if args.emline_fits:
        t = load_emline_table_fits(Path(args.emline_fits))

        if len(t) != len(X):
            raise ValueError(
                f"Emission-line table has {len(t)} rows but spectra have {len(X)} rows.\n"
                f"Provide aligned inputs, or pre-align them using an 'id' key."
            )

        masks = bpt_masks_from_manga_dap(t, snr=args.snr, use_corrected_fluxes=args.use_corrected)

        # Balanced sampling
        n = args.n_per_class
        sf_idx = stratified_sample_indices(masks.sf, n, args.seed)
        sy_idx = stratified_sample_indices(masks.seyfert, n, args.seed + 1)
        li_idx = stratified_sample_indices(masks.liner, n, args.seed + 2)
        sel = np.concatenate([sf_idx, sy_idx, li_idx])

        X = X[sel]
        y = np.concatenate([
            np.zeros(len(sf_idx), dtype=int),
            np.ones(len(sy_idx), dtype=int),
            np.full(len(li_idx), 2, dtype=int),
        ])

        (outdir / "selected_indices.json").write_text(json.dumps({
            "sf_idx": sf_idx.tolist(),
            "seyfert_idx": sy_idx.tolist(),
            "liner_idx": li_idx.tolist(),
            "selection_concat": sel.tolist(),
        }, indent=2))

    # -------------------------------------------------------------------------
    # 4) Split data (only if supervised)
    # -------------------------------------------------------------------------
    if y is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.seed, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.15, random_state=args.seed, stratify=y_train
        )
    else:
        X_train, X_val, X_test = X, X[:0], X[:0]
        y_train = y_val = y_test = None

    # -------------------------------------------------------------------------
    # 5) Build model + train (if labels exist)
    # -------------------------------------------------------------------------
    cfg = TrainConfig(
        n_latent=args.n_latent,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        weight_decay=args.weight_decay,
        device=("cuda" if torch.cuda.is_available() and not args.cpu else "cpu"),
    )

    model = build_encoder(wave, cfg.n_latent, cfg.device)

    if y is not None:
        train_encoder_supervised(model, X_train, y_train, X_val, y_val, cfg, outdir)

        # ---------------------------------------------------------------------
        # 6) Evaluate + save embeddings / figures
        # ---------------------------------------------------------------------
        head = load_checkpoint(model, outdir / "best_model.pt", cfg.device)
        y_pred = predict(head, model, X_test, cfg.device)
        save_confusion(y_test, y_pred, outdir, label_names)

        z_test = embed(model, X_test, cfg.device)
        if cfg.n_latent == 1:
            plot_embedding_1d(z_test, y_test, figdir, label_names)
        else:
            plot_embedding_2d(z_test[:, :2], y_test, figdir, label_names)

        attention_map(model, X_test, figdir, n_examples=args.attention_examples)

        np.save(outdir / "z_test.npy", z_test)
        np.save(outdir / "y_test.npy", y_test)

    else:
        z = embed(model, X_train, cfg.device)
        np.save(outdir / "z.npy", z)
        print(f"Saved embeddings: {outdir / 'z.npy'}")

    summary = {
        "device": cfg.device,
        "n_latent": cfg.n_latent,
        "spectra_shape_used": list(X.shape),
        "wave_length": int(len(wave)),
        "has_labels": bool(y is not None),
        "seed": args.seed,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Done. Outputs in:", outdir)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SPENDER workflow for observed spectra with optional BPT labels from an emission-line FITS table."
    )

    g = p.add_argument_group("Inputs")
    g.add_argument("--spectra-npz", dest="spectra_npz", default=None,
                   help="NPZ with 'spec' (N,P) and 'wave' (P,).")
    g.add_argument("--spectra-npy", dest="spectra_npy", default=None,
                   help="NPY with spec (N,P). Used if --spectra-npz not provided.")
    g.add_argument("--wave-npy", dest="wave_npy", default=None,
                   help="NPY with wave (P,). Used if --spectra-npz not provided.")
    g.add_argument("--emline-fits", dest="emline_fits", default=None,
                   help="Optional FITS emission-line table aligned with spectra rows.")

    g = p.add_argument_group("Data options")
    g.add_argument("--normalize", choices=["minmax", "none"], default="minmax",
                   help="Per-spectrum normalization. Default: minmax.")
    g.add_argument("--max-pixels", type=int, default=None,
                   help="Optionally truncate spectra to first MAX_PIXELS.")
    g.add_argument("--snr", type=float, default=5.0,
                   help="SNR threshold for BPT labeling (if --emline-fits is provided).")
    g.add_argument("--use-corrected", action="store_true",
                   help="Use *_corr flux columns if present.")
    g.add_argument("--n-per-class", type=int, default=5000,
                   help="Balanced sample size per class when using BPT labels.")

    g = p.add_argument_group("Training")
    g.add_argument("--n-latent", type=int, default=2,
                   help="SPENDER latent dimension. Use 1 to mimic 1D compression.")
    g.add_argument("--batch-size", type=int, default=256)
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--epochs", type=int, default=25)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--test-size", type=float, default=0.15)
    g.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")

    g = p.add_argument_group("Outputs")
    g.add_argument("--outdir", type=str, default="run_outputs",
                   help="Output directory to write figures and artifacts.")
    g.add_argument("--attention-examples", type=int, default=6,
                   help="Number of attention-map examples to save.")

    p.add_argument("--seed", type=int, default=1)
    return p


def main() -> None:
    args = build_argparser().parse_args()

    if args.spectra_npz is None:
        if args.spectra_npy is None or args.wave_npy is None:
            raise SystemExit("Provide --spectra-npz OR both --spectra-npy and --wave-npy.")

    run_workflow(args)


if __name__ == "__main__":
    main()
