"""ThermoAb-Gate-3D model implementation for abdev-benchmark.

Combines strictly Fv-only (Track A) 1D sequence + 3D structural biophysics from
`thermoab` (Shrake-Rupley SASA, Eisenberg-McLachlan ASP, SAP3D, continuum-screened
ESP3D, and signed FR->CDR 3D axial dipole) with frozen AbLang2-paired region-pooled
embeddings via a strictly fold-internal nested-CV Physics Gate.
"""

from __future__ import annotations

import json
import os
import pickle
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ablang2
import numpy as np
import pandas as pd
import torch
from abdev_core import PROPERTY_LIST, BaseModel
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler, StandardScaler
from thermoab.fusion import FastRidgeModel, _fit_ridge_nested, safe_spearman
from thermoab.numbering import segment_vh, segment_vl
from thermoab.physics_3d import score_antibody_3d
from thermoab.physics_seq import score_antibody_seq

# Strictly Fv-only Track A physical feature sets (matching ThermoAb preprint & package)
SEQ_PHYS_COLS: tuple[str, ...] = (
    # Exact Henderson-Hasselbalch titration & pI
    "q_vh_74",
    "q_vl_74",
    "q_fv_74",
    "q_fv_abs_74",
    "q_cdr_74",
    "q_cdrh_74",
    "q_cdrl_74",
    "q_fr_74",
    "q_h1_74",
    "q_h2_74",
    "q_h3_74",
    "q_l1_74",
    "q_l2_74",
    "q_l3_74",
    "q_fv_60",
    "q_cdr_60",
    "dq_fv_60_74",
    "dq_cdr_60_74",
    "pi_fv",
    "pi_vh",
    "pi_vl",
    "pi_cdr",
    "pi_vh_minus_vl",
    # Colloidal dipole & charge patterning
    "q_vh_x_vl_74",
    "q_vh_minus_vl_74",
    "q_vh_vl_asym_74",
    "q_cdr_minus_fr_74",
    "q_cdr_x_fr_74",
    "dlvo_dipole_ratio_74",
    "max_pos_patch_cdr5",
    "min_neg_patch_cdr5",
    "sum_pos_patch_cdr5",
    "sum_neg_patch_cdr5",
    "max_pos_patch_fv7",
    "min_neg_patch_fv7",
    "sum_pos_patch_fv7",
    "sum_neg_patch_fv7",
    "bipolar_patch_cdr5",
    "scd_cdr_74",
    "scd_fv_74",
    "kappa_proxy_cdr",
    "kappa_proxy_fv",
    # Arg-vs-Lys asymmetry & anionic solubilization
    "arg_cdr",
    "lys_cdr",
    "asp_glu_cdr",
    "his_cdr",
    "arg_minus_lys_cdr",
    "arg_minus_lys_fv",
    "arg_frac_pos_fv",
    "arg_h3",
    "pos_minus_neg_rk_de_cdr",
    "charged_frac_cdr",
    "charged_frac_fv",
    # CALVADOS-2, Wimley-White, Black-Mould, aromatic/cation-pi stickiness
    "calv_mean_cdr",
    "calv_sum_cdr",
    "calv_mean_h3",
    "calv_sum_h3",
    "calv_mean_cdrh",
    "calv_mean_cdrl",
    "calv_mean_fv",
    "calv_excess_cdr",
    "calv_max_patch_cdr5",
    "calv_pos_patch_cdr5",
    "ww_if_sum_cdr",
    "ww_if_mean_cdr",
    "ww_if_pos_sum_cdr",
    "ww_if_pos_sum_h3",
    "ww_if_pos_sum_fv",
    "ww_if_max_patch_cdr5",
    "ww_if_pos_patch_cdr5",
    "ww_oct_mean_cdr",
    "ww_oct_pos_sum_cdr",
    "ww_oct_mean_fr",
    "ww_oct_mean_fv",
    "sap1d_bm_sum_cdr",
    "sap1d_bm_max_cdr5",
    "sap1d_bm_pos_cdr5",
    "sap1d_bm_max_fv7",
    "sap1d_bm_pos_fv7",
    "kd_mean_cdr",
    "kd_mean_fr",
    "kd_mean_fv",
    "trp_cdr",
    "tyr_cdr",
    "phe_cdr",
    "arom_cdr",
    "arom_frac_cdr",
    "arom_h3",
    "arom_fv",
    "cation_pi_cdr",
    # Loop lengths, beta-zipper, framework stability, liabilities, sequence-inferred LC class
    "len_vh",
    "len_vl",
    "len_cdr_h1",
    "len_cdr_h2",
    "len_cdr_h3",
    "len_cdr_l1",
    "len_cdr_l2",
    "len_cdr_l3",
    "len_cdr_total",
    "beta_prop_cdr",
    "alpha_prop_cdr",
    "neg_dg_beta_cdr",
    "aliphatic_fr",
    "aliphatic_fv",
    "gly_pro_frac_h3",
    "is_lambda_seq",
    "unpaired_cys_fv",
    "n_glyco_cdr",
    "deamid_cdr",
    "isom_cdr",
    "ox_cdr",
    "total_liab_cdr",
    # Pure zero-shot sequence potentials
    "zs_hic_seq",
    "zs_pr_seq",
    "zs_acsins_74_seq",
    "zs_acsins_60_seq",
    "zs_tm_seq",
)

PHYS_3D_COLS: tuple[str, ...] = (
    "sasa_total_3d",
    "sasa_cdr_3d",
    "sasa_h3_3d",
    "sasa_arom_fv_3d",
    "sasa_arom_cdr_3d",
    "sasa_trp_cdr_3d",
    "sasa_tyr_cdr_3d",
    "sasa_phe_cdr_3d",
    "asp_em86_fv_3d",
    "asp_em86_cdr_3d",
    "asp_em86_h3_3d",
    "asp_em86_sc_fv_3d",
    "asp_em86_sc_cdr_3d",
    "sasa_c_arom_fv_3d",
    "sasa_c_arom_cdr_3d",
    "sasa_c_aliph_fv_3d",
    "sasa_c_aliph_cdr_3d",
    "sasa_apolar_fv_3d",
    "sasa_apolar_cdr_3d",
    "sasa_apolar_frac_fv_3d",
    "sasa_apolar_frac_cdr_3d",
    "sasa_npos_fv_3d",
    "sasa_oneg_fv_3d",
    "sasa_npos_cdr_3d",
    "sasa_oneg_cdr_3d",
    "dg_surf_ww_if_fv_3d",
    "dg_surf_ww_if_cdr_3d",
    "dg_surf_ww_oct_fv_3d",
    "dg_surf_ww_oct_cdr_3d",
    "dg_surf_bm_fv_3d",
    "dg_surf_bm_cdr_3d",
    "sasa_hydro_ww_fv_3d",
    "sasa_hydro_ww_cdr_3d",
    "sasa_calv_fv_3d",
    "sasa_calv_cdr_3d",
    "sasa_calv_h3_3d",
    "sap3d_bm_r5_fv_sum",
    "sap3d_bm_r5_cdr_sum",
    "sap3d_bm_r5_max",
    "sap3d_bm_r5_top10",
    "sap3d_bm_r5_net_cdr",
    "sap3d_bm_r10_fv_sum",
    "sap3d_bm_r10_cdr_sum",
    "sap3d_bm_r10_max",
    "sap3d_bm_r10_top10",
    "sap3d_bm_r10_net_cdr",
    "sap3d_ww_r5_fv_sum",
    "sap3d_ww_r5_cdr_sum",
    "sap3d_ww_r5_max",
    "sap3d_ww_r5_top10",
    "sap3d_ww_r5_net_cdr",
    "sap3d_ww_r10_fv_sum",
    "sap3d_ww_r10_cdr_sum",
    "sap3d_ww_r10_max",
    "sap3d_ww_r10_top10",
    "sap3d_ww_r10_net_cdr",
    "sap3d_calv_r5_cdr_sum",
    "sap3d_calv_r10_cdr_sum",
    "patch3d_hydro_ww_largest",
    "patch3d_hydro_ww_top2",
    "patch3d_hydro_bm_largest",
    "patch3d_hydro_cdr_largest",
    "q_exp_fv_74_3d",
    "q_exp_cdr_74_3d",
    "q_exp_pos_cdr_74_3d",
    "q_exp_neg_cdr_74_3d",
    "q_exp_fv_60_3d",
    "q_exp_cdr_60_3d",
    "esp3d_pos_fv_74",
    "esp3d_neg_fv_74",
    "esp3d_pos_cdr_74",
    "esp3d_neg_cdr_74",
    "esp3d_net_fv_74",
    "esp3d_net_cdr_74",
    "esp3d_cdr_minus_fr_74",
    "esp3d_std_74",
    "esp3d_span_74",
    "esp3d_bipolar_74",
    "esp3d_pos_fv_60",
    "esp3d_neg_fv_60",
    "esp3d_pos_cdr_60",
    "esp3d_neg_cdr_60",
    "esp3d_net_fv_60",
    "esp3d_net_cdr_60",
    "scm3d_pos_fv_74",
    "scm3d_neg_fv_74",
    "scm3d_pos_cdr_74",
    "scm3d_neg_cdr_74",
    "scm3d_pos_fv_60",
    "scm3d_neg_fv_60",
    "patch3d_pos_largest_74",
    "patch3d_neg_largest_74",
    "patch3d_pos_largest_60",
    "patch3d_neg_largest_60",
    "dipole3d_mag_74",
    "dipole3d_vh_vl_74",
    "dipole3d_fr_cdr_74",
    "dipole3d_exp_fr_cdr_74",
    "dipole3d_to_q_74",
    "quadrupole3d_fr_cdr_74",
    "dipole3d_mag_60",
    "dipole3d_fr_cdr_60",
    "dipole3d_exp_fr_cdr_60",
    "core3d_buried_ww_oct",
    "core3d_buried_frac",
    "core3d_hydro_frustration",
    "iface3d_vh_vl_contacts",
    "iface3d_vh_vl_bsa",
    "salt_bridges_3d",
    "h3_protrusion_3d",
    "zs_hic_3d",
    "zs_pr_3d",
    "zs_acsins_74_3d",
    "zs_acsins_60_3d",
    "zs_tm_3d",
)

ZS_SURFACE_MAP: dict[str, tuple[str, str]] = {
    "HIC": ("zs_hic_seq", "zs_hic_3d"),
    "PR_CHO": ("zs_pr_seq", "zs_pr_3d"),
    "AC-SINS_pH7.4": ("zs_acsins_74_seq", "zs_acsins_74_3d"),
}

PHYS_ALPHAS: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
LM_ALPHAS: tuple[float, ...] = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
ZS_WEIGHT_GRID: tuple[float, ...] = (0.0, 0.15, 0.30, 0.50, 0.70, 1.0)
GATE_GRID: tuple[float, ...] = tuple(float(x) for x in np.linspace(0.0, 1.0, 21))

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
FOLD_CANDIDATE_COLS = (
    "hierarchical_cluster_IgG_isotype_stratified_fold",
    "hierarchical_cluster_fold",
    "fold",
)


def _clean_seq(seq: str) -> str:
    s = re.sub(r"[^A-Z]", "", str(seq).upper().strip())
    cleaned = "".join(ch for ch in s if ch in AA20)
    return cleaned if cleaned else "A"


def _score_pdb_worker(pdb_path_str: str) -> list[float] | None:
    try:
        feats = score_antibody_3d(pdb_path_str)
        return [float(feats.get(c, np.nan)) for c in PHYS_3D_COLS]
    except (OSError, ValueError, KeyError, RuntimeError):
        return None


def _default_pdb_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("THERMOAB_PDB_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.exists():
            dirs.append(p)
    # Locate repo-root data/structures/AntiBodyBuilder3 relative to this file:
    # models/thermoab_gate_3d/src/thermoab_gate_3d/model.py -> parents[4] == repo root
    repo_root = Path(__file__).resolve().parents[4]
    abb3_root = repo_root / "data" / "structures" / "AntiBodyBuilder3"
    if abb3_root.exists():
        for sub in sorted(abb3_root.iterdir()):
            if sub.is_dir():
                dirs.append(sub)
        dirs.append(abb3_root)
    return dirs


def _index_pdb_files(pdb_dirs: Sequence[Path]) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for d in pdb_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.pdb")):
            index.setdefault(p.stem, p)
    return index


class ThermoAbGate3DModel(BaseModel):
    """Fv-only Track A ThermoAb-Gate-3D developability model.

    Features:
      - 116 1D sequence biophysical descriptors (pure-Python AHo CDR segmentation,
        Henderson-Hasselbalch charge/pI, CALVADOS-2 & Wimley-White patches).
      - 115 3D structural biophysical descriptors computed directly from the
        official AntiBodyBuilder3 Fv PDB structures (Shrake-Rupley SASA, ASP,
        SAP3D, Debye-Huckel ESP3D, and signed FR->CDR 3D axial dipole), with
        graceful training-only fallback when a structure is absent.
      - 1,920D region-pooled frozen AbLang2-paired embeddings (seq + VH + VL + CDR).

    Training:
      - Strictly fold-internal nested CV selects Ridge regularization, zero-shot
        physical anchor weight, and convex Physics Gate weight g_phys in [0, 1]
        for each property independently with zero test leakage.
    """

    def __init__(
        self, pdb_dirs: Sequence[Path] | None = None, batch_size: int = 32
    ) -> None:
        self.pdb_dirs = list(pdb_dirs) if pdb_dirs is not None else _default_pdb_dirs()
        self.batch_size = batch_size
        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else (
                "mps"
                if getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available()
                else "cpu"
            )
        )
        self._ablang = None

    def _init_ablang2(self) -> None:
        if self._ablang is not None:
            return
        self._ablang = ablang2.pretrained(
            model_to_use="ablang2-paired",
            random_init=False,
            ncpu=1,
            device=str(self.device),
        )
        self._ablang.AbLang.eval()

    def _extract_physics(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Compute 1D sequence and 3D ABB3 biophysical matrices."""
        n = len(df)
        vhs = [_clean_seq(s) for s in df["vh_protein_sequence"].tolist()]
        vls = [_clean_seq(s) for s in df["vl_protein_sequence"].tolist()]
        names = (
            df["antibody_name"].astype(str).tolist()
            if "antibody_name" in df.columns
            else [f"ab_{i}" for i in range(n)]
        )

        # 1D sequence physics (pure Python, <1 ms/Ab)
        X_seq = np.zeros((n, len(SEQ_PHYS_COLS)), dtype=np.float64)
        zs_seq_cols: dict[str, np.ndarray] = {
            k: np.full(n, np.nan, dtype=np.float64) for k, _ in ZS_SURFACE_MAP.values()
        }
        for i, (vh, vl) in enumerate(zip(vhs, vls)):
            prof = score_antibody_seq(vh, vl)
            X_seq[i] = [float(prof[c]) for c in SEQ_PHYS_COLS]
            for zs_k, zs_arr in zs_seq_cols.items():
                zs_arr[i] = float(prof[zs_k])

        # 3D ABB3 structural physics (parallel across up to 4 CPU workers)
        pdb_index = _index_pdb_files(self.pdb_dirs)
        X_3d = np.full((n, len(PHYS_3D_COLS)), np.nan, dtype=np.float64)
        tasks: list[tuple[int, str]] = []
        for i, ab_name in enumerate(names):
            pdb_p = pdb_index.get(ab_name)
            if pdb_p is not None:
                tasks.append((i, str(pdb_p)))

        if tasks:
            n_workers = min(4, os.cpu_count() or 1)
            if n_workers > 1 and len(tasks) >= 8:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    results = list(pool.map(_score_pdb_worker, [t[1] for t in tasks]))
            else:
                results = [_score_pdb_worker(t[1]) for t in tasks]
            for (row_idx, _), vals in zip(tasks, results):
                if vals is not None:
                    X_3d[row_idx] = vals

        zs_3d_idx = {col: PHYS_3D_COLS.index(col) for _, col in ZS_SURFACE_MAP.values()}
        zs_3d_cols: dict[str, np.ndarray] = {
            col: X_3d[:, idx].copy() for col, idx in zs_3d_idx.items()
        }
        X_phys = np.hstack([X_seq, X_3d])
        return X_phys, zs_seq_cols, zs_3d_cols

    def _extract_ablang2(self, df: pd.DataFrame) -> np.ndarray:
        """Compute 1,920D region-pooled AbLang2-paired embeddings [seq, VH, VL, CDR]."""
        self._init_ablang2()
        ab = self._ablang
        model = ab.AbLang
        tokenizer = ab.tokenizer
        aa_to_tok = tokenizer.aa_to_token

        vhs = [_clean_seq(s) for s in df["vh_protein_sequence"].tolist()]
        vls = [_clean_seq(s) for s in df["vl_protein_sequence"].tolist()]
        seqs = [[h, l] for h, l in zip(vhs, vls)]
        n = len(seqs)

        # Global paired sequence representation
        seq_emb = np.asarray(
            ab(seqs, mode="seqcoding", batch_size=self.batch_size), dtype=np.float32
        )
        dim = seq_emb.shape[1]

        vh_emb = np.zeros((n, dim), dtype=np.float32)
        vl_emb = np.zeros((n, dim), dtype=np.float32)
        cdr_emb = np.zeros((n, dim), dtype=np.float32)

        # Batched residue hidden states (0.00e+00 parity with unbatched forward pass)
        for start in range(0, n, self.batch_size):
            batch_seqs = seqs[start : start + self.batch_size]
            toks = tokenizer(
                batch_seqs, pad=True, w_extra_tkns=True, device=str(self.device)
            )
            with torch.no_grad():
                reps = model.AbRep(toks).last_hidden_states.float().cpu().numpy()
            toks_cpu = toks.cpu().tolist()

            for bi, (h, l) in enumerate(batch_seqs):
                idx = start + bi
                rh = segment_vh(h)
                rl = segment_vl(l)
                cm_h = np.array(rh.cdr_mask(), dtype=bool)
                cm_l = np.array(rl.cdr_mask(), dtype=bool)

                t_list = toks_cpu[bi]
                h_ids = [aa_to_tok.get(aa, aa_to_tok.get("X", 20)) for aa in h]
                l_ids = [aa_to_tok.get(aa, aa_to_tok.get("X", 20)) for aa in l]
                h_start = next(
                    (
                        k
                        for k in range(len(t_list) - len(h_ids) + 1)
                        if t_list[k : k + len(h_ids)] == h_ids
                    ),
                    1,
                )
                l_start = next(
                    (
                        k
                        for k in range(
                            h_start + len(h_ids), len(t_list) - len(l_ids) + 1
                        )
                        if t_list[k : k + len(l_ids)] == l_ids
                    ),
                    h_start + len(h_ids) + 1,
                )

                rep_h = reps[bi, h_start : h_start + len(h)]
                rep_l = reps[bi, l_start : l_start + len(l)]
                vh_emb[idx] = rep_h.mean(axis=0)
                vl_emb[idx] = rep_l.mean(axis=0)
                cdr_parts = []
                if cm_h.any():
                    cdr_parts.append(rep_h[cm_h])
                if cm_l.any():
                    cdr_parts.append(rep_l[cm_l])
                cdr_emb[idx] = (
                    np.concatenate(cdr_parts, axis=0).mean(axis=0)
                    if cdr_parts
                    else np.concatenate([rep_h, rep_l], axis=0).mean(axis=0)
                )

        return np.hstack([seq_emb, vh_emb, vl_emb, cdr_emb]).astype(np.float64)

    @staticmethod
    def _resolve_inner_groups(
        df: pd.DataFrame, valid_mask: np.ndarray, seed: int
    ) -> np.ndarray:
        """Select strictly fold-internal groups for nested hyperparameter & gate tuning."""
        n_valid = int(valid_mask.sum())
        for col in FOLD_CANDIDATE_COLS:
            if col in df.columns:
                vals = df.loc[valid_mask, col]
                if vals.notna().all() and vals.nunique() >= 2:
                    return vals.to_numpy()
        n_splits = min(4, max(2, n_valid // 10))
        groups = np.zeros(n_valid, dtype=int)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold_idx, (_, val_idx) in enumerate(kf.split(np.arange(n_valid))):
            groups[val_idx] = fold_idx
        return groups

    @staticmethod
    def _fit_zs_imputation(
        zs_seq: np.ndarray,
        zs_3d: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Fit training-only 1D->3D zero-shot fallback parameters (zero test leakage)."""
        valid_1d = np.isfinite(zs_seq)
        mu_1d = float(np.mean(zs_seq[valid_1d])) if valid_1d.any() else 0.0
        sd_1d = float(np.std(zs_seq[valid_1d]) + 1e-8) if valid_1d.any() else 1.0

        valid_3d = np.isfinite(zs_3d)
        if valid_3d.sum() >= 4:
            mu_3d = float(np.mean(zs_3d[valid_3d]))
            sd_3d = float(np.std(zs_3d[valid_3d]) + 1e-8)
            use_3d = True
        else:
            mu_3d, sd_3d, use_3d = mu_1d, sd_1d, False

        stats = {
            "mu_1d": mu_1d,
            "sd_1d": sd_1d,
            "mu_3d": mu_3d,
            "sd_3d": sd_3d,
            "use_3d": float(use_3d),
        }
        combined = ThermoAbGate3DModel._apply_zs_imputation(zs_seq, zs_3d, stats)
        return combined, stats

    @staticmethod
    def _apply_zs_imputation(
        zs_seq: np.ndarray,
        zs_3d: np.ndarray,
        stats: dict[str, float],
    ) -> np.ndarray:
        s1 = np.where(np.isfinite(zs_seq), zs_seq, stats["mu_1d"])
        fallback = (
            stats["mu_3d"] + ((s1 - stats["mu_1d"]) / stats["sd_1d"]) * stats["sd_3d"]
        )
        if stats["use_3d"] > 0.5:
            return np.where(np.isfinite(zs_3d), zs_3d, fallback)
        return fallback

    def train(self, df: pd.DataFrame, run_dir: Path, *, seed: int = 42) -> None:
        """Train ThermoAb-Gate-3D on ALL provided samples in df."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        required = ["vh_protein_sequence", "vl_protein_sequence"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        X_phys, zs_seq_cols, zs_3d_cols = self._extract_physics(df)
        X_lm = self._extract_ablang2(df)

        fitted_models: dict[str, dict[str, object]] = {}
        gate_summary: dict[str, dict[str, float]] = {}

        for prop in PROPERTY_LIST:
            if prop not in df.columns:
                continue
            y_series = pd.to_numeric(df[prop], errors="coerce")
            valid_mask = y_series.notna().to_numpy()
            if int(valid_mask.sum()) < 8:
                continue

            y_tr = y_series.to_numpy(dtype=np.float64)[valid_mask]
            if float(np.std(y_tr)) < 1e-12:
                continue

            g_tr = self._resolve_inner_groups(df, valid_mask, seed=seed)
            Xp_tr = X_phys[valid_mask]
            Xl_tr = X_lm[valid_mask]

            # 1. Physics Ridge expert (nested inner CV alpha selection)
            phys_model, phys_in_oof, phys_alpha = _fit_ridge_nested(
                Xp_tr, y_tr, g_tr, alphas=PHYS_ALPHAS, scaler_cls=RobustScaler
            )
            p_mu = float(np.mean(phys_in_oof))
            p_sd = float(np.std(phys_in_oof) + 1e-8)
            p_in_z = (phys_in_oof - p_mu) / p_sd

            # 2. Optional zero-shot physical anchor for surface assays (training-only stats)
            zs_cfg: dict[str, object] | None = None
            w_zs_best = 0.0
            if prop in ZS_SURFACE_MAP:
                zs_seq_k, zs_3d_k = ZS_SURFACE_MAP[prop]
                z_tr, zs_imp_stats = self._fit_zs_imputation(
                    zs_seq_cols[zs_seq_k][valid_mask],
                    zs_3d_cols[zs_3d_k][valid_mask],
                )
                z_mu = float(np.mean(z_tr))
                z_sd = float(np.std(z_tr) + 1e-8)
                z_in_z = (z_tr - z_mu) / z_sd
                zs_sign = -1.0 if safe_spearman(y_tr, z_in_z) < 0.0 else 1.0
                z_in_z = zs_sign * z_in_z

                best_p_sc = -1e9
                for wz in ZS_WEIGHT_GRID:
                    sc = safe_spearman(y_tr, (1.0 - wz) * p_in_z + wz * z_in_z)
                    if np.isfinite(sc) and sc > best_p_sc:
                        best_p_sc, w_zs_best = sc, float(wz)
                p_in_z = (1.0 - w_zs_best) * p_in_z + w_zs_best * z_in_z
                zs_cfg = {
                    "seq_key": zs_seq_k,
                    "d3_key": zs_3d_k,
                    "imp_stats": zs_imp_stats,
                    "z_mu": z_mu,
                    "z_sd": z_sd,
                    "sign": zs_sign,
                    "w_zs": w_zs_best,
                }

            # 3. Frozen AbLang2-paired Ridge expert (nested inner CV alpha selection)
            lm_model, lm_in_oof, lm_alpha = _fit_ridge_nested(
                Xl_tr, y_tr, g_tr, alphas=LM_ALPHAS, scaler_cls=StandardScaler
            )
            l_mu = float(np.mean(lm_in_oof))
            l_sd = float(np.std(lm_in_oof) + 1e-8)
            l_in_z = (lm_in_oof - l_mu) / l_sd

            # 4. Strictly fold-internal convex Physics Gate g_phys in [0, 1]
            best_g, best_sc = 0.5, -1e9
            for g in GATE_GRID:
                sc = safe_spearman(y_tr, g * p_in_z + (1.0 - g) * l_in_z)
                if np.isfinite(sc) and sc > best_sc + 1e-6:
                    best_sc, best_g = sc, float(g)

            y_mean = float(np.mean(y_tr))
            y_std = float(np.std(y_tr) + 1e-8)

            fitted_models[prop] = {
                "phys_model": phys_model,
                "p_mu": p_mu,
                "p_sd": p_sd,
                "zs_cfg": zs_cfg,
                "lm_model": lm_model,
                "l_mu": l_mu,
                "l_sd": l_sd,
                "g_phys": best_g,
                "y_mean": y_mean,
                "y_std": y_std,
            }
            gate_summary[prop] = {
                "n_train": int(valid_mask.sum()),
                "phys_alpha": float(phys_alpha),
                "lm_alpha": float(lm_alpha),
                "w_zs": float(w_zs_best),
                "g_phys": float(best_g),
                "inner_oof_spearman": round(float(best_sc), 4),
            }
            print(
                f"[fit] {prop:14s}: n={int(valid_mask.sum()):3d} | g_phys={best_g:.2f} | "
                f"w_zs={w_zs_best:.2f} | alpha_p={phys_alpha:g} alpha_lm={lm_alpha:g} | "
                f"inner_rho={best_sc:+.4f}"
            )

        with open(run_dir / "models.pkl", "wb") as fh:
            pickle.dump(fitted_models, fh)
        with open(run_dir / "gate_summary.json", "w") as fh:
            json.dump(gate_summary, fh, indent=2)

    def predict(self, df: pd.DataFrame, run_dir: Path) -> pd.DataFrame:
        """Predict all trained developability properties for every antibody in df."""
        run_dir = Path(run_dir)
        models_path = run_dir / "models.pkl"
        if not models_path.exists():
            raise FileNotFoundError(f"Trained models not found: {models_path}")

        with open(models_path, "rb") as fh:
            fitted_models: dict[str, dict[str, object]] = pickle.load(fh)

        required = ["vh_protein_sequence", "vl_protein_sequence"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        X_phys, zs_seq_cols, zs_3d_cols = self._extract_physics(df)
        X_lm = self._extract_ablang2(df)

        df_out = pd.DataFrame(
            {
                "antibody_name": (
                    df["antibody_name"].astype(str).values
                    if "antibody_name" in df.columns
                    else np.array([f"ab_{i}" for i in range(len(df))], dtype=str)
                ),
                "vh_protein_sequence": df["vh_protein_sequence"].astype(str).values,
                "vl_protein_sequence": df["vl_protein_sequence"].astype(str).values,
            }
        )

        for prop, state in fitted_models.items():
            phys_model: FastRidgeModel = state["phys_model"]  # type: ignore[assignment]
            lm_model: FastRidgeModel = state["lm_model"]  # type: ignore[assignment]

            p_raw = phys_model.predict(X_phys)
            p_z = (p_raw - float(state["p_mu"])) / float(state["p_sd"])

            zs_cfg = state["zs_cfg"]
            if zs_cfg is not None:
                z_te = self._apply_zs_imputation(
                    zs_seq_cols[str(zs_cfg["seq_key"])],
                    zs_3d_cols[str(zs_cfg["d3_key"])],
                    zs_cfg["imp_stats"],  # type: ignore[arg-type]
                )
                z_z = float(zs_cfg["sign"]) * (
                    (z_te - float(zs_cfg["z_mu"])) / float(zs_cfg["z_sd"])
                )
                w_zs = float(zs_cfg["w_zs"])
                p_z = (1.0 - w_zs) * p_z + w_zs * z_z

            l_raw = lm_model.predict(X_lm)
            l_z = (l_raw - float(state["l_mu"])) / float(state["l_sd"])

            g_phys = float(state["g_phys"])
            pred_z = g_phys * p_z + (1.0 - g_phys) * l_z
            y_mean = float(state["y_mean"])
            y_std = float(state["y_std"])
            preds = y_mean + y_std * pred_z
            preds = np.where(np.isfinite(preds), preds, y_mean)
            df_out[prop] = preds

        return df_out
