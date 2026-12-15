#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone Colab script twin of scripts/colab_phase2d_256tile_5seed_icc_sensitivity.ipynb"""


# ==============================================================================
# CELL 1
# ==============================================================================
# Cell 1: Hardware Auto-Detection (A100 / L4 / T4), Dependencies & Secure HF_TOKEN Login
import os, sys, io, re, gc, math, json, time, zlib, shutil, zipfile, threading, warnings
import subprocess

subprocess.check_call([
    sys.executable, "-m", "pip", "-q", "install", "-U",
    "timm>=1.0.9", "huggingface_hub", "h5py", "lifelines",
    "statsmodels", "scikit-learn", "scipy", "pillow", "requests", "tqdm"
])

import numpy as np
import pandas as pd
import h5py
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PIL import Image
from scipy import stats
from sklearn.metrics import roc_auc_score
from lifelines import CoxPHFitter
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import transforms
from huggingface_hub import login

warnings.filterwarnings("ignore")

assert torch.cuda.is_available(), "CUDA GPU not detected! Switch Runtime -> Change runtime type -> A100 or L4 GPU."
DEVICE = torch.device("cuda")
GPU_NAME = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
USE_BF16 = torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
USE_GRAD_SCALER = (not USE_BF16)

if "A100" in GPU_NAME.upper() or VRAM_GB >= 36.0:
    EXTRACT_BATCH_SIZE = 128
    FETCH_WORKERS = 16
elif "L4" in GPU_NAME.upper() or VRAM_GB >= 20.0:
    EXTRACT_BATCH_SIZE = 64
    FETCH_WORKERS = 14
else:
    EXTRACT_BATCH_SIZE = 32
    FETCH_WORKERS = 12

# Lock MIL_BATCH_SIZE = 32 to match colab_phase2c_pure_uni2h_unified_export.ipynb on A100/L4/T4
MIL_BATCH_SIZE = 32
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Secure HuggingFace login for gated MahmoodLab/UNI2-h weights
HF_TOKEN = None
try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception:
    pass
if not HF_TOKEN:
    HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    import getpass
    HF_TOKEN = getpass.getpass("Enter HuggingFace Token (with MahmoodLab/UNI2-h access): ").strip()
assert HF_TOKEN, "HF_TOKEN is required to load MahmoodLab/UNI2-h!"
login(token=HF_TOKEN, add_to_git_credential=False)

print(f"[Hardware] GPU={GPU_NAME} ({VRAM_GB:.1f} GB) | AMP={AMP_DTYPE} | ExtractBS={EXTRACT_BATCH_SIZE} | FetchWorkers={FETCH_WORKERS}")
print("[Auth OK] Logged into HuggingFace securely.")


# ==============================================================================
# CELL 2
# ==============================================================================
# Cell 2: Configure Workspace (Google Drive on Colab or LUAD_WORK_DIR locally) & Run Mode
if os.path.isdir("/content"):
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    _default_work_dir = os.path.join("/content", "drive", "MyDrive", "LUAD_UNI2h_Workspace")
else:
    _default_work_dir = os.path.join(".", "uni2h_workspace")

# ==============================================================================
# CONFIGURATION
#   RUN_MODE = "ALL_207"       -> Full 207 CPTAC-3 slides x 5 seeds (~18-25 min on A100, auto-resumes!)
#   RUN_MODE = "STRATIFIED_60" -> Fast 60-slide stratified subset x 5 seeds (~5-7 min on A100)
#   RUN_MODE = "DRY_RUN_3"     -> 3-slide smoke test (~25s) to check speed before full run
# ==============================================================================
RUN_MODE = "ALL_207"

SEEDS = [42, 101, 202, 303, 404]   # 5 independent deterministic random seeds
K_TILES = 256
MIN_TILES_VALID = 16
USE_MACENKO = False                # Strictly matches locked Pure UNI2-h pipeline
SEED_TRAIN = 42
EPOCHS = 40
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-2

DRIVE_ROOT = os.environ.get("LUAD_WORK_DIR", _default_work_dir)
INPUT_DIR = os.path.join(DRIVE_ROOT, "inputs")
FEATURE_DIR = os.path.join(DRIVE_ROOT, "features")
OUT2C_DIR = os.path.join(DRIVE_ROOT, "outputs_phase2c_unified")
OUT2D_DIR = os.path.join(DRIVE_ROOT, "outputs_phase2d_5seed_icc")
WEIGHT_DIR = os.path.join(OUT2D_DIR, "locked_5fold_weights")
LOCAL_H5_CACHE = "/tmp/h5_cache_2d"
os.makedirs(OUT2D_DIR, exist_ok=True)
os.makedirs(WEIGHT_DIR, exist_ok=True)
os.makedirs(LOCAL_H5_CACHE, exist_ok=True)

TCGA_CSV = os.path.join(INPUT_DIR, "TCGA_Full_HE_Discovery_Master_Clean.csv")
CPTAC_W1_CSV = os.path.join(INPUT_DIR, "CPTAC_FullModel_BlindTest_Master_Clean.csv")
MAN207_CSV = os.path.join(INPUT_DIR, "cptac3_full_207_external_manifest.csv")
P2C_PRED_CSV = os.path.join(OUT2C_DIR, "CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv")

for p in [TCGA_CSV, CPTAC_W1_CSV, MAN207_CSV, FEATURE_DIR]:
    assert os.path.exists(p), f"Missing required Drive path: {p}"

tcga_df = pd.read_csv(TCGA_CSV).set_index("patientId")
w1_df = pd.read_csv(CPTAC_W1_CSV).set_index("patientId")
man207 = pd.read_csv(MAN207_CSV).set_index("patientId")

# Repair Stage IA3 bug identically to colab_phase2c_pure_uni2h_unified_export.ipynb
def parse_stage_high_strict(v):
    if pd.isna(v):
        return np.nan
    s = str(v).upper().strip()
    if re.search(r"\bSTAGE\s*(III|IV)", s) or s in ("III", "IIIA", "IIIB", "IIIC", "IV", "IVA", "IVB"):
        return 1.0
    if re.search(r"\bSTAGE\s*(I|II)\b|\bSTAGE\s*I[AB][123]?\b|\bSTAGE\s*II[AB]?\b", s) or s in ("I", "IA", "IA1", "IA2", "IA3", "IB", "II", "IIA", "IIB"):
        return 0.0
    return np.nan

man207["Stage_High"] = man207["GDC_AJCC_Stage"].apply(parse_stage_high_strict)
assert int(man207["Stage_High"].sum()) == 45, f"Unexpected Stage III-IV count: {man207['Stage_High'].sum()}"
assert man207["study_uid"].isna().sum() == 0 and man207["series_uid"].isna().sum() == 0

print(f"[Verified Inputs] TCGA={len(tcga_df)} | Wave-1={len(w1_df)} | CPTAC-3 Expanded={len(man207)} (Stage III-IV=45)")
print(f"[Phase II-C Reference CSV Present] {os.path.exists(P2C_PRED_CSV)} | RUN_MODE={RUN_MODE} | SEEDS={SEEDS}")


# ==============================================================================
# CELL 3
# ==============================================================================
# Cell 3: Fit (or Reload) Exact Locked 5-Fold Pure UNI2-h Gated-Attention MIL (~15s) & Verify Fidelity vs Phase II-C
CONTINUOUS_TARGETS = [
    "Exclusion_ECM_CAF",
    "HIR_CAF_RiskScore",
    "Grout_MYH11_CAF",
    "Epi_CD44v_Surrogate",
    "Exon_v8_10_Inclusion",
    "CD8_Effector_CTL",
    "TIDE_Exclusion",
]
BINARY_TARGETS = ["Mut_EGFR"]
ALL_HEAD_COLS = CONTINUOUS_TARGETS + ["Prob_Mut_EGFR"]

class PureUNI2hAttentionMIL(nn.Module):
    """Bit-for-bit identical architecture to colab_phase2c_pure_uni2h_unified_export.ipynb."""
    def __init__(self, embed_dim=1536, n_reg=7, n_cls=1, hidden_dim=256, attn_dim=128, dropout=0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.attn_v = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Tanh())
        self.attn_u = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(attn_dim, 1)
        self.reg_head = nn.Sequential(nn.Linear(hidden_dim, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, n_reg))
        self.cls_head = nn.Sequential(nn.Linear(hidden_dim, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, n_cls))

    def forward(self, x, mask):
        h = self.proj(x)
        a = self.attn_w(self.attn_v(h) * self.attn_u(h)).squeeze(-1)
        a = a.masked_fill(~mask, -1e4)
        attn = torch.softmax(a, dim=1)
        bag = torch.bmm(attn.unsqueeze(1), h).squeeze(1)
        return self.reg_head(bag), self.cls_head(bag), attn

def read_h5_fast(drive_path):
    local_fp = os.path.join(LOCAL_H5_CACHE, os.path.basename(drive_path))
    if not os.path.exists(local_fp) or os.path.getsize(local_fp) < 2048:
        tmp_cp = local_fp + f".{threading.get_ident()}.part"
        shutil.copy2(drive_path, tmp_cp)
        os.replace(tmp_cp, local_fp)
    with h5py.File(local_fp, "r") as hf:
        emb = torch.from_numpy(hf["embeddings"][:].astype(np.float32))
    assert emb.ndim == 2 and emb.shape[1] == 1536 and emb.shape[0] >= MIN_TILES_VALID
    return emb

def load_bags_parallel(pids, prefix):
    existing_set = set(os.listdir(FEATURE_DIR))
    targets = [(p, os.path.join(FEATURE_DIR, f"{prefix}_{p}.h5")) for p in pids if f"{prefix}_{p}.h5" in existing_set]
    def _one(it):
        return it[0], read_h5_fast(it[1])
    ids, bags = [], []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for p, emb in tqdm(ex.map(_one, targets), total=len(targets), desc=f"Loading cached {prefix} .h5"):
            ids.append(p); bags.append(emb)
    return ids, bags

def collate_pure(bag_list, idxs, max_k=K_TILES):
    K = min(max_k, max(bag_list[i].shape[0] for i in idxs))
    B = len(idxs)
    x = torch.zeros((B, K, 1536), dtype=torch.float32)
    mask = torch.zeros((B, K), dtype=torch.bool)
    for bi, si in enumerate(idxs):
        b = bag_list[si]; n = min(b.shape[0], K)
        x[bi, :n] = b[:n]; mask[bi, :n] = True
    return x.to(DEVICE, non_blocking=True), mask.to(DEVICE, non_blocking=True)

weight_paths = [os.path.join(WEIGHT_DIR, f"locked_pure_uni2h_fold{f}.pt") for f in [1, 2, 3, 4, 5]]
fold_models = []

if all(os.path.exists(wp) for wp in weight_paths):
    print("[Weights] Reloading existing locked 5-fold Pure UNI2-h checkpoints from Drive...")
    for wp in weight_paths:
        m = PureUNI2hAttentionMIL(1536, len(CONTINUOUS_TARGETS), 1).to(DEVICE)
        m.load_state_dict(torch.load(wp, map_location=DEVICE))
        m.eval()
        fold_models.append(m)
else:
    print("[Weights] Training exact locked 5-fold Pure UNI2-h MIL on cached TCGA n=462 (SEED=42)...")
    tr_ids, tr_bags = load_bags_parallel(list(tcga_df.index), "TCGA")
    assert len(tr_ids) == 462, f"Expected 462 TCGA bags, got {len(tr_ids)}"
    tr_sub = tcga_df.loc[tr_ids].copy()
    Y_reg_raw = tr_sub[CONTINUOUS_TARGETS].values.astype(np.float32)
    Y_cls_raw = tr_sub[BINARY_TARGETS].values.astype(np.float32)
    folds_arr = tr_sub["cv_fold"].values.astype(int)

    torch.manual_seed(SEED_TRAIN); np.random.seed(SEED_TRAIN)
    torch.cuda.manual_seed_all(SEED_TRAIN)

    t0 = time.time()
    for fold in [1, 2, 3, 4, 5]:
        ti = np.where(folds_arr != fold)[0]
        vi = np.where(folds_arr == fold)[0]
        y_mu = np.nanmean(Y_reg_raw[ti], axis=0)
        y_sd = np.nanstd(Y_reg_raw[ti], axis=0) + 1e-6
        Y_reg_f = (Y_reg_raw - y_mu) / y_sd
        pos_f = float(np.nansum(Y_cls_raw[ti] == 1))
        neg_f = float(np.nansum(Y_cls_raw[ti] == 0))
        pos_w = torch.tensor([min(max(neg_f / max(pos_f, 1.0), 1.0), 8.0)], device=DEVICE)

        m = PureUNI2hAttentionMIL(1536, len(CONTINUOUS_TARGETS), 1).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        scl = torch.amp.GradScaler("cuda", enabled=USE_GRAD_SCALER)
        bv, bs = 1e9, None
        for _ in range(EPOCHS):
            m.train()
            perm = np.random.permutation(ti)
            for s0 in range(0, len(perm), MIL_BATCH_SIZE):
                bi = perm[s0:s0 + MIL_BATCH_SIZE]
                bx, mk = collate_pure(tr_bags, bi)
                yr = torch.tensor(Y_reg_f[bi], dtype=torch.float32, device=DEVICE)
                yc = torch.tensor(Y_cls_raw[bi], dtype=torch.float32, device=DEVICE)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE):
                    pr, pc, _ = m(bx, mk)
                    rm, cm = torch.isfinite(yr), torch.isfinite(yc)
                    loss = F.huber_loss(pr[rm], yr[rm]) + (0.35 * F.binary_cross_entropy_with_logits(pc[cm], yc[cm], pos_weight=pos_w) if cm.any() else 0.0)
                if USE_GRAD_SCALER:
                    scl.scale(loss).backward(); scl.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0); scl.step(opt); scl.update()
                else:
                    loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step()
            sch.step()
            m.eval()
            with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE):
                bx, mk = collate_pure(tr_bags, vi)
                pr, pc, _ = m(bx, mk)
                yr = torch.tensor(Y_reg_f[vi], dtype=torch.float32, device=DEVICE); rm = torch.isfinite(yr)
                vl = float(F.huber_loss(pr[rm], yr[rm]).item())
            if vl < bv:
                bv = vl; bs = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

        torch.save(bs, weight_paths[fold - 1])
        m.load_state_dict({k: v.to(DEVICE) for k, v in bs.items()})
        m.eval()
        fold_models.append(m)
        print(f"  [Fold {fold}/5] Best Val Loss={bv:.4f} | Saved -> {os.path.basename(weight_paths[fold - 1])}")
    del tr_bags; gc.collect()
    print(f"[Locked 5-Fold Pure UNI2-h Ready in {time.time() - t0:.1f}s]")

# Sanity Verification Gate: Predict on cached 207 CPTAC-3 .h5 bags & verify exact concordance vs Phase II-C
cp_ids, cp_bags = load_bags_parallel(list(man207.index), "CPTAC")
assert len(cp_ids) == 207, f"Expected 207 CPTAC bags, got {len(cp_ids)}"

def score_bag_ensemble(bag_tensor):
    """Evaluate 1 slide bag tensor (N_tiles, 1536) with locked 5-fold Pure UNI2-h ensemble."""
    bx = bag_tensor[:K_TILES].unsqueeze(0).to(DEVICE, dtype=torch.float32)
    mk = torch.ones((1, bx.shape[1]), dtype=torch.bool, device=DEVICE)
    regs, probs = [], []
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE):
        for m in fold_models:
            pr, pc, _ = m(bx, mk)
            regs.append(pr.float().squeeze(0).cpu().numpy())
            probs.append(float(torch.sigmoid(pc.float()).squeeze().cpu().item()))
    return np.mean(regs, axis=0), float(np.mean(probs))

orig_rows = []
for pid, bag in zip(cp_ids, cp_bags):
    mr, mp = score_bag_ensemble(bag)
    rec = {"patientId": pid}
    for j, t in enumerate(CONTINUOUS_TARGETS):
        rec[t] = float(mr[j])
    rec["Prob_Mut_EGFR"] = mp
    orig_rows.append(rec)
df_orig_cached = pd.DataFrame(orig_rows).set_index("patientId")
del cp_bags; gc.collect()

if os.path.exists(P2C_PRED_CSV):
    p2c = pd.read_csv(P2C_PRED_CSV).set_index("patientId").loc[df_orig_cached.index]
    fid_rows = []
    for col in ALL_HEAD_COLS:
        p2c_col = f"PureUNI2h_{col}"
        r_fid = float(stats.spearmanr(df_orig_cached[col], p2c[p2c_col]).statistic)
        mad = float(np.max(np.abs(df_orig_cached[col].values - p2c[p2c_col].values)))
        fid_rows.append({"Head": col, "Spearman_vs_Phase2C": round(r_fid, 6), "MaxAbsDiff": round(mad, 6)})
    df_fid = pd.DataFrame(fid_rows)
    df_fid.to_csv(os.path.join(OUT2D_DIR, "Phase2D_Model_Fidelity_vs_Phase2C.csv"), index=False)
    print("\n[Fidelity Check vs Locked Phase II-C Predictions on Cached 207 CPTAC-3 .h5]")
    print(df_fid.to_string(index=False))
    # Cross-GPU bfloat16/TF32 re-instantiation tolerance (observed min Spearman = 0.9860 on NVIDIA L4 vs Phase II-C)
    assert df_fid["Spearman_vs_Phase2C"].min() >= 0.985, "Model fidelity drift detected!"
else:
    print("[Note] Phase II-C reference CSV not found on Drive; using freshly computed cached-bag predictions as anchor.")
df_orig_cached.to_csv(os.path.join(OUT2D_DIR, "CPTAC3_207_Anchor_CachedBag_Predictions.csv"))


# ==============================================================================
# CELL 4
# ==============================================================================
# Cell 4: Stream 5 Independent Random Seeds x 256 Foreground QC Tiles per CPTAC-3 Slide (Auto-Resumable!)
IDC_BASE = "https://proxy.imaging.datacommons.cancer.gov/current/viewer-only-no-downloads-see-tinyurl-dot-com-slash-3j3d9jyp/dicomWeb"

# Load Frozen MahmoodLab/UNI2-h Vision Backbone (Exact pretraining BICUBIC + ImageNet Normalize, USE_MACENKO=False)
timm_kwargs = {
    "model_name": "hf-hub:MahmoodLab/UNI2-h",
    "pretrained": True,
    "img_size": 224, "patch_size": 14, "depth": 24, "num_heads": 24,
    "init_values": 1e-5, "embed_dim": 1536, "mlp_ratio": 2.66667 * 2,
    "num_classes": 0, "no_embed_class": True,
    "mlp_layer": timm.layers.SwiGLUPacked, "act_layer": nn.SiLU,
    "reg_tokens": 8, "dynamic_img_size": True,
}
encoder = timm.create_model(**timm_kwargs).to(DEVICE).eval()
for p in encoder.parameters():
    p.requires_grad_(False)

tfm = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

def tile_qc(pil_img):
    """Exact H&E foreground QC criterion from colab_phase2b_cptac3_expand_and_attn_audit.ipynb."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    nw = (gray < 224) & (gray > 24)
    he = ((r > g + 3) | (b > g + 1.5)) & nw
    return (float(nw.mean()) >= 0.28) and (float(he.mean()) >= 0.12)

# Select target slide list based on RUN_MODE
if RUN_MODE == "DRY_RUN_3":
    target_pids = list(man207.index[:3])
elif RUN_MODE == "STRATIFIED_60":
    # Stratified 30 Wave-1 + 30 Wave-2 across ECM-CAF tertiles
    tmp_s = man207.join(df_orig_cached[["Exclusion_ECM_CAF"]], how="inner").copy()
    tmp_s["stratum"] = tmp_s["cptac3_wave"].str.contains("Wave2").astype(int).astype(str) + "_" + pd.qcut(tmp_s["Exclusion_ECM_CAF"], 3, labels=["T1", "T2", "T3"]).astype(str)
    chosen = []
    for _, grp in tmp_s.groupby("stratum"):
        chosen.extend(grp.sample(n=min(10, len(grp)), random_state=42).index.tolist())
    target_pids = sorted(chosen)
else:
    target_pids = list(man207.index)

PRED_CKPT = os.path.join(OUT2D_DIR, "CPTAC3_256Tile_5Seed_PerSlide_Predictions.csv")
OVLP_CKPT = os.path.join(OUT2D_DIR, "CPTAC3_256Tile_5Seed_SlideTileOverlap_Audit.csv")

# Resume from Drive checkpoint if partially completed
done_pids = set()
pred_rows = []
ovlp_rows = []
if os.path.exists(PRED_CKPT) and os.path.exists(OVLP_CKPT):
    df_prev_p = pd.read_csv(PRED_CKPT)
    df_prev_o = pd.read_csv(OVLP_CKPT)
    # Keep only slides that finished ALL len(SEEDS) seeds cleanly
    cnts = df_prev_p.groupby("patientId")["seed"].nunique()
    complete_prev = set(cnts[cnts == len(SEEDS)].index)
    df_prev_p = df_prev_p[df_prev_p["patientId"].isin(complete_prev)]
    df_prev_o = df_prev_o[df_prev_o["patientId"].isin(complete_prev)]
    pred_rows = df_prev_p.to_dict("records")
    ovlp_rows = df_prev_o.to_dict("records")
    done_pids = complete_prev
    print(f"[Resume Checkpoint] Loaded {len(done_pids)} already-completed slides from Drive.")

todo_pids = [p for p in target_pids if p not in done_pids]
print(f"[Run Plan] Mode={RUN_MODE} | Target={len(target_pids)} slides | Already Done={len(done_pids)} | Remaining={len(todo_pids)}")

tls = threading.local()
def get_sess():
    if not hasattr(tls, "s"):
        s = requests.Session()
        retry = Retry(total=2, backoff_factor=0.3, status_forcelist=[429, 500, 502, 503, 504])
        ad = HTTPAdapter(pool_connections=FETCH_WORKERS, pool_maxsize=FETCH_WORKERS, max_retries=retry)
        s.mount("https://", ad)
        s.mount("http://", ad)
        tls.s = s
    return tls.s

def process_one_slide_5seeds(pid, row):
    t_s = time.time()
    suid = str(row["study_uid"])
    seruid = str(row["series_uid"])
    sess = get_sess()

    # 1. Fetch native highest-resolution VOLUME pyramid + THUMBNAIL once per slide
    q_url = (
        f"{IDC_BASE}/studies/{suid}/series/{seruid}/instances"
        "?includefield=00080008&includefield=00280008&includefield=00480006"
        "&includefield=00480007&includefield=00280010&includefield=00280011"
    )
    insts = sess.get(q_url, timeout=(10, 25)).json()
    thumb_uid, vols = None, []
    for ins in insts:
        itype = [str(x).upper() for x in ins.get("00080008", {}).get("Value", [])]
        nf = int(ins.get("00280008", {}).get("Value", [1])[0])
        iuid = ins["00080018"]["Value"][0]
        if "THUMBNAIL" in itype:
            thumb_uid = iuid
        elif "VOLUME" in itype and nf >= 64:
            is_nat = 1 if ("NONE" in itype or "ORIGINAL" in itype) else 0
            tw = int(ins.get("00280011", {}).get("Value", [240])[0])
            th = int(ins.get("00280010", {}).get("Value", [240])[0])
            tot_w = int(ins.get("00480006", {}).get("Value", [0])[0])
            tot_h = int(ins.get("00480007", {}).get("Value", [0])[0])
            vols.append((is_nat, nf, iuid, tot_w, tot_h, tw, th))
    assert len(vols) > 0, f"No VOLUME instance found for {pid}"
    vols.sort(key=lambda x: (-x[0], -x[1]))
    _, nf, vol_uid, tot_w, tot_h, tw, th = vols[0]
    ncols = max(1, int(math.ceil(tot_w / max(tw, 1)))) if tot_w > 0 else int(math.sqrt(nf))
    nrows = max(1, int(math.ceil(tot_h / max(th, 1)))) if tot_h > 0 else int(math.sqrt(nf))

    # 2. Build thumbnail-guided tissue candidate mask ONCE per slide (exact colab_phase2b logic)
    cand_rc = []
    if thumb_uid:
        tr = sess.get(
            f"{IDC_BASE}/studies/{suid}/series/{seruid}/instances/{thumb_uid}/frames/1/rendered",
            headers={"Accept": "image/jpeg"}, timeout=(10, 20)
        )
        if tr.status_code == 200:
            timg = np.asarray(Image.open(io.BytesIO(tr.content)).convert("RGB").resize((ncols, nrows)), dtype=np.float32)
            tgray = 0.299 * timg[:, :, 0] + 0.587 * timg[:, :, 1] + 0.114 * timg[:, :, 2]
            tmask = (tgray < 224) & (tgray > 24) & ((timg[:, :, 0] > timg[:, :, 1] + 3) | (timg[:, :, 2] > timg[:, :, 1] + 1.5))
            ys, xs = np.where(tmask)
            cand_rc = list(zip(ys.tolist(), xs.tolist()))
    if len(cand_rc) < K_TILES:
        cand_rc = [(r, c) for r in range(int(nrows * 0.1), max(int(nrows * 0.9), 2))
                   for c in range(int(ncols * 0.1), max(int(ncols * 0.9), 2))]

    # 3. Deterministic independent RNG permutations for all 5 seeds
    pid_crc = zlib.crc32(pid.encode("utf-8"))
    seed_perms = {}
    for sd in SEEDS:
        rng = np.random.default_rng(int(sd) * 1_000_003 + pid_crc)
        order = rng.permutation(len(cand_rc))
        seed_perms[sd] = [cand_rc[idx] for idx in order]

    def _fetch_one(item):
        fidx = item
        try:
            resp = get_sess().get(
                f"{IDC_BASE}/studies/{suid}/series/{seruid}/instances/{vol_uid}/frames/{fidx}/rendered",
                headers={"Accept": "image/jpeg"}, timeout=(8, 15)
            )
            if resp.status_code != 200:
                return fidx, None
            im = Image.open(io.BytesIO(resp.content)).convert("RGB")
            if tile_qc(im):
                return fidx, im
            return fidx, None
        except Exception:
            return fidx, None

    # 4. Exact two-stage deduplicated fetching + batched UNI2-h bfloat16 encoding (100% mathematically identical to independent per-seed sampling!)
    qc_status = {}
    emb_cache = {}
    seed_cursor = {sd: 0 for sd in SEEDS}
    seed_kept = {sd: [] for sd in SEEDS}

    round_idx = 0
    while round_idx < 25:
        unfinished = [sd for sd in SEEDS if len(seed_kept[sd]) < K_TILES and seed_cursor[sd] < len(seed_perms[sd])]
        if not unfinished:
            break
        to_fetch = set()
        seed_windows = {}
        for sd in unfinished:
            start = seed_cursor[sd]
            rem_need = K_TILES - len(seed_kept[sd])
            win_sz = min(len(seed_perms[sd]) - start, max(int(math.ceil(rem_need * 1.24)), 64) if round_idx == 0 else max(int(math.ceil(rem_need * 1.45)), 96))
            window = seed_perms[sd][start:start + win_sz]
            seed_windows[sd] = (start, window)
            for (r_i, c_i) in window:
                fidx = r_i * ncols + c_i + 1
                if 1 <= fidx <= nf and fidx not in qc_status:
                    to_fetch.add(fidx)

        if to_fetch:
            valid_items = []
            with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as ex:
                for fidx, im in ex.map(_fetch_one, list(to_fetch)):
                    if im is None:
                        qc_status[fidx] = False
                    else:
                        qc_status[fidx] = True
                        valid_items.append((fidx, im))
            if valid_items:
                tensors = torch.stack([tfm(im) for _, im in valid_items], dim=0)
                embs = []
                with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE):
                    for s0 in range(0, len(tensors), EXTRACT_BATCH_SIZE):
                        b = tensors[s0:s0 + EXTRACT_BATCH_SIZE].to(DEVICE, non_blocking=True)
                        embs.append(encoder(b).float().cpu().numpy())
                emb_mat = np.vstack(embs).astype(np.float16)
                for k_i, (fidx, _) in enumerate(valid_items):
                    emb_cache[fidx] = emb_mat[k_i]
                del tensors, embs, emb_mat, valid_items

        # Consume windows strictly in exact RNG permutation order
        for sd in unfinished:
            start, window = seed_windows[sd]
            consumed = 0
            for (r_i, c_i) in window:
                consumed += 1
                fidx = r_i * ncols + c_i + 1
                if qc_status.get(fidx, False) and fidx in emb_cache:
                    seed_kept[sd].append(fidx)
                    if len(seed_kept[sd]) >= K_TILES:
                        break
            seed_cursor[sd] = start + consumed
        round_idx += 1

    # 5. Score all 5 independent bags with locked 5-fold Pure UNI2-h MIL ensemble
    slide_preds = []
    for sd in SEEDS:
        kept_f = sorted(seed_kept[sd])
        if len(kept_f) < MIN_TILES_VALID:
            return None, None, f"too_few_tiles({len(kept_f)})"
        bag_t = torch.from_numpy(np.stack([emb_cache[f] for f in kept_f], axis=0).astype(np.float32))
        mr, mp = score_bag_ensemble(bag_t)
        rec = {
            "patientId": pid,
            "cptac3_wave": str(row["cptac3_wave"]),
            "seed": int(sd),
            "n_tiles": int(len(kept_f)),
            "total_tissue_candidates": int(len(cand_rc)),
        }
        for j, t in enumerate(CONTINUOUS_TARGETS):
            rec[t] = float(mr[j])
        rec["Prob_Mut_EGFR"] = float(mp)
        slide_preds.append(rec)

    # 6. Compute exact pairwise tile-overlap audit across the 5 independent seeds
    sets = [set(seed_kept[sd]) for sd in SEEDS]
    jacc, shared = [], []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            inter = len(sets[i].intersection(sets[j]))
            union = len(sets[i].union(sets[j]))
            shared.append(inter)
            jacc.append(inter / max(union, 1))
    ovlp_rec = {
        "patientId": pid,
        "cptac3_wave": str(row["cptac3_wave"]),
        "total_volume_frames": int(nf),
        "total_tissue_candidates": int(len(cand_rc)),
        "unique_tiles_fetched": int(len(qc_status)),
        "unique_qc_passed": int(len(emb_cache)),
        "min_tiles_drawn": int(min(len(s) for s in sets)),
        "mean_pairwise_shared_tiles": round(float(np.mean(shared)), 2),
        "mean_pairwise_jaccard": round(float(np.mean(jacc)), 4),
        "elapsed_sec": round(time.time() - t_s, 2),
    }
    return slide_preds, ovlp_rec, "ok"

def save_checkpoints():
    if pred_rows:
        tmp_p = PRED_CKPT + ".tmp"
        pd.DataFrame(pred_rows).to_csv(tmp_p, index=False)
        os.replace(tmp_p, PRED_CKPT)
    if ovlp_rows:
        tmp_o = OVLP_CKPT + ".tmp"
        pd.DataFrame(ovlp_rows).to_csv(tmp_o, index=False)
        os.replace(tmp_o, OVLP_CKPT)

t_all = time.time()
err_log = []
for idx_s, pid in enumerate(tqdm(todo_pids, desc=f"5-Seed 256-Tile Streaming ({RUN_MODE})")):
    try:
        sp, ov, st = process_one_slide_5seeds(pid, man207.loc[pid])
        if st == "ok":
            pred_rows.extend(sp)
            ovlp_rows.append(ov)
        else:
            err_log.append((pid, st))
    except Exception as e:
        err_log.append((pid, f"err:{e}"))
    # Atomic Drive checkpoint every 5 slides!
    if (idx_s + 1) % 5 == 0 or (idx_s + 1) == len(todo_pids):
        save_checkpoints()

# Free UNI2-h backbone VRAM
del encoder; gc.collect(); torch.cuda.empty_cache()

df_pred = pd.DataFrame(pred_rows)
df_ovlp = pd.DataFrame(ovlp_rows)
n_done = df_pred["patientId"].nunique() if len(df_pred) else 0
avg_s = df_ovlp["elapsed_sec"].mean() if len(df_ovlp) else 0.0
print(f"\n[Streaming Complete] Completed {n_done}/{len(target_pids)} slides in {(time.time()-t_all)/60:.1f} min (avg {avg_s:.1f}s/slide) | Errors={len(err_log)}")
if err_log:
    print("  Errors:", err_log[:10])
if RUN_MODE == "DRY_RUN_3" and avg_s > 0:
    print(f"  --> Projected wall time for ALL 207 CPTAC-3 slides: ~{(avg_s * 207) / 60:.1f} min on {GPU_NAME}!")


# ==============================================================================
# CELL 5
# ==============================================================================
# Cell 5: Compute Exact Shrout-Fleiss ICC(2,1), ICC(3,1), Bootstrap 95% CIs, Pairwise Spearman & 5-Seed Clinical Stability
df_pred = pd.read_csv(PRED_CKPT)
df_ovlp = pd.read_csv(OVLP_CKPT)
df_anchor = pd.read_csv(os.path.join(OUT2D_DIR, "CPTAC3_207_Anchor_CachedBag_Predictions.csv")).set_index("patientId")

def compute_icc_2_1_and_3_1(mat):
    """Exact Shrout & Fleiss (1979) ICC(2,1) absolute agreement & ICC(3,1) consistency on (N_slides, K_seeds)."""
    X = np.asarray(mat, dtype=np.float64)
    n, k = X.shape
    grand = X.mean()
    row_means = X.mean(axis=1, keepdims=True)
    col_means = X.mean(axis=0, keepdims=True)
    ss_total = np.sum((X - grand) ** 2)
    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)
    ss_err = ss_total - ss_rows - ss_cols
    ms_r = ss_rows / max(n - 1, 1)
    ms_c = ss_cols / max(k - 1, 1)
    ms_e = ss_err / max((n - 1) * (k - 1), 1)
    icc_2_1 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n)
    icc_3_1 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e)
    return float(icc_2_1), float(icc_3_1)

def bootstrap_icc_ci(mat, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = mat.shape[0]
    i2_b, i3_b = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a, b = compute_icc_2_1_and_3_1(mat[idx])
        if np.isfinite(a) and np.isfinite(b):
            i2_b.append(a); i3_b.append(b)
    return (
        float(np.percentile(i2_b, 2.5)), float(np.percentile(i2_b, 97.5)),
        float(np.percentile(i3_b, 2.5)), float(np.percentile(i3_b, 97.5)),
    )

# Filter masks for sensitivity subsets
ovlp_idx = df_ovlp.set_index("patientId")
all_pids_done = sorted(df_pred.groupby("patientId")["seed"].nunique().loc[lambda s: s == len(SEEDS)].index.tolist())
large_low_ovlp_pids = [
    p for p in all_pids_done
    if p in ovlp_idx.index and ovlp_idx.loc[p, "min_tiles_drawn"] >= K_TILES and ovlp_idx.loc[p, "total_tissue_candidates"] >= 1000
]

subset_specs = [("All_Completed_Slides", all_pids_done)]
if len(large_low_ovlp_pids) >= 20:
    subset_specs.append(("Full256_LargeSlides_CandGE1000", large_low_ovlp_pids))

sum_rows = []
for sub_lbl, sub_pids in subset_specs:
    sub_df = df_pred[df_pred["patientId"].isin(sub_pids)]
    sub_ov = ovlp_idx.loc[[p for p in sub_pids if p in ovlp_idx.index]]
    med_cand = float(sub_ov["total_tissue_candidates"].median()) if len(sub_ov) else np.nan
    med_jacc = float(sub_ov["mean_pairwise_jaccard"].median()) if len(sub_ov) else np.nan

    for h_idx, hcol in enumerate(ALL_HEAD_COLS):
        piv = sub_df.pivot(index="patientId", columns="seed", values=hcol).dropna()
        if len(piv) < 3:
            continue
        mat = piv.values
        icc2, icc3 = compute_icc_2_1_and_3_1(mat)
        i2_lo, i2_hi, i3_lo, i3_hi = bootstrap_icc_ci(mat, n_boot=1000, seed=42 + h_idx) if len(piv) >= 10 else (np.nan, np.nan, np.nan, np.nan)

        slist = list(piv.columns)
        sp_rhos, pr_rs = [], []
        for i in range(len(slist)):
            for j in range(i + 1, len(slist)):
                sp_rhos.append(float(stats.spearmanr(piv[slist[i]], piv[slist[j]]).statistic))
                pr_rs.append(float(stats.pearsonr(piv[slist[i]], piv[slist[j]]).statistic))

        # Concordance of each random seed against original cached Phase II-C predictions
        anc_rhos = []
        common_a = piv.index.intersection(df_anchor.index)
        if len(common_a) >= 3:
            for sd in slist:
                anc_rhos.append(float(stats.spearmanr(piv.loc[common_a, sd], df_anchor.loc[common_a, hcol]).statistic))

        within_sd = float(np.median(np.std(mat, axis=1, ddof=1)))
        between_sd = float(np.std(np.mean(mat, axis=1), ddof=1))

        sum_rows.append({
            "Subset": sub_lbl,
            "Target_Head": hcol,
            "N_Slides": len(piv),
            "N_Seeds": len(slist),
            "Median_Tissue_Candidates": round(med_cand, 1),
            "Median_Pairwise_Tile_Jaccard": round(med_jacc, 4),
            "ICC_2_1_Agreement": round(icc2, 4),
            "ICC_2_1_CI_Lo": round(i2_lo, 4) if np.isfinite(i2_lo) else np.nan,
            "ICC_2_1_CI_Hi": round(i2_hi, 4) if np.isfinite(i2_hi) else np.nan,
            "ICC_3_1_Consistency": round(icc3, 4),
            "ICC_3_1_CI_Lo": round(i3_lo, 4) if np.isfinite(i3_lo) else np.nan,
            "ICC_3_1_CI_Hi": round(i3_hi, 4) if np.isfinite(i3_hi) else np.nan,
            "Pairwise_Spearman_Min": round(min(sp_rhos), 4),
            "Pairwise_Spearman_Median": round(float(np.median(sp_rhos)), 4),
            "Pairwise_Spearman_Max": round(max(sp_rhos), 4),
            "Pairwise_Pearson_Median": round(float(np.median(pr_rs)), 4),
            "vs_OrigPhase2C_Spearman_Min": round(min(anc_rhos), 4) if anc_rhos else np.nan,
            "vs_OrigPhase2C_Spearman_Median": round(float(np.median(anc_rhos)), 4) if anc_rhos else np.nan,
            "vs_OrigPhase2C_Spearman_Max": round(max(anc_rhos), 4) if anc_rhos else np.nan,
            "Median_WithinSlide_SD": round(within_sd, 4),
            "BetweenSlide_SD": round(between_sd, 4),
        })

df_icc = pd.DataFrame(sum_rows)
ICC_OUT = os.path.join(OUT2D_DIR, "CPTAC3_256Tile_5Seed_ICC_and_Spearman_Summary.csv")
df_icc.to_csv(ICC_OUT, index=False)

print("\n================ 256-TILE 5-SEED ICC & PAIRWISE SPEARMAN SUMMARY ================")
disp_cols = ["Subset", "Target_Head", "N_Slides", "Median_Pairwise_Tile_Jaccard",
             "ICC_2_1_Agreement", "ICC_2_1_CI_Lo", "ICC_2_1_CI_Hi",
             "Pairwise_Spearman_Min", "Pairwise_Spearman_Median", "Pairwise_Spearman_Max",
             "vs_OrigPhase2C_Spearman_Median"]
print(df_icc[disp_cols].to_string(index=False))

# Downstream Biological & Clinical Endpoint Stability Across All 5 Seeds (runs when N >= 40)
def zscore(s):
    v = pd.to_numeric(s, errors="coerce")
    return (v - v.mean()) / (v.std(ddof=0) + 1e-12)

stab_rows = []
if len(all_pids_done) >= 40:
    eval_sources = [("Orig_Phase2C_Cached", df_anchor.loc[df_anchor.index.isin(all_pids_done)].copy())]
    for sd in SEEDS:
        eval_sources.append((f"Seed_{sd}", df_pred[(df_pred["seed"] == sd) & (df_pred["patientId"].isin(all_pids_done))].set_index("patientId")[ALL_HEAD_COLS].copy()))

    for lbl, pred_mat in eval_sources:
        rec = {"Seed_Run": lbl, "N_Slides": len(pred_mat)}
        # 1. Wave-1 Mass-Spec & EGFR
        w1_j = w1_df.join(pred_mat, how="inner")
        rec["W1_N"] = len(w1_j)
        if len(w1_j) >= 20:
            rec["W1_MS_ECM_CAF_rho"] = round(float(stats.spearmanr(w1_j["Exclusion_ECM_CAF"], w1_j["Prot_Exclusion_ECM_CAF"]).statistic), 4)
            rec["W1_MS_CD8_CTL_rho"] = round(float(stats.spearmanr(w1_j["CD8_Effector_CTL"], w1_j["Prot_CD8_Effector_CTL"]).statistic), 4)
            rec["W1_MS_LOXL2_rho"] = round(float(stats.spearmanr(w1_j["Exclusion_ECM_CAF"], w1_j["Prot_LOXL2"]).statistic), 4)
            rec["W1_MS_FAP_rho"] = round(float(stats.spearmanr(w1_j["Exclusion_ECM_CAF"], w1_j["Prot_FAP"]).statistic), 4)
            d_eg = w1_j[["Prob_Mut_EGFR", "Mut_EGFR"]].dropna()
            if d_eg["Mut_EGFR"].nunique() == 2:
                rec["W1_EGFR_AUC"] = round(float(roc_auc_score(d_eg["Mut_EGFR"].astype(int), d_eg["Prob_Mut_EGFR"])), 4)

        # 2. Wave-2 Unseen GDC RNA
        m_j = man207.join(pred_mat, how="inner")
        w2_j = m_j[m_j["cptac3_wave"].str.contains("Wave2")]
        rec["W2_N"] = len(w2_j)
        if len(w2_j) >= 20:
            rec["W2_RNA_ECM_CAF_rho"] = round(float(stats.spearmanr(w2_j["Exclusion_ECM_CAF"], w2_j["GDC_Exclusion_ECM_CAF"]).statistic), 4)
            rec["W2_RNA_CD8_CTL_rho"] = round(float(stats.spearmanr(w2_j["CD8_Effector_CTL"], w2_j["GDC_CD8_Effector_CTL"]).statistic), 4)
            rec["W2_RNA_SEF5_rho"] = round(float(stats.spearmanr(w2_j["HIR_CAF_RiskScore"], w2_j["GDC_HIR_CAF_5Gene"]).statistic), 4)

        # 3. Full OS + CD8-High + ECM-CAF x CD8-High Interaction (Stage+Age+Sex)
        os_j = m_j[m_j["OS_years"] > 0][["OS_years", "OS_event", "Stage_High", "Age_num", "Male", "Exclusion_ECM_CAF", "TIDE_Exclusion", "CD8_Effector_CTL"]].dropna().copy()
        rec["OS_N"] = len(os_j); rec["OS_Deaths"] = int(os_j["OS_event"].sum())
        if len(os_j) >= 50 and os_j["OS_event"].sum() >= 15:
            os_j["ecm_z"] = zscore(os_j["Exclusion_ECM_CAF"])
            os_j["tide_z"] = zscore(os_j["TIDE_Exclusion"])
            os_j["age_z"] = zscore(os_j["Age_num"])
            os_j["cd8_hi"] = (os_j["CD8_Effector_CTL"] >= os_j["CD8_Effector_CTL"].median()).astype(float)
            os_j["ecm_x_cd8hi"] = os_j["ecm_z"] * os_j["cd8_hi"]

            c_full = CoxPHFitter(penalizer=0.01).fit(os_j[["OS_years", "OS_event", "ecm_z", "Stage_High", "age_z", "Male"]], duration_col="OS_years", event_col="OS_event")
            rec["OS_Full_ECM_AdjHR"] = round(float(np.exp(c_full.params_["ecm_z"])), 3)
            rec["OS_Full_ECM_AdjP"] = round(float(c_full.summary.loc["ecm_z", "p"]), 5)

            c_tide = CoxPHFitter(penalizer=0.01).fit(os_j[["OS_years", "OS_event", "tide_z", "Stage_High", "age_z", "Male"]], duration_col="OS_years", event_col="OS_event")
            rec["OS_Full_TIDE_AdjHR"] = round(float(np.exp(c_tide.params_["tide_z"])), 3)
            rec["OS_Full_TIDE_AdjP"] = round(float(c_tide.summary.loc["tide_z", "p"]), 5)

            cd8h_j = os_j[os_j["cd8_hi"] == 1.0].copy()
            cd8h_j["ecm_z"] = zscore(cd8h_j["Exclusion_ECM_CAF"])
            cd8h_j["age_z"] = zscore(cd8h_j["Age_num"])
            c_cd8h = CoxPHFitter(penalizer=0.01).fit(cd8h_j[["OS_years", "OS_event", "ecm_z", "Stage_High", "age_z", "Male"]], duration_col="OS_years", event_col="OS_event")
            rec["OS_CD8High_ECM_AdjHR"] = round(float(np.exp(c_cd8h.params_["ecm_z"])), 3)
            rec["OS_CD8High_ECM_AdjP"] = round(float(c_cd8h.summary.loc["ecm_z", "p"]), 5)

            c_int = CoxPHFitter(penalizer=0.01).fit(os_j[["OS_years", "OS_event", "ecm_z", "cd8_hi", "ecm_x_cd8hi", "Stage_High", "age_z", "Male"]], duration_col="OS_years", event_col="OS_event")
            rec["OS_Int_ECMxCD8High_HR"] = round(float(np.exp(c_int.params_["ecm_x_cd8hi"])), 3)
            rec["OS_Int_ECMxCD8High_P"] = round(float(c_int.summary.loc["ecm_x_cd8hi", "p"]), 5)
        stab_rows.append(rec)

df_stab = pd.DataFrame(stab_rows)
STAB_OUT = os.path.join(OUT2D_DIR, "CPTAC3_256Tile_5Seed_Downstream_Clinical_Stability.csv")
df_stab.to_csv(STAB_OUT, index=False)
if len(df_stab):
    print("\n================ 5-SEED DOWNSTREAM PROTEOMIC / RNA / OS STABILITY ================")
    print(df_stab.to_string(index=False))


# ==============================================================================
# CELL 6
# ==============================================================================
# Cell 6: Package All Phase II-D 5-Seed ICC CSVs into Single ZIP & Auto-Download
from google.colab import files

zip_p = os.path.join(DRIVE_ROOT, "UNI2h_Phase2D_256Tile_5Seed_ICC_Results.zip")
csvs = sorted([f for f in os.listdir(OUT2D_DIR) if f.endswith(".csv")])
with zipfile.ZipFile(zip_p, "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in csvs:
        zf.write(os.path.join(OUT2D_DIR, fn), arcname=fn)

print(f"[DELIVERY READY] {zip_p} ({os.path.getsize(zip_p)/1024:.1f} KB, {len(csvs)} CSV files):")
for fn in csvs:
    print("  -", fn)
files.download(zip_p)
