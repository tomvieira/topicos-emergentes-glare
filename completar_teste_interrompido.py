# %% [markdown]
# # GLARE — Teste apenas com best.pt
#
# Reconstrói o pipeline de inferência/avaliação, carrega `OUT_DIR/best.pt`
# e gera os artefatos de teste que não foram criados porque o treino foi interrompido.
#
# Artefatos gerados:
# - classification_report.txt / .json
# - test_metrics.json
# - test_predictions.csv
# - test_predictions_with_logits.csv
# - confusion_matrix.csv / .npy
# - confusion_matrix.png / .pdf
# - confusion_matrix_normalized.png / .pdf
# - training_curves.png, caso exista history.json

# %%
import os
import sys
import glob
import json
import csv
import inspect
import importlib
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)
import matplotlib.pyplot as plt

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# %%
# ============================ CONFIGURAÇÃO ============================

DATASET = "PanTEon_Dividido_80_10_10"
DATA_ROOT = "./Data"
TRAIN_DIR = os.path.join(DATA_ROOT, DATASET, "Train")
TEST_DIR = os.path.join(DATA_ROOT, DATASET, "Test")
EXTS = (".fa", ".fasta", ".fna")

OUT_DIR = "./outputs_glare_panteon"
BEST_PATH = os.path.join(OUT_DIR, "best.pt")

# >>> DEVE SER EXATAMENTE O MESMO backbone usado no treino que gerou best.pt <<<
# Pelo log, seu best.pt é do NTv3-650M: 652.8M parâmetros e hidden_size=1536.
BASE_MODEL = "InstaDeepAI/NTv3_650M_pre"

MAX_LENGTH = 4096
HIDDEN_DIM = 512
HEAD_DROPOUT = 0.22320323256729352

# Se der OOM, reduza para 2 ou 1.
# Não altera o resultado final: a predição por sequência usa a média dos logits.
BATCH_SIZE = 8
OVERLAP = 0.5
SEED = 7
USE_BF16_IF_AVAILABLE = True

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = (
    device.type == "cuda"
    and USE_BF16_IF_AVAILABLE
    and torch.cuda.is_bf16_supported()
)

print("device:", device, "| bf16 autocast:", USE_BF16)

if device.type == "cuda" and not USE_BF16:
    print("AVISO: GPU sem bf16. A inferência usará fp32.")

if not os.path.exists(BEST_PATH):
    raise FileNotFoundError(f"Checkpoint não encontrado: {BEST_PATH}")

# %%
# ============================ LEITURA DOS FASTA ============================


def ler_fasta(path):
    ids, seqs, cur_id, cur = [], [], None, []

    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                if cur_id is not None:
                    ids.append(cur_id)
                    seqs.append("".join(cur))

                cur_id, cur = line[1:], []

            else:
                cur.append(line)

    if cur_id is not None:
        ids.append(cur_id)
        seqs.append("".join(cur))

    return ids, seqs


def carregar_split(pasta, classes=None):
    arquivos = sorted(
        f for f in os.listdir(pasta) if f.lower().endswith(EXTS)
    )
    nomes = [os.path.splitext(f)[0] for f in arquivos]

    if classes is None:
        classes = nomes

    else:
        extras = set(nomes) - set(classes)
        faltando = set(classes) - set(nomes)

        if extras:
            raise ValueError(
                f"{pasta}: classes inesperadas: {sorted(extras)}"
            )

        if faltando:
            print(
                f"AVISO {pasta}: classes sem arquivo: {sorted(faltando)}"
            )

    recs = []

    for f, nome in zip(arquivos, nomes):
        ids, seqs = ler_fasta(os.path.join(pasta, f))

        for sid, seq in zip(ids, seqs):
            recs.append(
                {
                    "id": sid,
                    "sequence": seq.upper(),
                    "label": classes.index(nome),
                }
            )

    return recs, classes


train_recs, classes = carregar_split(TRAIN_DIR)
test_recs, _ = carregar_split(TEST_DIR, classes)

NUM_CLASSES = len(classes)
L = MAX_LENGTH

print(f"classes ({NUM_CLASSES}): {classes}")
print(f"train={len(train_recs)} test={len(test_recs)}")
print(
    f"seqs > {L} nt no teste: "
    f"{np.mean([len(r['sequence']) > L for r in test_recs]):.1%}"
)

# %%
# ============================ TOKENIZER + DATASET ============================

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL, trust_remote_code=True
)

PAD_ID = (
    tokenizer.pad_token_id
    if tokenizer.pad_token_id is not None
    else 0
)

RC_MAP = str.maketrans("ACGTacgt", "TGCAtgca")


def encode(seq):
    enc = tokenizer(
        seq,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=L,
        pad_to_multiple_of=128,
    )

    ids = enc["input_ids"].squeeze(0)
    mask = (
        enc["attention_mask"].squeeze(0)
        if "attention_mask" in enc
        else (ids != PAD_ID).long()
    )

    return ids, mask


def sequence_windows(seq, max_length, overlap=0.5):
    if len(seq) <= max_length:
        return [seq]

    stride = max(1, int(max_length * (1.0 - overlap)))
    out, start = [], 0

    while start < len(seq):
        end = min(start + max_length, len(seq))
        out.append(seq[start:end])

        if end == len(seq):
            break

        start += stride

    return out


class SlidingWindowDataset(Dataset):
    def __init__(self, recs, overlap):
        self.w = [
            (i, win, r["label"])
            for i, r in enumerate(recs)
            for win in sequence_windows(
                r["sequence"], L, overlap
            )
        ]
        self.n_sequences = len(recs)

    def __len__(self):
        return len(self.w)

    def __getitem__(self, k):
        i, win, y = self.w[k]
        ids, mask = encode(win)

        return {
            "input_ids": ids,
            "attention_mask": mask,
            "label": torch.tensor(y, dtype=torch.long),
            "seq_idx": torch.tensor(i, dtype=torch.long),
        }


NW = min(4, os.cpu_count() or 4)

test_ds = SlidingWindowDataset(test_recs, OVERLAP)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NW,
    pin_memory=True,
    persistent_workers=NW > 0,
    prefetch_factor=2 if NW > 0 else None,
)

print(f"janelas no teste: {len(test_ds)}")

# %%
# ============================ MODELO ============================


class GLAREHead(nn.Module):
    def __init__(
        self, input_dim, hidden_dim, num_classes, dropout
    ):
        super().__init__()

        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.superfamily_head = nn.Linear(
            hidden_dim // 2, num_classes
        )

    def forward(self, x):
        return self.superfamily_head(self.trunk(x))


def load_backbone(name):
    config = AutoConfig.from_pretrained(
        name, trust_remote_code=True
    )

    if device.type == "cuda" and not USE_BF16:
        for k in (
            "stem_compute_dtype",
            "down_convolution_compute_dtype",
            "up_convolution_compute_dtype",
            "core_compute_dtype",
        ):
            setattr(config, k, "float32")

    try:
        return AutoModel.from_pretrained(
            name, config=config, trust_remote_code=True
        )

    except Exception as e1:
        print("AutoModel falhou:", repr(e1)[:200])

    try:
        hits = glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/modules/"
                "transformers_modules/**/"
                "modeling_ntv3_pretrained.py"
            ),
            recursive=True,
        )

        sys.path.insert(0, os.path.dirname(hits[0]))
        mod = importlib.import_module(
            "modeling_ntv3_pretrained"
        )

        return mod.NTv3PreTrained.from_pretrained(
            name, config=config, trust_remote_code=True
        )

    except Exception as e2:
        print("NTv3PreTrained falhou:", repr(e2)[:200])

    print(
        "AVISO: usando AutoModelForMaskedLM. "
        "Confira se o state_dict do best.pt é compatível."
    )

    return AutoModelForMaskedLM.from_pretrained(
        name, config=config, trust_remote_code=True
    )


class GLAREModel(nn.Module):
    def __init__(self, name, num_classes):
        super().__init__()

        self.backbone = load_backbone(name)

        for p in self.backbone.parameters():
            p.requires_grad = True

        cfg = self.backbone.config

        hs = getattr(cfg, "hidden_size", None) or getattr(
            cfg, "d_model", None
        )

        if hs is None:
            hs = self._probe_hidden()

        self.hidden_size = int(hs)

        self.head = GLAREHead(
            self.hidden_size,
            HIDDEN_DIM,
            num_classes,
            HEAD_DROPOUT,
        )

        sig = inspect.signature(
            self.backbone.forward
        ).parameters

        self._kw = {
            k
            for k in (
                "input_ids",
                "attention_mask",
                "output_hidden_states",
            )
            if k in sig
        }

    @torch.no_grad()
    def _probe_hidden(self):
        ids = torch.full(
            (1, 128),
            PAD_ID if PAD_ID else 1,
            dtype=torch.long,
        )

        return self._last_hidden(
            self.backbone(
                input_ids=ids, output_hidden_states=True
            )
        ).shape[-1]

    @staticmethod
    def _last_hidden(o):
        if getattr(o, "hidden_states", None) is not None:
            return o.hidden_states[-1]

        if getattr(o, "last_hidden_state", None) is not None:
            return o.last_hidden_state

        return o[0]

    def forward(self, input_ids, attention_mask):
        kw = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        h = self._last_hidden(
            self.backbone(
                **{
                    k: v
                    for k, v in kw.items()
                    if k in self._kw
                }
            )
        )

        m = attention_mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)

        return self.head(pooled)


model = GLAREModel(BASE_MODEL, NUM_CLASSES).to(device)

n_params = sum(p.numel() for p in model.parameters())

print(
    f"hidden_size do backbone = {model.hidden_size} | "
    f"parâmetros = {n_params / 1e6:.1f}M"
)

# %%
# ============================ CARREGAR best.pt ============================

state = torch.load(
    BEST_PATH, map_location="cpu", weights_only=False
)

# Aceita tanto um checkpoint contendo somente o state_dict
# quanto um dicionário salvo com chave "model".
if isinstance(state, dict) and "model" in state:
    model_state = state["model"]

    checkpoint_info = {
        k: state[k]
        for k in ("epoch", "best_f1", "classes", "history")
        if k in state
    }

else:
    model_state = state
    checkpoint_info = {}

# Remove apenas buffers de cache do RoPE, que dependem do comprimento
# máximo usado quando o checkpoint foi salvo. Não são pesos aprendidos.
CACHE_SUFFIXES = (
    "rotary_embedding.cos_cached",
    "rotary_embedding.sin_cached",
)

removed_cache_keys = [
    k
    for k in list(model_state.keys())
    if any(
        k.endswith(suffix) for suffix in CACHE_SUFFIXES
    )
]

for k in removed_cache_keys:
    del model_state[k]

if removed_cache_keys:
    print(
        f"Removidos {len(removed_cache_keys)} buffers de cache RoPE "
        "antes de carregar best.pt "
        "(cos_cached/sin_cached)."
    )

# Os buffers cos_cached/sin_cached do RoPE dependem do comprimento máximo
# usado quando o best.pt foi salvo. Eles não são pesos aprendidos e são
# recalculados durante o forward. Portanto, podem ser ignorados no load.
result = model.load_state_dict(
    model_state, strict=False
)

missing = set(result.missing_keys)
unexpected = set(result.unexpected_keys)

expected_missing = {
    k
    for k in missing
    if k.endswith(
        (
            "rotary_embedding.cos_cached",
            "rotary_embedding.sin_cached",
        )
    )
}

unexpected_non_cache = unexpected - {
    k
    for k in unexpected
    if k.endswith(
        (
            "rotary_embedding.cos_cached",
            "rotary_embedding.sin_cached",
        )
    )
}

# Segurança: não aceita silenciosamente pesos ou buffers essenciais ausentes.
if missing - expected_missing:
    raise RuntimeError(
        "Chaves ausentes inesperadas ao carregar best.pt:\n"
        + "\n".join(sorted(missing - expected_missing))
    )

if unexpected_non_cache:
    raise RuntimeError(
        "Chaves inesperadas no best.pt:\n"
        + "\n".join(sorted(unexpected_non_cache))
    )

print(
    f"best.pt carregado com sucesso. "
    f"Buffers RoPE ignorados: {len(expected_missing)}"
)
print("Informações do checkpoint:", checkpoint_info)

model.to(device)
model.eval()

# %%
# ============================ INFERÊNCIA NO TESTE ============================


@torch.no_grad()
def predict(loader, n_seq):
    logit_sum = torch.zeros(
        n_seq,
        NUM_CLASSES,
        device=device,
        dtype=torch.float32,
    )

    cnt = torch.zeros(
        n_seq, device=device, dtype=torch.float32
    )

    labels = torch.full(
        (n_seq,), -1, dtype=torch.long, device=device
    )

    n_batches = len(loader)

    for bi, batch in enumerate(loader, 1):
        ids = batch["input_ids"].to(device)
        am = batch["attention_mask"].to(device)
        y = batch["label"].to(device)
        si = batch["seq_idx"].to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=USE_BF16,
        ):
            logits = model(ids, am)

        logits = logits.float()

        logit_sum.index_add_(0, si, logits)

        cnt.index_add_(
            0,
            si,
            torch.ones_like(si, dtype=torch.float32),
        )

        labels[si] = y

        if bi % 10 == 0 or bi == n_batches:
            print(f"teste: batch {bi}/{n_batches}")

    mean_logits = (
        logit_sum / cnt.clamp(min=1).unsqueeze(1)
    )

    probs = torch.softmax(mean_logits, dim=-1)
    preds = mean_logits.argmax(-1)

    return (
        preds.cpu().numpy(),
        labels.cpu().numpy(),
        probs.cpu().numpy(),
        mean_logits.cpu().numpy(),
    )


pred, true, probs, logits = predict(
    test_loader, test_ds.n_sequences
)

# %%
# ============================ MÉTRICAS ============================

labels_idx = list(range(NUM_CLASSES))

report_txt = classification_report(
    true,
    pred,
    labels=labels_idx,
    target_names=classes,
    digits=4,
    zero_division=0,
)

report_dict = classification_report(
    true,
    pred,
    labels=labels_idx,
    target_names=classes,
    digits=4,
    zero_division=0,
    output_dict=True,
)

metrics = {
    "f1_weighted": float(
        f1_score(
            true,
            pred,
            average="weighted",
            zero_division=0,
        )
    ),
    "f1_macro": float(
        f1_score(
            true,
            pred,
            average="macro",
            zero_division=0,
        )
    ),
    "accuracy": float(accuracy_score(true, pred)),
    "n_test": int(len(true)),
    "n_test_windows": int(len(test_ds)),
    "base_model": BASE_MODEL,
    "checkpoint": os.path.abspath(BEST_PATH),
}

if "best_f1" in checkpoint_info:
    metrics["best_val_wF1"] = checkpoint_info["best_f1"]

if "epoch" in checkpoint_info:
    metrics["best_epoch"] = checkpoint_info["epoch"]

print(report_txt)
print(
    f"F1 ponderado: {metrics['f1_weighted']:.4f} | "
    f"F1 macro: {metrics['f1_macro']:.4f} | "
    f"acc: {metrics['accuracy']:.4f}"
)

# %%
# ============================ SALVAR ARTEFATOS ============================

with open(
    os.path.join(
        OUT_DIR, "classification_report.txt"
    ),
    "w",
) as fh:
    fh.write(report_txt)

with open(
    os.path.join(
        OUT_DIR, "classification_report.json"
    ),
    "w",
) as fh:
    json.dump(report_dict, fh, indent=2)

with open(
    os.path.join(OUT_DIR, "test_metrics.json"), "w"
) as fh:
    json.dump(metrics, fh, indent=2)

with open(
    os.path.join(OUT_DIR, "test_predictions.csv"),
    "w",
    newline="",
) as fh:
    w = csv.writer(fh)
    w.writerow(
        ["idx", "id", "true", "pred", "correct"]
    )

    for i, (r, t, p) in enumerate(
        zip(test_recs, true, pred)
    ):
        w.writerow(
            [
                i,
                r["id"],
                classes[t],
                classes[p],
                int(t == p),
            ]
        )

with open(
    os.path.join(
        OUT_DIR,
        "test_predictions_with_logits.csv",
    ),
    "w",
    newline="",
) as fh:
    w = csv.writer(fh)

    header = (
        ["idx", "id", "true", "pred", "correct"]
        + [f"prob_{c}" for c in classes]
        + [f"logit_{c}" for c in classes]
    )

    w.writerow(header)

    for i, (r, t, p, pr, lg) in enumerate(
        zip(test_recs, true, pred, probs, logits)
    ):
        w.writerow(
            [
                i,
                r["id"],
                classes[t],
                classes[p],
                int(t == p),
            ]
            + [f"{x:.8f}" for x in pr]
            + [f"{x:.8f}" for x in lg]
        )

cm = confusion_matrix(true, pred, labels=labels_idx)

np.save(
    os.path.join(OUT_DIR, "confusion_matrix.npy"), cm
)

with open(
    os.path.join(OUT_DIR, "confusion_matrix.csv"),
    "w",
    newline="",
) as fh:
    w = csv.writer(fh)
    w.writerow(["true\\pred"] + classes)

    for name, row in zip(classes, cm):
        w.writerow([name] + [int(x) for x in row])


def plot_cm(cm, classes, base_path, normalize=False):
    n = len(classes)

    data = (
        cm / np.clip(cm.sum(1, keepdims=True), 1, None)
        if normalize
        else cm
    )

    side = max(10, 0.6 * n + 4)
    fs_tick = max(6, min(13, 260 / n))
    fs_cell = max(4, min(11, 230 / n))

    fig, ax = plt.subplots(figsize=(side, side))

    im = ax.imshow(
        data,
        cmap="Blues",
        vmin=0,
        vmax=1 if normalize else None,
    )

    ax.set_xlabel("Rótulo Previsto", fontsize=18)
    ax.set_ylabel("Rótulo Verdadeiro", fontsize=18)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(
        classes,
        fontsize=fs_tick,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_yticklabels(classes, fontsize=fs_tick)

    if n <= 45:
        thr = data.max() / 2 if data.max() > 0 else 0

        for i in range(n):
            for j in range(n):
                v = data[i, j]

                if normalize and v < 0.005:
                    continue

                txt = (
                    f"{v:.2f}"
                    if normalize
                    else str(int(v))
                )

                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=fs_cell,
                    color=(
                        "white" if v > thr else "black"
                    ),
                )

    ax.set_title(
        "Matriz de confusão (normalizada por linha)"
        if normalize
        else "Matriz de confusão (contagens)",
        fontsize=16,
    )

    fig.colorbar(
        im, ax=ax, fraction=0.046, pad=0.04
    )

    plt.tight_layout()
    fig.savefig(
        base_path + ".png",
        dpi=200,
        bbox_inches="tight",
    )
    fig.savefig(
        base_path + ".pdf", bbox_inches="tight"
    )
    plt.show()
    plt.close(fig)


plot_cm(
    cm,
    classes,
    os.path.join(OUT_DIR, "confusion_matrix"),
    normalize=False,
)

plot_cm(
    cm,
    classes,
    os.path.join(
        OUT_DIR, "confusion_matrix_normalized"
    ),
    normalize=True,
)

# %%
# ============================ CURVAS, SE EXISTIREM ============================

history_path = os.path.join(OUT_DIR, "history.json")

if os.path.exists(history_path):
    with open(history_path) as fh:
        history = json.load(fh)

    if history:
        eps = [h["epoch"] for h in history]

        fig, axs = plt.subplots(1, 2, figsize=(12, 4))

        axs[0].plot(
            eps,
            [h["train_loss"] for h in history],
            marker="o",
            label="treino",
        )
        axs[0].plot(
            eps,
            [h["val_loss"] for h in history],
            marker="o",
            label="validação",
        )
        axs[0].set_xlabel("Época")
        axs[0].set_ylabel("Loss")
        axs[0].legend()

        axs[1].plot(
            eps,
            [h["val_wF1"] for h in history],
            marker="o",
            label="val F1 ponderado",
        )
        axs[1].plot(
            eps,
            [h["val_acc"] for h in history],
            marker="o",
            label="val acc",
        )
        axs[1].set_xlabel("Época")
        axs[1].legend()

        plt.tight_layout()
        plt.savefig(
            os.path.join(
                OUT_DIR, "training_curves.png"
            ),
            dpi=200,
        )
        plt.show()
        plt.close(fig)

print(
    "Artefatos salvos em:",
    os.path.abspath(OUT_DIR),
)
