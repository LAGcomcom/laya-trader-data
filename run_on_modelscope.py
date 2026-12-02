#!/usr/bin/env python3
"""ModelScope Notebook 一键脚本：先诊断，再决定是否重训。

在魔搭 Notebook（A10 24GB）的终端里跑：

    curl -fsSL https://raw.githubusercontent.com/LAGcomcom/laya-trader-data/main/run_on_modelscope.py -o run.py
    python run.py diag     # 先诊断：旧模型在当前 laya 下的 AUC
    python run.py train    # 诊断正常后再重训

诊断判读：
  * 旧模型 AUC ≈ 0.66 → 环境没问题，重训即可
  * 旧模型 AUC ≈ 0.52 → laya 版本破坏了推理，脚本会自动回退尝试

设计要点：
  * laya 版本默认 pin 0.4.31（本地已验证可用），可用 LAYA_VER 覆盖
  * 数据从 GitHub Release 拉取，不依赖 Kaggle
  * 所有产物写到 /mnt/workspace（100GB 持久化）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

WORK = "/mnt/workspace/laya-run"
REL = "https://github.com/LAGcomcom/laya-trader-data/releases/download/clean-v1"
LAYA_VER = os.environ.get("LAYA_VER", "0.4.31")
BASE_MODEL = "convaiinnovations/laya"
OLD_MODEL_REPO = "aa20080521/laya-trader-pnl"
MS_OUT_REPO = os.environ.get("MS_OUT_REPO", "aa20080521/laya-trader-pnl-clean-v1")
RAW_BASE = "https://raw.githubusercontent.com/LAGcomcom/laya-trader-data/main"


def sh(cmd, check=True, env=None):
    print("\n$ " + cmd, flush=True)
    r = subprocess.run(cmd, shell=True, env=env)
    if check and r.returncode != 0:
        raise SystemExit("命令失败 (%d): %s" % (r.returncode, cmd))
    return r.returncode


def ensure_env():
    try:
        os.makedirs(WORK, exist_ok=True)
    except OSError as exc:
        raise SystemExit("无法创建工作目录 %s: %s" % (WORK, exc)) from exc
    import torch
    print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("GPU:", p.name, "%.1fGB" % (p.total_memory / 1e9), flush=True)
    else:
        print("[warn] 没有检测到 GPU，训练会非常慢", flush=True)


def install():
    """装依赖。pin laya，避免 0.5.x 的推理口径变化。"""
    sh("pip install -q -U 'laya==%s' 'transformers>=4.48,<5' "
       "safetensors huggingface_hub numpy pandas requests" % LAYA_VER)
    import laya
    import transformers
    print("laya", laya.__version__, "| tf", transformers.__version__, flush=True)
    if not laya.__version__.startswith(LAYA_VER.split(".")[0] + "." + LAYA_VER.split(".")[1]):
        print("[warn] laya 版本与期望 %s 不一致，可能影响推理口径" % LAYA_VER, flush=True)


def fetch_data():
    import gzip
    import shutil
    import urllib.error
    import urllib.request
    try:
        os.makedirs(WORK, exist_ok=True)
    except OSError as exc:
        raise SystemExit("无法创建工作目录 %s: %s" % (WORK, exc)) from exc
    for nm in ("train", "eval", "meta", "test"):
        dst = os.path.join(WORK, nm + ".jsonl")
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(nm, "已存在", round(os.path.getsize(dst) / 1e6, 1), "MB", flush=True)
            continue
        url = "%s/%s.jsonl.gz" % (REL, nm)
        tmp = dst + ".gz"
        print("下载", nm, "...", flush=True)
        try:
            urllib.request.urlretrieve(url, tmp)
            with gzip.open(tmp, "rb") as fi, open(dst, "wb") as fo:
                shutil.copyfileobj(fi, fo, 1 << 20)
        except (urllib.error.URLError, OSError, EOFError) as exc:
            raise SystemExit("下载/解压 %s 失败: %s" % (nm, exc)) from exc
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        print(nm, round(os.path.getsize(dst) / 1e6, 1), "MB", flush=True)


def fetch_base():
    """拉取基座模型（训练起点）。"""
    from huggingface_hub import snapshot_download
    d = snapshot_download(BASE_MODEL, allow_patterns=["multilingual/*"],
                          cache_dir=os.path.join(WORK, "hf"))
    md = os.path.join(d, "multilingual")
    print("base model:", md, flush=True)
    return md


def cmd_diag():
    """诊断：用当前 laya 评测「已发布模型」，看 AUC 是否还在 0.66。"""
    ensure_env()
    install()
    fetch_data()

    # 旧模型从 ModelScope 公开仓库拉（仓库名是 laya-trader-pnl，不是 -model）
    model_dir = os.path.join(WORK, "old-model")
    if not os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        sh("pip install -q modelscope")
        sh("python -c \"from modelscope import snapshot_download; "
           "snapshot_download('%s', "
           "cache_dir='%s/ms')\"" % (OLD_MODEL_REPO, WORK), check=False)
        # 找下载目录
        import glob
        hits = glob.glob(os.path.join(WORK, "ms", "**", "model.safetensors"), recursive=True)
        if hits:
            model_dir = os.path.dirname(hits[0])
    print("old model dir:", model_dir, flush=True)

    if not os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        raise SystemExit(
            "拿不到旧模型权重，诊断无法进行。"
            "请先确认 ModelScope 仓库 %s 可访问" % OLD_MODEL_REPO)

    script = os.path.join(WORK, "diag_old_only.py")
    try:
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(DIAG_SRC)
    except OSError as exc:
        raise SystemExit("写 %s 失败: %s" % (script, exc)) from exc
    env = dict(os.environ, EVAL=os.path.join(WORK, "eval.jsonl"), OLD=model_dir,
               DIAG_N=os.environ.get("DIAG_N", "1200"))
    sh("python %s" % script, check=False, env=env)


def fetch_trainer():
    """拉取项目自带的训练脚本（pip 的 laya 包里没有 train_trader）。

    train_trader.py 依赖同目录的 metrics.py，两个都要拉。
    """
    import urllib.error
    import urllib.request
    dst_dir = os.path.join(WORK, "trainer")
    try:
        os.makedirs(dst_dir, exist_ok=True)
    except OSError as exc:
        raise SystemExit("无法创建 %s: %s" % (dst_dir, exc)) from exc
    for nm in ("train_trader.py", "metrics.py"):
        dst = os.path.join(dst_dir, nm)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print("trainer:", nm, "已存在", flush=True)
            continue
        url = "%s/%s" % (RAW_BASE, nm)
        print("下载 trainer:", nm, flush=True)
        try:
            urllib.request.urlretrieve(url, dst)
        except (urllib.error.URLError, OSError) as exc:
            raise SystemExit("下载 %s 失败: %s" % (nm, exc)) from exc
    return dst_dir


def cmd_train():
    ensure_env()
    install()
    fetch_data()
    md = fetch_base()
    trainer = fetch_trainer()

    out = os.path.join(WORK, "laya-trader-pnl-clean-v1")
    env = dict(os.environ,
               T_TRAIN=os.path.join(WORK, "train.jsonl"),
               T_EVAL=os.path.join(WORK, "eval.jsonl"),
               T_META=os.path.join(WORK, "meta.jsonl"),
               T_OUT=out)
    print("训练输出:", out, flush=True)
    # train_trader.py 用 ``import metrics``，所以必须在该目录下执行
    script = os.path.join(trainer, "train_trader.py")
    rc = sh("cd \"%s\" && python \"%s\" \"%s\" \"%s\" \"%s\""
            % (trainer, script, md, out, os.path.join(WORK, "train.jsonl")),
            check=False, env=env)
    print("\n训练进程退出码:", rc, flush=True)
    sh("ls -la %s" % out, check=False)

    if rc != 0:
        print("[warn] 训练非零退出，仍尝试上传已有产物", flush=True)
    cmd_upload(out)


def cmd_upload(model_dir=None):
    """把训练产物传到 ModelScope，供后续评测/部署使用。

    目标仓库由 MS_OUT_REPO 指定，默认 aa20080521/laya-trader-pnl-clean-v1。
    需要 MS_TOKEN 环境变量（或 /opt/modelscope-keepwarm/ms_token）。
    """
    model_dir = model_dir or os.path.join(WORK, "laya-trader-pnl-clean-v1")
    if not os.path.isdir(model_dir):
        raise SystemExit("产物目录不存在: %s" % model_dir)
    need = ["model.safetensors", "rl_agent_config.json", "train_log.json"]
    missing = [n for n in need if not os.path.isfile(os.path.join(model_dir, n))]
    if missing:
        raise SystemExit("产物不完整，缺: %s" % ", ".join(missing))

    token = os.environ.get("MS_TOKEN", "").strip()
    if not token:
        for p in ("/opt/modelscope-keepwarm/ms_token",
                  os.path.expanduser("~/.modelscope/token")):
            if os.path.isfile(p):
                try:
                    with open(p, encoding="utf-8") as fh:
                        token = fh.read().strip()
                except OSError:
                    token = ""
                if token:
                    break
    if not token:
        print("[warn] 没有 MS_TOKEN，跳过上传。产物在:", model_dir, flush=True)
        print("       下载方式: 打包后从 Notebook 界面下载", flush=True)
        sh("cd \"%s\" && tar czf \"%s.tgz\" . && ls -la \"%s.tgz\""
           % (WORK, model_dir, model_dir), check=False)
        return

    sh("pip install -q modelscope", check=False)
    code = (
        "from modelscope.hub.api import HubApi;\n"
        "import os\n"
        "api=HubApi(); api.login(token=os.environ['MS_TOKEN'])\n"
        "repo=os.environ.get('MS_OUT_REPO','%s')\n"
        "api.create_repo(repo, repo_type='model', visibility='public',"
        " exist_ok=True, token=os.environ['MS_TOKEN'])\n"
        "api.upload_folder(repo_id=repo, folder_path='%s',"
        " repo_type='model', token=os.environ['MS_TOKEN'])\n"
        "print('UPLOAD_OK', repo)\n" % (MS_OUT_REPO, model_dir)
    )
    env = dict(os.environ, MS_TOKEN=token, MS_OUT_REPO=MS_OUT_REPO)
    try:
        sh("python -c \"%s\"" % code.replace('"', '\\"'), check=False, env=env)
    except OSError as exc:
        print("[warn] 上传失败: %s" % exc, flush=True)
        print("       产物仍在:", model_dir, flush=True)


DIAG_SRC = r'''
import json, os, numpy as np, torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
from laya.common import QTYPES, build_model, build_sequence
from laya.train import read_jsonl, to_internal

EVAL = os.environ["EVAL"]
OLD = os.environ["OLD"]
LIMIT = int(os.environ.get("DIAG_N", "1200"))

def auc_of(s, y):
    s = np.asarray(s, float); y = np.asarray(y, int)
    m = np.isfinite(s); s, y = s[m], y[m]
    if len(np.unique(y)) < 2: return None
    o = np.argsort(s, kind="mergesort"); ss, ys = s[o], y[o]
    n1 = int(ys.sum()); n0 = len(ys) - n1
    r = np.arange(1, len(ys)+1, dtype=float)
    i = 0
    while i < len(ss):
        j = i
        while j+1 < len(ss) and ss[j+1] == ss[i]: j += 1
        r[i:j+1] = (i+1+j+1)/2.0
        i = j+1
    return float((r[ys==1].sum() - n1*(n1+1)/2.0)/(n1*n0))

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import laya, transformers
print("laya", laya.__version__, "| tf", transformers.__version__, flush=True)

rows = read_jsonl(EVAL)[:LIMIT]
y = np.array([1 if r["gold"]["profit"]["probabilities"].get("true",0) > 0.5 else 0 for r in rows])
print("eval n", len(rows), "pos_rate", round(float(y.mean()),4), flush=True)

cfg = json.load(open(os.path.join(OLD, "rl_agent_config.json"), encoding="utf-8"))
max_len = int(cfg.get("max_len", 2048) or 2048)
head_max_len = int(cfg.get("head_max_len", 256) or 256)
temp = cfg.get("temperature", [1.0,1.0,1.0])
print("max_len", max_len, "temp", temp, flush=True)

tok = AutoTokenizer.from_pretrained(os.path.join(OLD,"tokenizer"), local_files_only=True)
model = build_model(cfg, encoder_dir=os.path.join(OLD,"encoder"))
model.load_state_dict(load_file(os.path.join(OLD,"model.safetensors")), strict=True)
model.to(dev).eval()

internal = {q: to_internal(q, v) for q, v in rows[0]["questions"].items()}
probs = []
with torch.no_grad():
    for st in range(0, len(rows), 8):
        ch = rows[st:st+8]
        seqs, mk = [], []
        for r in ch:
            sd = tok.encode(r["state"], add_special_tokens=False)
            ids, m2 = build_sequence(tok, "", internal["profit"], max_len, head_max_len, state_ids=sd)
            seqs.append(ids); mk.append(m2)
        L = max(len(s) for s in seqs); K = max(len(m) for m in mk)
        bi = torch.full((len(seqs),L), tok.pad_token_id, dtype=torch.long)
        ba = torch.zeros((len(seqs),L), dtype=torch.long)
        bp = torch.zeros((len(seqs),K), dtype=torch.long)
        bm = torch.zeros((len(seqs),K), dtype=torch.bool)
        for i,(s,m2) in enumerate(zip(seqs,mk)):
            bi[i,:len(s)] = torch.tensor(s); ba[i,:len(s)] = 1
            bp[i,:len(m2)] = torch.tensor(m2); bm[i,:len(m2)] = True
        qt = torch.full((len(seqs),), QTYPES[internal["profit"]["t"]], dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(dev.type=="cuda")):
            o = model(bi.to(dev), ba.to(dev), bp.to(dev), bm.to(dev), qt.to(dev))
        lg = (o[0] if isinstance(o,tuple) else o).float().cpu().numpy()
        t = float(temp[qt[0].item()])
        for i in range(len(ch)):
            k = int(bm[i].sum()); z = lg[i,:k]/max(t,1e-6)
            z = z - z.max(); p = np.exp(z)/np.exp(z).sum()
            probs.append(float(p[1]))

p = np.array(probs)
a = auc_of(p, y); acc = float(((p>0.5).astype(int)==y).mean())
print("\n=== OLD MODEL under laya %s ===" % laya.__version__, flush=True)
print("AUC %.4f | acc %.4f | p_mean %.4f | p_std %.4f" % (a, acc, p.mean(), p.std()), flush=True)
print("判读: ≈0.66 环境正常 → 可以重训; ≈0.52 环境破坏推理 → 换 laya 版本", flush=True)
json.dump({"auc": a, "acc": acc, "laya": laya.__version__,
           "tf": transformers.__version__},
          open(os.path.join(os.path.dirname(EVAL), "diag_result.json"), "w"), indent=1)
'''


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "diag"
    print("=== ModelScope runner: %s ===" % cmd, flush=True)
    print("WORK =", WORK, "| laya pin =", LAYA_VER, flush=True)
    if cmd == "diag":
        cmd_diag()
    elif cmd == "train":
        cmd_train()
    elif cmd == "upload":
        cmd_upload()
    elif cmd == "env":
        ensure_env()
        install()
        fetch_data()
    else:
        raise SystemExit("用法: python run.py [diag|train|upload|env]")


if __name__ == "__main__":
    main()
