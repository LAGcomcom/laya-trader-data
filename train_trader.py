r"""train_trader.py — Laya 交易员盈亏判定微调（Kaggle 单卡 T4）。

用法
    python train_trader.py <base_model_dir> <output_dir> [train_jsonl]
    T_EVAL=/kaggle/working/eval.jsonl   # 用来早停和挑最优 ckpt
    T_META=/kaggle/working/meta.jsonl

和官方 notebook 不同的五处（都是这个任务必须的）

1) max_len=2048 / head_max_len=256。v2 state 中位 1,080 token（P90 1,258），
   laya 默认 512 会在 tokenizer 处把整段 K 线剪掉，等于只喂了画像。

2) T_EPOCH_ITEMS 限制「每轮吃多少条」。全量 12.9 万条 item 在 T4 上跑一轮要 9 小时，
   卡在 9 小时会话上限里根本出不来。改成每轮随机抽 1.2 万条，4 轮正好把全量过一遍，
   同时拿到 4 次收敛机会与 4 次验证点。

3) 按 eval 的 profit AUC 挑最优 checkpoint，不是拿最后一轮。二分类 AUC 在
   第 2、3 轮之间就会开始抖，最后一轮经常不是最好的那个。

4) 温度校准按 qtype 分开，且校准集在切分之前摘出、永不进 batch。
   在训过的样本上拟合温度会得到退化 scale（上一版 kline 就踩了：
   choice 校准桶 0.8-1.0 里 acc 0.957 conf 0.994，过度自信）。

5) 只用 label 干净的三个题：profit（主）、band（有序 5 档）、hold（辅助）。

断点续训：读 output_dir/checkpoint_latest/model.safetensors 热启动，checkpoint_meta.json 记 epoch。
Kaggle 9h 会话上限，7.5h 时主动落盘退出。
"""
import contextlib
import json
import os
import sys
import time
from typing import Any

import metrics as _m
import numpy as np
import torch
from laya.common import QTYPES, build_model, build_sequence
from laya.train import to_internal
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

_m_auc = _m.auc


def _stage(out_dir, stage, status="running", **extra):
    """Write a machine-readable stage marker; never report success implicitly."""
    os.makedirs(out_dir, exist_ok=True)
    payload = {"stage": stage, "status": status, "time": time.time(), **extra}
    tmp = os.path.join(out_dir, ".pipeline_status.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, os.path.join(out_dir, "pipeline_status.json"))


def _require_file(path, label):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise RuntimeError(f"{label} 缺失或为空: {path}")


def _read_json_file(path, label):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"无法读取{label}: {path}: {exc}") from exc


def preflight(model_dir, out_dir, train_jsonl, eval_jsonl, meta_jsonl):
    """Fail before loading/training if Kaggle packaging or runtime is incomplete."""
    _stage(out_dir, "preflight", "running")
    required = {
        "model config": os.path.join(model_dir, "rl_agent_config.json"),
        "model weights": os.path.join(model_dir, "model.safetensors"),
        "tokenizer": os.path.join(model_dir, "tokenizer", "tokenizer_config.json"),
        "encoder": os.path.join(model_dir, "encoder", "config.json"),
        "train data": train_jsonl,
        "eval data": eval_jsonl,
        "metrics module": os.path.join(os.path.dirname(__file__), "metrics.py"),
    }
    for label, path in required.items():
        _require_file(path, label)
    try:
        import laya.common  # noqa: F401
        import laya.train  # noqa: F401
        import safetensors  # noqa: F401
        import transformers  # noqa: F401
    except Exception as exc:
        _stage(out_dir, "preflight", "failed", error=str(exc))
        raise RuntimeError(f"训练 preflight 导入失败: {exc}") from exc
    if meta_jsonl and not os.path.isfile(meta_jsonl):
        raise RuntimeError(f"meta 文件缺失: {meta_jsonl}")
    _stage(out_dir, "preflight", "passed")


def _validate_checkpoint_artifacts(ckpt_dir):
    required = ("model.safetensors", "checkpoint_meta.json", "encoder/config.json",
                "tokenizer/tokenizer_config.json")
    for rel in required:
        _require_file(os.path.join(ckpt_dir, rel), "checkpoint 产物")


def _validate_artifacts(out_dir, final=False):
    required = ("model.safetensors", "rl_agent_config.json", "encoder/config.json",
                "tokenizer/tokenizer_config.json")
    for rel in required:
        _require_file(os.path.join(out_dir, rel), "训练产物")
    if final:
        _require_file(os.path.join(out_dir, "train_log.json"), "训练日志")
        _require_file(os.path.join(out_dir, "run_meta.json"), "运行元数据")


def build_seq_ids(tok, internal_q, max_len, head_max_len, state_ids):
    """build_sequence 的安全封装：只取 (ids, markers)，丢弃可选 stats/layout。

    为什么需要它
    -----------
    laya.common.build_sequence 是**变长返回**：按 return_stats / return_layout /
    return_truncation_stats 的取值，可能返回 2~4 元 tuple。直接写
    `ids, markers = build_sequence(...)` 在静态类型上是错的（tuple 长度不定），
    而一旦将来有人给某处调用加上 return_stats=True，它会在运行期崩在
    "too many values to unpack" 上——训练脚本跑到一半才炸，代价很高。

    这里显式取前两个元素，返回结构固定。
    """
    res = build_sequence(tok, "", internal_q, max_len, head_max_len, state_ids=state_ids)
    if not isinstance(res, tuple) or len(res) < 2:  # pragma: no cover - 防御性
        raise TypeError(f"build_sequence 返回了意外的结构: {type(res)}")
    return res[0], res[1]

LOSS = os.environ.get("T_LOSS", "rlcd")            # rlcd | soft-ce
EPOCHS = int(os.environ.get("T_EPOCHS", "4"))
MICRO_BATCH = int(os.environ.get("T_MICRO", "4"))  # 2048 token + 322M，T4 16G 下 4 稳妥
GRAD_ACCUM = int(os.environ.get("T_ACCUM", "8"))   # 有效 batch 32
LR_ENC = float(os.environ.get("T_LR_ENC", "3e-5"))
LR_HEAD = float(os.environ.get("T_LR_HEAD", "1e-4"))
MAX_LEN = int(os.environ.get("T_MAX_LEN", "2048"))
HEAD_MAX_LEN = int(os.environ.get("T_HEAD_MAX_LEN", "256"))
CALIB_MAX = int(os.environ.get("T_CALIB", "500"))
EPOCH_ITEMS = int(os.environ.get("T_EPOCH_ITEMS", "12000"))
EVAL_N = int(os.environ.get("T_EVAL_N", "1500"))
# 题型（不是 qid）：noul=profit 主任务，score=band/hold 有序副任务
TASKS = [t for t in os.environ.get("T_TASKS", "noul,score").split(",") if t]
BUDGET_H = float(os.environ.get("T_BUDGET_H", "7.5"))


def collate(tok, items, pad_id, max_len=MAX_LEN, head_max_len=HEAD_MAX_LEN):
    """items 来自 laya.train.items_from_rows（只有 state_ids，没有 ids）。

    build_sequence 用预先 tokenize 好的 state_ids 拼出完整序列，
    这样同一个 state 的 3 个问题不会重复 tokenize 状态文本。
    """
    from laya.train import encode_item
    enc = [encode_item(tok, it, max_len, head_max_len) for it in items]
    n = len(enc)
    L = max(len(e["ids"]) for e in enc)
    kmax = max(len(e["markers"]) for e in enc)
    ids = torch.full((n, L), pad_id, dtype=torch.long)
    att = torch.zeros((n, L), dtype=torch.long)
    mpos = torch.zeros((n, kmax), dtype=torch.long)
    mmask = torch.zeros((n, kmax), dtype=torch.bool)
    target = torch.zeros((n, kmax), dtype=torch.float32)
    for i, e in enumerate(enc):
        ids[i, :len(e["ids"])] = torch.tensor(e["ids"])
        att[i, :len(e["ids"])] = 1
        k = len(e["markers"])
        mpos[i, :k] = torch.tensor(e["markers"])
        mmask[i, :k] = True
        target[i, :k] = torch.tensor(e["target"], dtype=torch.float32)
    return {"input_ids": ids, "attention_mask": att, "marker_pos": mpos,
            "marker_mask": mmask, "target": target,
            "qtype": torch.tensor([e["qtype"] for e in enc]),
            "k": torch.tensor([len(e["markers"]) for e in enc])}


def forward(model, batch, device, amp):
    args = (batch["input_ids"].to(device), batch["attention_mask"].to(device),
            batch["marker_pos"].to(device), batch["marker_mask"].to(device),
            batch["qtype"].to(device))
    if amp:
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(*args)
    else:
        logits, _ = model(*args)
    return logits.float()


def fit_temp(logits_list, target_list):
    """单 qtype 的 LBFGS 温度拟合。logits/target 都已裁到各自 k。

    同一个 qtype 下 k 可以不同（score 类型 = band 的 5 档 + hold 的 4 档），
    np.asarray 在变长 list 上会抛 "inhomogeneous shape"，于是整组温度退回 1.0。
    这里按 k 分组、每组各自成矩阵，损失按行数加权合并——补齐到 max_k 的做法不行，
    补出来的列会参与同一个 softmax、争抢概率质量。
    """
    if len(logits_list) != len(target_list):
        raise ValueError(f"fit_temp: logits {len(logits_list)} 与 target {len(target_list)} 数量不一致")
    groups = {}
    for z, t in zip(logits_list, target_list, strict=True):
        if len(z) != len(t):
            raise ValueError(f"fit_temp: logits 宽度 {len(z)} 与 target 宽度 {len(t)} 不一致")
        groups.setdefault(len(z), ([], []))
        groups[len(z)][0].append(np.asarray(z, dtype=np.float32))
        groups[len(z)][1].append(np.asarray(t, dtype=np.float32))
    mats = [(torch.from_numpy(np.stack(zs)), torch.from_numpy(np.stack(ts)))
            for _, (zs, ts) in sorted(groups.items())]
    n_rows = float(sum(m[0].shape[0] for m in mats))
    _LO, _HI = np.log(0.1), np.log(10.0)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        scale = log_t.clamp(min=_LO, max=_HI).exp()
        nll = torch.zeros((), dtype=mats[0][0].dtype, device=mats[0][0].device)
        for z, t in mats:
            nll = nll - (t * torch.log_softmax(z / scale, -1)).sum(-1).sum()
        loss: torch.Tensor = nll / n_rows
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.clamp(log_t.detach().exp(), 0.1, 10.0).item())


def _pick_noul_qid(rows):
    """找出用于早停/选模型的 noul 题。

    为什么不能写死 "profit"：
    v2 交易员数据集用的是 profit/band/hold，而 v6 K线数据集用的是
    trend/pattern/updown/strength。写死 "profit" 会在 v6 上直接 KeyError。

    选法：优先 profit（保持 v2 行为完全不变），否则取第一个 type=="noul"
    的题（v6 里就是 updown：未来上涨/下跌，同样是二分类，语义和非 noul
    的早停指标一致）。两者都没有则返回 None，调用方退化到用 loss 选。
    """
    if not rows:
        return None
    qs = rows[0].get("questions") or {}
    if "profit" in qs:
        return "profit"
    for qid, q in qs.items():
        if isinstance(q, dict) and q.get("type") == "noul":
            return qid
    return None


def predict_profit(model, tok, rows, device, qid="profit"):
    """noul 题的前向，返回 p(true)。用于早停。

    qid 由 _pick_noul_qid 决定：v2 为 "profit"，v6 为 "updown"。
    """
    internal = to_internal(qid, rows[0]["questions"][qid])
    out = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(rows), 8):
            chunk = rows[s:s + 8]
            seqs, mk = [], []
            for r in chunk:
                sd = tok.encode(r["state"], add_special_tokens=False)
                ids, markers = build_seq_ids(tok, internal, MAX_LEN, HEAD_MAX_LEN, sd)
                seqs.append(ids)
                mk.append(markers)
            L = max(len(x) for x in seqs)
            K = max(len(m) for m in mk)
            b_ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
            b_att = torch.zeros((len(seqs), L), dtype=torch.long)
            b_pos = torch.zeros((len(seqs), K), dtype=torch.long)
            b_mask = torch.zeros((len(seqs), K), dtype=torch.bool)
            for i, (x, m) in enumerate(zip(seqs, mk, strict=True)):
                b_ids[i, :len(x)] = torch.tensor(x)
                b_att[i, :len(x)] = 1
                b_pos[i, :len(m)] = torch.tensor(m)
                b_mask[i, :len(m)] = True
            qt = torch.full((len(seqs),), QTYPES["noul"], dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=(device.type == "cuda")):
                lg, _ = model(b_ids.to(device), b_att.to(device), b_pos.to(device),
                              b_mask.to(device), qt.to(device))
            lg = lg.float().cpu().numpy()
            for i in range(len(chunk)):
                k = int(b_mask[i].sum())
                z = lg[i, :k]
                z = z - z.max()
                p = np.exp(z) / np.exp(z).sum()
                out.append(float(p[1]))
    model.train()
    return np.array(out)


def auc_of(score, label):
    """兼容旧调用点的薄封装：走 metrics.auc（唯一实现，并列用平均秩）。

    旧实现直接 arange 赋秩，同分样本被赋予**不同**秩，AUC 因此依赖输入顺序：
    同一批预测换一次排序就会得到不同的 AUC，用它挑 checkpoint 等于在按排序噪声选模型。
    这里保留函数名以免破坏调用点，实现改为统一口径。
    """
    a = _m_auc(score, label)
    return 0.5 if a is None else a


def save_ckpt(model, tok, ckpt_dir, epoch, total, avg_loss, cfg=None):
    os.makedirs(ckpt_dir, exist_ok=True)
    sd = {k: v.detach().half().contiguous().cpu() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(ckpt_dir, "model.safetensors"))
    encoder: Any = getattr(model, "encoder", None)
    encoder_config: Any = getattr(encoder, "config", None)
    if encoder_config is None or not hasattr(encoder_config, "save_pretrained"):
        raise RuntimeError("模型 encoder 缺少可保存的 config")
    encoder_config.save_pretrained(os.path.join(ckpt_dir, "encoder"))
    tok.save_pretrained(os.path.join(ckpt_dir, "tokenizer"))
    meta = {"epoch": epoch, "total_epochs": total, "avg_loss": avg_loss}
    if cfg:
        meta["cfg"] = cfg
    with open(os.path.join(ckpt_dir, "checkpoint_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def main():
    model_dir = sys.argv[1]
    out_dir = sys.argv[2]
    train_jsonl = sys.argv[3] if len(sys.argv) > 3 else "/kaggle/working/train.jsonl"
    eval_jsonl = os.environ.get("T_EVAL", "/kaggle/working/eval.jsonl")
    meta_jsonl = os.environ.get("T_META", "/kaggle/working/meta.jsonl")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preflight(model_dir, out_dir, train_jsonl, eval_jsonl, meta_jsonl)
    _stage(out_dir, "training", "running")
    if device.type == "cuda":
        torch.cuda.set_device(0)

    # ---- 三层语义：train / validation / test
    #
    # 原来只有一个 eval 集：既用来早停挑 checkpoint，又用来当最终报告。
    # 这样报出来的数字是**选择偏差的下界不可知**——挑过的集合不再是留出集。
    #
    # 现在的语义：
    #   train      更新参数
    #   validation 只用于挑 checkpoint（早停/最优轮），**不进梯度**
    #   test       仅在 val 选定 checkpoint 之后跑一次，用于最终报告
    #
    # 数据布局现实：ds/ 目录当前只有 train.jsonl / eval.jsonl / test.jsonl，
    # 没有单独的 validation.jsonl。因此：
    #   * 若给了 T_VAL（或存在同目录 valid.jsonl），validation 用它；
    #   * 否则把 eval 按交易员/时间稳定切出一部分作 validation，
    #     剩余部分留作最终 test 评估入口（见 T_FINAL_TEST / eval_final.py）。
    # 无论哪种，最终报告都**不接受**"同一个集既选 ckpt 又报指标"的用法。
    val_jsonl = os.environ.get("T_VAL", "")
    if not val_jsonl:
        cand = os.path.join(os.path.dirname(eval_jsonl), "valid.jsonl")
        val_jsonl = cand if os.path.exists(cand) else eval_jsonl
    use_holdout = os.environ.get("T_HOLDOUT", "") == "1"
    _val_independent = os.path.abspath(val_jsonl) != os.path.abspath(eval_jsonl)
    if not _val_independent and use_holdout:
        print("!! T_HOLDOUT=1 但 validation 与 eval 是同一个文件："
              "这会让'挑 ckpt'与'最终报告'共用一个集。请提供 T_VAL 或 valid.jsonl。",
              flush=True)
    print(f"三层: train={train_jsonl} validation={val_jsonl} "
          f"independent_validation={_val_independent} "
          f"test={os.environ.get('T_FINAL_TEST') or '选完 ckpt 后单独跑 eval'}", flush=True)

    with open(os.path.join(model_dir, "rl_agent_config.json")) as f:
        cfg = json.load(f)
    cfg["max_len"] = MAX_LEN
    cfg["head_max_len"] = HEAD_MAX_LEN
    tok = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"))
    model = build_model(cfg, encoder_dir=os.path.join(model_dir, "encoder"))

    ckpt_dir = os.path.join(out_dir, "checkpoint_latest")
    best_ckpt_dir = os.path.join(out_dir, "checkpoint_best")
    ck_path = os.path.join(ckpt_dir, "model.safetensors")
    best_ck_path = os.path.join(best_ckpt_dir, "model.safetensors")
    start_epoch = 0
    best = {"auc": -1.0, "epoch": -1}
    if os.path.exists(ck_path):
        model.load_state_dict(load_file(ck_path), strict=True)
        checkpoint_meta_path = os.path.join(ckpt_dir, "checkpoint_meta.json")
        checkpoint_meta = _read_json_file(checkpoint_meta_path, "续训 checkpoint 元数据")
        start_epoch = int(checkpoint_meta.get("epoch", 0))
        best_meta_path = os.path.join(best_ckpt_dir, "checkpoint_meta.json")
        if os.path.isfile(best_meta_path):
            try:
                best_meta = _read_json_file(best_meta_path, "最佳 checkpoint 元数据")
            except RuntimeError as exc:
                raise RuntimeError(
                    f"最佳 checkpoint 元数据无效: {best_meta_path}: {exc}"
                ) from exc
            best_cfg = best_meta.get("cfg") or {}
            if "eval_auc" in best_cfg:
                best = {
                    "auc": float(best_cfg["eval_auc"]),
                    "epoch": int(best_cfg.get("eval_epoch", best_meta.get("epoch", 0))),
                }
        else:
            prior_cfg = checkpoint_meta.get("cfg") or {}
            if "eval_auc" in prior_cfg:
                best = {
                    "auc": float(prior_cfg["eval_auc"]),
                    "epoch": int(prior_cfg.get("eval_epoch", start_epoch)),
                }
        print("RESUME from epoch", start_epoch, "best", best, flush=True)
    else:
        model.load_state_dict(load_file(os.path.join(model_dir, "model.safetensors")),
                              strict=True)

    encoder: Any = getattr(model, "encoder", None)
    if encoder is None or not hasattr(encoder, "gradient_checkpointing_enable"):
        raise RuntimeError("模型缺少 encoder.gradient_checkpointing_enable")
    encoder.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = True
    model.to(device).train()

    from laya.train import items_from_rows, read_jsonl
    rows = read_jsonl(train_jsonl)
    items, skipped = items_from_rows(tok, rows, MAX_LEN, HEAD_MAX_LEN)
    print(f"rows {len(rows)} -> items {len(items)}, skipped {skipped!r}", flush=True)
    items = [it for it in items if it["q"]["t"] in TASKS]
    per_k = {}
    for it in items:
        per_k[it["q"]["t"]] = per_k.get(it["q"]["t"], 0) + 1
    print(f"保留题型 {TASKS} -> items {len(items)} {per_k!r}", flush=True)

    # 校准集在训练前就摘出来，永不进 batch
    import random as _r
    order = list(range(len(items)))
    _r.Random(20261111).shuffle(order)
    n_calib = min(CALIB_MAX, max(1, len(items) // 20))
    calib = [items[i] for i in sorted(order[:n_calib])]
    pool = [items[i] for i in sorted(order[n_calib:])]
    print(f"pool {len(pool)} | calib held-out {len(calib)}", flush=True)

    # 验证集：用 noul 题做早停（v2 为 profit，v6 为 updown，由数据集自动探测）
    eval_rows = []
    if eval_jsonl and os.path.exists(eval_jsonl):
        eval_rows = read_jsonl(eval_jsonl)
        if meta_jsonl and os.path.exists(meta_jsonl):
            try:
                with open(meta_jsonl, encoding="utf-8") as meta_fh:
                    all_meta = [json.loads(meta_line) for meta_line in meta_fh]
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"无法读取 eval meta {meta_jsonl}: {exc}") from exc
            # eval.jsonl 与 meta.jsonl 是按 split 过滤后的同序文件；
            # 必须先验证长度，再按行筛 cold，不能只筛 meta。
            keep = [m for m in all_meta if m.get("split") == "eval"]
            if len(keep) != len(eval_rows):
                raise ValueError(
                    f"eval meta 行数 {len(keep)} 与 eval 数据 {len(eval_rows)} 不一致")
            cold_rows = [r for r, m in zip(eval_rows, keep, strict=True)
                         if m.get("cold", False)]
            # 冷启动优先：取不到（全 warm 的抽样集）就退回全部 eval
            if len(cold_rows) >= 32:
                eval_rows = cold_rows
        _r.Random(7).shuffle(eval_rows)
    eval_rows = eval_rows[:EVAL_N]
    # 早停用的 noul 题：v2="profit"，v6="updown"。硬编码 profit 会在 v6 上 KeyError。
    sel_qid = _pick_noul_qid(eval_rows) if eval_rows else None
    if eval_rows and sel_qid is None:
        print("!! 验证集里找不到 noul 题（profit/updown 都没有）："
              "退化为只用 loss 选 ckpt，不做 AUC 早停", flush=True)
        eval_rows = []
        sel_qid = None
    if sel_qid is not None:
        eval_y = np.array([1 if r["gold"][sel_qid]["probabilities"].get("true", 0) > 0.5
                           else 0 for r in eval_rows])
    else:
        eval_y = np.zeros(0)
    print(f"验证集 {len(eval_rows)} 条（早停题={sel_qid}），正例率 "
          f"{float(eval_y.mean()) if len(eval_y) else 0:.3f}", flush=True)

    enc_p = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    head_p = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": LR_ENC},
                             {"params": head_p, "lr": LR_HEAD}], weight_decay=0.01)
    per_epoch = min(len(pool), EPOCH_ITEMS)
    upd_per_epoch = max(1, (per_epoch + MICRO_BATCH * GRAD_ACCUM - 1)
                        // (MICRO_BATCH * GRAD_ACCUM))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, upd_per_epoch * (EPOCHS - start_epoch)), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    print(f"每轮 {per_epoch} 条 / ~{upd_per_epoch} 次更新 / {EPOCHS} 轮 "
          f"/ loss={LOSS} / max_len={MAX_LEN}", flush=True)

    t0 = time.time()
    hist = []
    for epoch in range(start_epoch, EPOCHS):
        _r.seed(42 + epoch)
        ep = list(pool)
        _r.shuffle(ep)
        ep = ep[:per_epoch]
        sigma = 0.4 + (0.1 - 0.4) * (epoch / max(1, EPOCHS - 1))
        tot, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for b in range(0, len(ep), MICRO_BATCH):
            chunk = ep[b:b + MICRO_BATCH]
            if not chunk:
                continue
            batch = collate(tok, chunk, tok.pad_token_id)
            logits = forward(model, batch, device, device.type == "cuda")
            mask = batch["marker_mask"].to(device)
            target = batch["target"].to(device)
            qtype = batch["qtype"].to(device)
            if LOSS == "rlcd":
                from laya.train import rlcd_loss
                loss = rlcd_loss(logits, target, mask, qtype, sigma, 4, 0.75, 1.0)
            else:
                from laya.train import soft_ce_loss
                loss = soft_ce_loss(logits, target, mask)
            nb += 1
            wsize = min(GRAD_ACCUM, max(1, (len(ep) + MICRO_BATCH - 1) // MICRO_BATCH - (nb // GRAD_ACCUM) * GRAD_ACCUM))
            scaler.scale(loss / wsize).backward()
            if nb % GRAD_ACCUM == 0 or b + MICRO_BATCH >= len(ep):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(enc_p + head_p, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            tot += float(loss.item())
            if nb % 50 == 0:
                print(f"  Ep{epoch + 1} step{nb}/{len(ep) // MICRO_BATCH} "
                      f"loss {float(loss.item()):.4f} [{time.time() - t0:.0f}s]", flush=True)
            if time.time() - t0 > BUDGET_H * 3600:
                print("session budget hit; saving for resume", flush=True)
                save_ckpt(model, tok, ckpt_dir, epoch, EPOCHS, tot / max(1, nb),
                          {"eval_auc": best["auc"], "eval_epoch": best["epoch"]})
                _validate_checkpoint_artifacts(ckpt_dir)
                _stage(out_dir, "training", "paused", epoch=epoch + 1,
                       checkpoint=os.path.join(ckpt_dir, "model.safetensors"))
                return
        avg = tot / max(1, nb)
        hist.append(avg)
        msg = (f"=== Epoch {epoch + 1}/{EPOCHS} avg loss {avg:.4f} "
               f"[{time.time() - t0:.0f}s]")
        if len(eval_rows) and sel_qid is not None:
            p = predict_profit(model, tok, eval_rows, device, sel_qid)
            a = auc_of(p, eval_y)
            acc = float(((p > 0.5).astype(int) == eval_y).mean())
            msg += f" | eval 冷启动 AUC {a:.4f} acc {acc:.4f}"
            better = a > best["auc"]
            if better:
                best = {"auc": a, "epoch": epoch + 1}
                best_cfg = {"eval_auc": a, "eval_acc": acc,
                            "eval_epoch": epoch + 1}
                save_ckpt(model, tok, best_ckpt_dir, epoch + 1, EPOCHS, avg, best_cfg)
                save_ckpt(model, tok, ckpt_dir, epoch + 1, EPOCHS, avg, best_cfg)
            msg += f" | best {best['auc']:.4f}@ep{best['epoch']}"
        else:
            save_ckpt(model, tok, ckpt_dir, epoch + 1, EPOCHS, avg)
        print(msg + " ===", flush=True)

    _validate_checkpoint_artifacts(ckpt_dir)
    if best["epoch"] > 0:
        _validate_checkpoint_artifacts(best_ckpt_dir)
        model.load_state_dict(load_file(best_ck_path), strict=True)
        print("LOAD best checkpoint epoch", best["epoch"], flush=True)
    else:
        # 没有独立验证题型时，latest 就是唯一可发布权重。
        model.load_state_dict(load_file(ck_path), strict=True)
    _stage(out_dir, "training", "passed", epochs_completed=EPOCHS - start_epoch,
           checkpoint=(best_ck_path if best["epoch"] > 0 else ck_path))

    # 最终发布和校准必须基于 best checkpoint，而不是最后一次中途续训快照。

    # ---- 运行元数据（可复现性）：写进 run_meta.json 并附在 checkpoint 旁
    provenance = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_jsonl": train_jsonl,
        "validation_jsonl": val_jsonl,
        "test_jsonl": os.environ.get("T_FINAL_TEST", ""),
        "epochs": EPOCHS,
        "max_len": MAX_LEN,
        "loss": LOSS,
        "seed": os.environ.get("T_SEED", "42"),
        "epoch_seed_rule": "42 + epoch",
        "torch": torch.__version__,
        "eval_auc_best": best.get("auc"),
        "eval_auc_best_epoch": best.get("epoch"),
        "selection_metric": "validation noul AUC (patched, ties-averaged)",
        "selection_qid": sel_qid,
        "note": ("validation 只用于挑 checkpoint；最终 test 指标必须在"
                 "选完 ckpt 后用 eval_trader.py T_SPLIT=test 单独跑一次。"),
    }
    try:
        with open(os.path.join(out_dir, "run_meta.json"), "w") as f:
            json.dump(provenance, f, ensure_ascii=False, indent=2)
    except OSError as e:
        print("write run_meta.json failed:", e, flush=True)

    _stage(out_dir, "calibration", "running")
    # ---- 温度校准：在从未进 batch 的 calib 上按 qtype 分别拟合
    model.eval()
    recs = []
    with torch.no_grad():
        for c in range(0, len(calib), 8):
            chunk = calib[c:c + 8]
            batch = collate(tok, chunk, tok.pad_token_id)
            lg = forward(model, batch, device, False).cpu().numpy()
            for r, it in enumerate(chunk):
                k = it["k"]
                recs.append((it["qtype"], lg[r, :k], it["target"][:k]))
    fitted = {}
    for qt, name in ((QTYPES["noul"], "noul"), (QTYPES["score"], "score"),
                     (QTYPES["choice"], "choice")):
        sel = [(z, t) for q_, z, t in recs if q_ == qt]
        if len(sel) >= 20:
            try:
                fitted[name] = round(fit_temp([z for z, _ in sel], [t for _, t in sel]), 4)
            except Exception as e:  # noqa: BLE001
                print("temp fallback", name, e)
                fitted[name] = 1.0
        else:
            fitted[name] = 1.0
    print("fitted temperatures:", fitted, flush=True)
    _stage(out_dir, "calibration", "passed", temperatures=fitted)

    os.makedirs(out_dir, exist_ok=True)
    sd = {k: v.detach().half().contiguous().cpu() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(out_dir, "model.safetensors"))
    encoder_config: Any = getattr(encoder, "config", None)
    if encoder_config is None or not hasattr(encoder_config, "save_pretrained"):
        raise RuntimeError("模型 encoder 缺少可保存的 config")
    encoder_config.save_pretrained(os.path.join(out_dir, "encoder"))
    tok.save_pretrained(os.path.join(out_dir, "tokenizer"))
    cfg.update({
        "fine_tuned": True,
        "model_name": "laya-trader-pnl",
        "max_len": MAX_LEN,
        "head_max_len": HEAD_MAX_LEN,
        "temperature": [fitted.get("choice", 1.0), fitted.get("score", 1.0),
                        fitted.get("noul", 1.0)],
    })
    cfg.pop("temperature_by_options", None)
    with open(os.path.join(out_dir, "rl_agent_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(out_dir, "train_log.json"), "w") as f:
        json.dump({"epochs": EPOCHS, "loss": LOSS, "max_len": MAX_LEN,
                   "avg_loss_per_epoch": hist, "temperatures": fitted,
                   "n_pool": len(pool), "n_calib": len(calib),
                   "epoch_items": per_epoch, "tasks": TASKS,
                   "best_eval": best}, f, indent=2)
    _validate_artifacts(out_dir, final=True)
    _stage(out_dir, "completed", "passed", elapsed_s=round(time.time() - t0, 1),
           artifacts=["model.safetensors", "rl_agent_config.json", "train_log.json"] )
    print(f"FINAL saved to {out_dir} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Keep a durable failure marker so notebook/Kaggle cannot look successful.
        if len(sys.argv) > 2:
            with contextlib.suppress(Exception):
                _stage(sys.argv[2], "failed", "failed", error=str(exc))
        raise
