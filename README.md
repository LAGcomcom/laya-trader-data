# Laya Trader Clean v1

quality-v2 primary 层训练数据（47,469 行），用于 laya-trader-pnl 复训对比。

- 严格 PIT：入口特征 + 严格交易员画像
- 原始 `positions.csv.gz` 未修改
- 清洗规则与指纹见 release 附件 `report.json`
- 关键修正：
  - canonical `notional` 对比导出 `positions.notional`（而非累计成交额 `sum_o`）
  - 用开仓前段去重 bar 数取代全生命周期原生占比

数据文件在 release `clean-v1`：`train.jsonl.gz` / `eval.jsonl.gz` / `meta.jsonl.gz` / `test.jsonl.gz`
