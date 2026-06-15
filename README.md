# 造船安全低延迟语音问答系统：文本问答模型数据与训练

本项目面向“信息安全基础”期末作业 A 类任务，整理了造船与船厂安全领域多轮问答数据，并提供两类可复现实验入口：

- 生成式微调：基于 `Qwen/Qwen2.5-0.5B-Instruct` 的 LoRA/SFT 微调脚本。
- 低延迟基线：基于字符 n-gram TF-IDF 的检索式问答模型，可在 CPU 环境快速训练和演示。

## 数据集

原始数据分为四组：

```text
1-25/      76 条
26-50/     120 条
51-75/     135 条
76-100/    73 条
```

合计 **404 条 JSONL 多轮对话记录**。每条数据包含：

- `id`
- `category`
- `source_name`
- `source_url`
- `messages`

所有样本均包含 1 条 system prompt 和至少 2 轮 user-assistant 对话。

## 数据准备

```bash
python scripts/prepare_dataset.py
```

输出文件位于 `data/processed/`：

- `ship_qa_all.jsonl`
- `train.jsonl`
- `valid.jsonl`
- `test.jsonl`
- `dataset_stats.json`

默认按 8:1:1 切分训练、验证、测试集。

## CPU 低延迟基线

训练：

```bash
python scripts/train_retrieval_baseline.py
```

演示：

```bash
python scripts/chat_retrieval_baseline.py --question "船厂密闭空间作业前需要注意什么？"
```

该基线不需要下载大模型，适合用于课堂演示“低延迟问答”链路。

## 生成式模型微调

先安装依赖：

```bash
pip install -r requirements.txt
```

推荐 LoRA 微调：

```bash
python scripts/train_qwen_lora_sft.py \
  --model-name Qwen/Qwen2.5-0.5B-Instruct \
  --epochs 5 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --output-dir outputs/qwen-shipqa-lora
```

测试 LoRA 模型：

```bash
python scripts/infer_qwen_lora.py \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter-dir outputs/qwen-shipqa-lora \
  --question "船厂密闭空间作业前需要注意什么？"
```

当前机器若只有 CPU，建议运行检索式基线；LoRA 训练建议在 AutoDL 或其他 GPU 环境中完成。

## 已训练 LoRA 权重

`qwen_lora_adapter.zip` 超过 GitHub 单文件大小限制，已拆分到：

```text
artifacts/qwen_lora_adapter_parts/
```

进入该目录后按 README 说明合并分片，即可得到 `outputs/qwen-shipqa-lora/` 适配器目录。推理时仍需配合 `Qwen/Qwen2.5-0.5B-Instruct` 基座模型。
