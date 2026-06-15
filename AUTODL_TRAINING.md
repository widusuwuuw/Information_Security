# AutoDL 训练说明

本项目的最终有效路线是 **Qwen2.5-Instruct + LoRA/SFT**，并保留一个 CPU 可运行的低延迟检索式基线用于课堂演示。

## 1. 上传与解压

将项目压缩包上传到 AutoDL，例如 `/root/autodl-tmp/`，然后执行：

```bash
cd /root/autodl-tmp
unzip InformationSecurity_autodl_package.zip
cd InformationSecurity_autodl
```

## 2. 安装依赖

建议使用 Python 3.10 或 3.11，GPU 镜像中一般已包含 PyTorch/CUDA。

```bash
pip install -r requirements.txt
pip install -U peft
```

如果环境里已经预装了 `transformers 5.x`，建议使用 4.x 稳定版：

```bash
pip install -U "transformers>=4.40.0,<5.0.0" "datasets>=2.18.0" "accelerate>=0.29.0" "peft>=0.11.0"
```

如果 HuggingFace 下载不稳定，可设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 3. 准备训练数据

```bash
python scripts/prepare_dataset.py
```

生成文件位于 `data/processed/`：

- `ship_qa_all.jsonl`
- `train.jsonl`
- `valid.jsonl`
- `test.jsonl`
- `dataset_stats.json`

当前数据集规模：

- 总样本：404 条多轮对话记录
- 训练集：323 条
- 验证集：40 条
- 测试集：41 条
- 问答回合展开后：809 个问答回合

## 4. 训练 Qwen LoRA

推荐直接运行：

```bash
bash run_autodl_qwen_lora.sh
```

等价完整命令如下：

```bash
python scripts/train_qwen_lora_sft.py \
  --model-name Qwen/Qwen2.5-0.5B-Instruct \
  --max-length 768 \
  --epochs 5 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-4 \
  --output-dir outputs/qwen-shipqa-lora
```

训练完成后，LoRA adapter 保存在：

```text
outputs/qwen-shipqa-lora/
```

## 5. 推理测试

```bash
python scripts/infer_qwen_lora.py \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter-dir outputs/qwen-shipqa-lora \
  --question "船厂密闭空间作业前需要注意什么？"
```

如果显存充足，也可以把 `--model-name` 和 `--base-model` 换为更大的 Qwen Instruct 模型。

## 6. 使用已训练权重

仓库中提供了已训练 LoRA adapter 的 zip 分片：

```text
artifacts/qwen_lora_adapter_parts/
```

在 AutoDL/Linux 中进入该目录后合并：

```bash
cat qwen_lora_adapter.zip.part01 qwen_lora_adapter.zip.part02 qwen_lora_adapter.zip.part03 > qwen_lora_adapter.zip
unzip qwen_lora_adapter.zip
```

解压后应得到：

```text
outputs/qwen-shipqa-lora/
```

然后按第 5 节命令推理。

## 7. 低延迟检索基线

如果只需要先验证数据和课堂演示链路，可运行：

```bash
python scripts/train_retrieval_baseline.py
python scripts/chat_retrieval_baseline.py --question "船厂密闭空间作业前需要注意什么？"
```

该基线不依赖大模型，速度快，并会输出参考来源，适合展示“低延迟问答”部分。

## 8. 常见问题

### CUDA 显存不够

保持：

```bash
--batch-size 1 --gradient-accumulation-steps 8
```

必要时降低 `--max-length`。

### 模型下载失败

设置 HuggingFace 镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

或提前把基座模型下载到 AutoDL 数据盘，再把 `--model-name` / `--base-model` 改成本地模型路径。

### CPU 训练太慢

生成式微调建议使用 GPU。CPU 只建议运行数据准备和检索式基线。
