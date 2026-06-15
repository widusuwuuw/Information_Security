# AutoDL 训练说明

本压缩包用于在 AutoDL GPU 环境中训练“造船安全低延迟语音问答系统”的文本问答模型。

## 1. 上传与解压

将压缩包上传到 AutoDL，例如 `/root/autodl-tmp/`，然后执行：

```bash
cd /root/autodl-tmp
unzip InformationSecurity_autodl_package.zip
cd InformationSecurity_autodl
```

## 2. 安装依赖

建议使用 Python 3.10 或 3.11，GPU 镜像中一般已包含 PyTorch/CUDA。

```bash
pip install -r requirements.txt
```

如果环境里已经预装了 `transformers 5.x`，建议先按本项目要求降级到 4.x 稳定版：

```bash
pip install -U "transformers>=4.40.0,<5.0.0" "datasets>=2.18.0" "accelerate>=0.29.0"
```

如果下载 HuggingFace 模型较慢，可设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 3. 准备训练数据

```bash
python scripts/prepare_dataset.py
```

生成文件位于：

```text
data/processed/
```

其中：

- `train.jsonl`、`valid.jsonl`、`test.jsonl` 为标准聊天格式数据。
- `train_gpt2_dialog.jsonl`、`valid_gpt2_dialog.jsonl` 为 GPT2-Dialogbot 微调文本格式。

## 4. 训练 GPT2-Dialogbot 生成式模型

推荐最终路线是 **Qwen2.5-Instruct + LoRA**。作业要求中的 GPT2-Dialogbot 和 ChatGLM 是示例模型，题目允许替换；Qwen2.5-Instruct 是更强的中文指令模型，更适合少量领域数据微调。

### 推荐：Qwen2.5-Instruct + LoRA

安装 LoRA 依赖：

```bash
pip install -U peft
```

训练：

```bash
bash run_autodl_qwen_lora.sh
```

等价命令如下：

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

训练完成后测试：

```bash
python scripts/infer_qwen_lora.py \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter-dir outputs/qwen-shipqa-lora \
  --question "船厂密闭空间作业前需要注意什么？"
```

如果显存充足，也可以将 `--model-name` 和 `--base-model` 换为：

```text
Qwen/Qwen2.5-1.5B-Instruct
```

### 备选实验：GPT2-Dialogbot

推荐使用 SFT 训练脚本。它会把多轮对话展开为“问题 prompt -> assistant 答案”的监督样本，并只对答案部分计算 loss，生成质量通常比整段文本续写训练更稳定：

```bash
bash run_autodl_sft_train.sh
```

等价命令如下：

```bash
python scripts/train_hf_gpt2_sft.py \
  --model-name shibing624/gpt2-dialogbot-base-chinese \
  --max-length 300 \
  --epochs 8 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 5e-5 \
  --prompt-style native \
  --output-dir outputs/gpt2-dialogbot-shipqa-native-sft
```

训练完成后，模型保存在：

```text
outputs/gpt2-dialogbot-shipqa-native-sft/
```

如果只想复现早期整段文本续写式训练，也可以运行：

```bash
python scripts/train_hf_gpt2_dialogbot.py \
  --model-name shibing624/gpt2-dialogbot-base-chinese \
  --epochs 3 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --output-dir outputs/gpt2-dialogbot-shipqa
```

如果显存充足，可以改为：

```bash
python scripts/train_hf_gpt2_dialogbot.py \
  --model-name shibing624/gpt2-dialogbot-base-chinese \
  --epochs 3 \
  --batch-size 2 \
  --gradient-accumulation-steps 4 \
  --output-dir outputs/gpt2-dialogbot-shipqa
```

训练完成后可运行生成式问答测试：

```bash
python scripts/infer_hf_gpt2_dialogbot.py \
  --model-dir outputs/gpt2-dialogbot-shipqa-native-sft \
  --question "船厂密闭空间作业前需要注意什么？"
```

也可以不传 `--question`，脚本会自动测试 3 个示例问题：

```bash
python scripts/infer_hf_gpt2_dialogbot.py --model-dir outputs/gpt2-dialogbot-shipqa-native-sft
```

如果生成式 GPT2 输出质量仍不稳定，最终课堂演示建议使用低延迟检索增强问答：

```bash
bash run_final_demo.sh
```

该脚本会训练 TF-IDF 检索基线并输出带来源的稳定问答结果。

## 5. 运行低延迟检索基线

如果想先验证数据和问答链路，可运行：

```bash
python scripts/train_retrieval_baseline.py
python scripts/chat_retrieval_baseline.py
```

该基线不依赖大模型，速度快，适合课堂演示低延迟问答。

## 6. 当前数据集规模

- 总样本：404 条多轮对话记录
- 训练集：323 条
- 验证集：40 条
- 测试集：41 条
- 问答回合展开后：809 个问答回合

## 7. 常见问题

### CUDA 显存不够

降低 batch size：

```bash
--batch-size 1 --gradient-accumulation-steps 8
```

### 模型下载失败

设置 HuggingFace 镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

或提前把模型下载到 AutoDL 数据盘，再将 `--model-name` 改成本地模型路径。

### CPU 训练太慢

生成式微调建议使用 GPU。CPU 只建议运行数据准备和检索式基线。
