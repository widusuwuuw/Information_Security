# Qwen LoRA Adapter 分片说明

`qwen_lora_adapter.zip` 大于 GitHub 单文件 100MB 限制，因此拆分为 3 个分片：

```text
qwen_lora_adapter.zip.part01
qwen_lora_adapter.zip.part02
qwen_lora_adapter.zip.part03
```

## Linux / AutoDL 重组

在本目录执行：

```bash
cat qwen_lora_adapter.zip.part01 qwen_lora_adapter.zip.part02 qwen_lora_adapter.zip.part03 > qwen_lora_adapter.zip
unzip qwen_lora_adapter.zip
```

## Windows PowerShell 重组

在本目录执行：

```powershell
$parts = Get-ChildItem qwen_lora_adapter.zip.part* | Sort-Object Name
$out = [System.IO.File]::Create("qwen_lora_adapter.zip")
foreach ($p in $parts) {
  $bytes = [System.IO.File]::ReadAllBytes($p.FullName)
  $out.Write($bytes, 0, $bytes.Length)
}
$out.Close()
Expand-Archive qwen_lora_adapter.zip -DestinationPath .
```

解压后会得到：

```text
outputs/qwen-shipqa-lora/
```

推理时需配合基座模型：

```bash
python scripts/infer_qwen_lora.py \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter-dir outputs/qwen-shipqa-lora \
  --question "船厂密闭空间作业前需要注意什么？"
```
