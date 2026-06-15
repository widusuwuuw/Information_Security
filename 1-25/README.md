# 船舶领域多轮对话数据集

## 概述

本数据集基于 `shipbuilding_data_source.csv` 中序号 **1-25** 对应的原始文档整理，形成 **76条** 中文多轮问答数据，用于船舶建造、安全、规范、结构、水动力与智能化相关场景的领域对话训练。

整体风格与同组已整理数据保持一致：

- 每条数据为一行 JSON（JSONL 格式）
- 字段统一为 `id`、`category`、`source_name`、`source_url`、`messages`
- 每条记录包含 1 条 system 提示词和 2 轮对话

## 文件结构

```text
1-25/
├── README.md
├── ship_qa_001_005.jsonl
├── ship_qa_006_010.jsonl
├── ship_qa_011_015.jsonl
├── ship_qa_016_020.jsonl
└── ship_qa_021_025.jsonl
```

## 数据格式

每条记录格式如下：

```json
{
  "id": "ship_qa_0001_1",
  "category": "材料与焊接规范-材料检验",
  "source_name": "CCS《材料与焊接规范》2025",
  "source_url": "https://www.ccs.org.cn/ccswz/file/download?fileid=202505300850665973",
  "messages": [
    {
      "role": "system",
      "content": "你是一个面向造船与船厂安全场景的中文问答助手，回答应准确、简洁，并优先给出安全操作建议。"
    },
    {
      "role": "user",
      "content": "……"
    },
    {
      "role": "assistant",
      "content": "……"
    },
    {
      "role": "user",
      "content": "……"
    },
    {
      "role": "assistant",
      "content": "……"
    }
  ]
}
```

## 文档分组

- `ship_qa_001_005.jsonl`：CCS规范、IMO目标型标准、NTSB事故、OSHA人因工程
- `ship_qa_006_010.jsonl`：拆船安全、船型数据集、生成式船型设计、船体结构、行业简报
- `ship_qa_011_015.jsonl`：救生艇安全、碰撞与靠泊事故、石棉防护、船厂照明
- `ship_qa_016_020.jsonl`：喷漆安全、合格人员制度、密闭空间、性能监测、水动力学习模型
- `ship_qa_021_025.jsonl`：船型生成、型线、静水力、完整稳性、破损稳性

## 使用说明

- 可直接作为聊天格式训练语料使用
- 如需进一步统一风格，可继续补充更多同主题问答
- 本版本已尽量按原始文档内容整理；少数 OSHA 来源使用了文本重建 PDF，但内容仍以原资料为基础

## 原始文档说明

- `#12` 与 `#13` 的 `csv` 文档名称和链接实际 PDF 内容不一致，整理时以**链接实际内容**为准
- 多份 OSHA 文档在当前网络环境下无法直接访问官方 PDF，因此使用了基于公开文本重建的 PDF 版本
- `#1` 的 CCS 规范文件较大且文本提取稳定性一般，但已确认其为原始规范文档并据其内容整理

## 版本信息

- 创建日期：2026年6月13日
- 文档范围：`shipbuilding_data_source.csv` 序号 1-25
- 总 QA 数：76
- 文件数：5
