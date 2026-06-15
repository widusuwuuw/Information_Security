# 船舶领域多轮对话数据集

## 概述

本数据集基于 `shipbuilding_data_source.csv` 中序号 **76-100** 对应的公开文档整理，形成 **73条** 中文多轮问答数据，用于造船安全、船舶规范、事故分析、船型基础、船舶制造与绿色建造等场景的领域对话训练。

整体格式与其他分组保持一致：

- 每条数据为一行 JSON（JSONL 格式）
- 字段统一为 `id`、`category`、`source_name`、`source_url`、`messages`
- 每条记录包含 1 条 system 提示词和 2 轮 user-assistant 对话

## 文件结构

```text
76-100/
├── README.md
├── ship_qa_076_080.jsonl
├── ship_qa_081_085.jsonl
├── ship_qa_086_090.jsonl
├── ship_qa_091_095.jsonl
└── ship_qa_096_100.jsonl
```

## 数据格式

每条记录格式如下：

```json
{
  "id": "ship_qa_0076_1",
  "category": "国内航行海船建造规范-智能航行",
  "source_name": "CCS《国内航行海船建造规范》2025修改通报",
  "source_url": "https://www.ccs.org.cn/ccswz/file/download?fileid=202506120425810814",
  "messages": [
    {"role": "system", "content": "你是一个面向造船与船厂安全场景的中文问答助手，回答应准确、简洁，并优先给出安全操作建议。"},
    {"role": "user", "content": "CCS《国内航行海船建造规范》2025修改通报新增了哪些智能船舶相关内容？"},
    {"role": "assistant", "content": "2025修改通报主要新增了辅助航行功能、智能拖曳功能标志、内河船舶智能航行补充规定、极地航行要求以及纯电动力系统状态监测等内容。"},
    {"role": "user", "content": "其中纯电动力系统状态监测主要关注什么？"},
    {"role": "assistant", "content": "纯电动力系统状态监测重点关注动力电池的温度、电压、电流、绝缘电阻和荷电状态等参数。"}
  ]
}
```

## 文档分组

- `ship_qa_076_080.jsonl`：CCS规范清单、国内航行海船建造规范、IMO燃油安全修正案
- `ship_qa_081_085.jsonl`：IMO救生设备、MAIB安全摘要、中国海事事故调查
- `ship_qa_086_090.jsonl`：区域海事事故调查、BV钢船规则、日本船舶海洋工学会资料
- `ship_qa_091_095.jsonl`：舰船抗冲结构、船舶动力学、船舶技术百科、渔船分类
- `ship_qa_096_100.jsonl`：船厂预制线、建造流程规划、改装结构分析、工时估算与绿色建造

## 版本信息

- 创建日期：2026年6月15日
- 文档范围：`shipbuilding_data_source.csv` 序号 76-100
- 总 QA 数：73
- 文件数：5
