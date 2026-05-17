# 技术概要

本项目是一个面向课程知识组织的公开演示原型，核心目标是用小规模样例展示知识图谱与检索增强应用的工程结构。

## 数据流

```text
sample JSONL data
-> LocalGraphStore
-> LocalVectorIndex
-> RetrievalService
-> Flask API
-> Web demo
```

完整私有数据构建流程仍保留在 `src/fa_kg/dataset_builder.py` 中，但公开仓库默认只读取 `data/sample/`。如需重建完整数据，需要通过 `FA_EXCEL_DIR` 和 `FA_LATEX_PATH` 显式指定自己的源文件。

## 对象模型

公开样例保留五类对象：

- `Chapter`
- `KnowledgePoint`
- `Theorem`
- `Example`
- `Question`

关系类型包括：

- `BELONGS_TO`
- `DEPENDS_ON`
- `USES`
- `TESTS`
- `RELATED_TO`

## 运行模式

默认运行模式不依赖数据库服务，也不要求联网下载模型。系统会优先尝试本地模型缓存，失败后自动使用字符 n-gram 检索回退。

Neo4j 与 Qdrant 仅作为可选增强组件，用于本地服务化演示。

## 隐私边界

公开版不包含个人身份信息、本机绝对路径、原始课程材料、论文答辩材料、数据库运行目录或模型缓存。
