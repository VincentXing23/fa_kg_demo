# Functional Analysis KG Demo



泛函分析知识图谱与检索增强演示原型。项目用小规模公开样例展示“课程对象建模 -> 图谱关系 -> 本地语义检索 -> Web 演示界面”的最小闭环。



English summary: this repository is a privacy-safe demo of a functional analysis knowledge graph and retrieval-augmented local web app.



## 功能概览



- 将课程内容组织为 `Chapter`、`KnowledgePoint`、`Theorem`、`Example`、`Question` 五类对象。

- 使用 `objects.jsonl` 和 `edges.jsonl` 作为本地事实源。

- 默认用本地字符 n-gram 检索离线运行；如果本机已有 Hugging Face 模型缓存，也可使用 `bge-m3` 和 reranker。

- 可选同步到 Neo4j 与 Qdrant，用于图谱和向量服务化演示。

- Flask 提供 Web 页面与 API：健康检查、演示查询、搜索、对象详情和图谱上下文。



## 快速开始



```bash

python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt

python3 scripts/run_demo.py

```



打开 `http://127.0.0.1:5050`。



如果只想跑单元测试：



```bash

PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests

```



## 样例数据



公开仓库只包含 `data/sample/` 下的小样例数据，覆盖章节、知识点、定理、例题、问题和关系边，便于直接运行演示。



本仓库不包含：



- 原始 Excel、LaTeX、Word、PDF、PPT 文件

- 完整课程讲义抽取结果

- Neo4j/Qdrant 本地数据库目录

- 身份类私密文本、本机绝对路径、答辩或论文材料



## 使用自己的数据



默认读取 `data/sample`。如果你已有处理后的数据，可以指定：



```bash

FA_DATA_DIR=/path/to/processed-data python3 scripts/run_demo.py

```



该目录需要包含：



- `objects.jsonl`

- `edges.jsonl`

- `demo_queries.json`

- `summary.json`



如果要从私有源文件重建数据，先准备课程 Excel 与 LaTeX 文件，再设置：



```bash

FA_EXCEL_DIR=/path/to/excel-files FA_LATEX_PATH=/path/to/main.tex python3 scripts/build_dataset.py

```



公开版默认不会尝试读取本机私有课程材料。



## 可选服务



Neo4j 与 Qdrant 是可选项。不开 Docker 时，系统会使用本地 JSONL 图谱和本地检索回退。



```bash

docker compose up -d

FA_USE_NEO4J_RUNTIME=1 FA_USE_QDRANT_RUNTIME=1 python3 scripts/run_demo.py

```



本地 Neo4j 口令请通过 `.env` 或环境变量覆盖，不要提交真实凭据。



## API



- `GET /api/health`

- `GET /api/demo-queries`

- `POST /api/search`

- `GET /api/object/<object_id>`



搜索请求示例：



```bash

curl -s http://127.0.0.1:5050/api/search \

  -H 'Content-Type: application/json' \

  -d '{"query_text":"压缩映像原理为什么需要完备性？"}'

```



## 许可证



MIT License
