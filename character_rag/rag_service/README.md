# 三角色混合 RAG 服务

这是按 `docs/rag-implementation-plan.md` 落地的第一版可运行后端。它使用 Python 标准库与 SQLite，因此无需先安装外部依赖。

## 当前能力

- 苏轼、李白、李清照三套严格隔离、可追溯的审核资料；
- 上下文化分块（人物、标题、时期、主题、关键词与正文）；
- BM25 与 BGE 中文向量双路召回，使用 Reciprocal Rank Fusion 融合重排；
- 本地 `bge-small-zh-v1.5` 懒加载和内存向量缓存，模型不可用时自动退回 BM25；
- 短追问结合当前会话摘要进行检索改写，原始用户问题保持不变；
- 低置信度过滤、证据等级、来源定位与 SSE 引用事件；
- 史实/记忆/闲聊请求路由；
- 角色、租户、用户三重隔离的长期记忆；
- 默认 `pending` 的记忆候选，必须由同一用户确认后才可检索；
- 查看、确认、软删除记忆；
- 对话状态保存最近 12 条消息；
- 延迟打点与可替换的 LLM 生成层；
- `POST /v1/chat/stream` 的 SSE 事件流（`retrieval`、`citation`、`text_delta`、`done`）。

混合检索不需要外部向量数据库。默认在 `models/bge-small-zh-v1.5` 查找模型；也可用
`RAG_EMBEDDING_MODEL` 指向其他本地 BGE 兼容模型。向量模型或 Transformers 不可用时，
服务仍以 BM25 工作，接口和隔离规则不变。

## 运行

```powershell
python -m rag_service.server --db data/rag.sqlite
```

服务默认监听 `http://127.0.0.1:8787`。

## 快速测试

```powershell
Invoke-RestMethod http://127.0.0.1:8787/health

$body = @{
  tenant_id = 'demo'
  character_id = 'sushi'
  user_id = 'u_001'
  session_id = 's_001'
  query = '《前赤壁赋》写了什么？'
} | ConvertTo-Json

Invoke-RestMethod http://127.0.0.1:8787/v1/chat -Method POST -ContentType 'application/json' -Body $body
```

## 测试

```powershell
python -m unittest discover -s tests -v
python scripts/run_rag_demo.py
python -m rag_service.evaluate --db data/rag.sqlite
```

演示脚本依次验证：史实召回、显式记忆候选、确认前不可检索、确认后可检索、跨用户隔离和删除后不可检索。

## 可选：接入真实 LLM

默认使用确定性回答器，确保没有模型凭空编造资料。若要接 OpenAI 兼容接口，在启动前仅通过环境变量提供配置：

```powershell
$env:RAG_LLM_BASE_URL = 'https://your-llm-endpoint/v1'
$env:RAG_LLM_API_KEY = '...'
$env:RAG_LLM_MODEL = 'your-model-name'
python -m rag_service.server --db data/rag.sqlite
```

服务不会把密钥写入 SQLite 或仓库。Provider 失败时会安全回退到确定性、证据优先的回答器。

`evaluate` 固定检查三个角色的 Hit@1、Hit@3、无跨角色泄漏和平均检索延迟，适合每次增补语料或更换模型后回归。
