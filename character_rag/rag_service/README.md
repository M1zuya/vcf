# RAG Service MVP

这是按 `docs/rag-implementation-plan.md` 落地的第一版可运行后端。它使用 Python 标准库与 SQLite，因此无需先安装外部依赖。

## 当前能力

- 苏轼角色卡与 13 条可追溯的种子史料（生平、黄州、东坡之号、赤壁、水调歌头、苏辙、杭州、书法等）；
- 史实/记忆/闲聊请求路由；
- 角色、租户、用户三重隔离的长期记忆；
- 默认 `pending` 的记忆候选，必须由同一用户确认后才可检索；
- 查看、确认、软删除记忆；
- 对话状态保存最近 12 条消息；
- 延迟打点与可替换的 LLM 生成层；
- `POST /v1/chat/stream` 的 SSE 事件流（`retrieval`、`citation`、`text_delta`、`done`）。

当前检索是**无外部依赖的词法基线**，用于验证数据模型、权限和链路。下一步将替换/叠加 Embedding 向量检索与重排序，接口和隔离规则不变。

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

## 下一步

1. 导入审核后的真实苏轼资料，而不是只使用种子数据；
2. 添加 Embedding Provider 与向量索引；
3. 把 `fallback_answer` 换成受证据约束的 LLM 流式 Provider；
4. 将已有 SSE 文本事件流接到 TTS 和虚拟人状态机。
