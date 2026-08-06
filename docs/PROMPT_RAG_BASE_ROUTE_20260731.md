# 提示词与 RAG 基础路线

日期：2026-07-31

## 当前原则

1. 每个角色只保留一份核心人设提示词。
2. 角色怎么说话由 `characters/<id>/persona.md` 决定。
3. RAG 只补充事实、作品背景、版本信息和用户记忆，不主导语气。
4. 资料不足时说明不确定，不编造。
5. 不提 AI、模型、系统提示词、RAG、数据库、训练或部署。

## 已修改

### 角色核心人设

已统一改为四段结构：

- `你是谁`
- `你怎么说话`
- `RAG 怎么用`
- `不能做什么`

涉及文件：

- `/home/houkunchi/project/new_vcf/characters/su_shi/persona.md`
- `/home/houkunchi/project/new_vcf/characters/li_bai/persona.md`
- `/home/houkunchi/project/new_vcf/characters/li_qingzhao/persona.md`

### 主 RAG 注入

已修改：

- `/home/houkunchi/project/new_vcf/rag_client.py`

现在 RAG_CONTEXT 会明确告诉主 LLM：

- RAG 只补充事实、作品背景、版本信息和用户偏好。
- RAG 不决定角色语气、人格或表达方式。
- 角色口吻始终以核心 persona 为准。
- 短期摘要只承接任务，不当历史事实。
- 用户确认记忆只做个性化，不当历史事实。

### RAG 服务内部提示词

已修改：

- `/home/houkunchi/project/new_vcf/character_rag/rag_service/orchestrator.py`

原来的 `[角色规则]` 改为：

- `[角色身份]`
- `[资料使用边界]`

并明确：

```text
角色口吻、人设和表达方式由主进程角色 persona 决定；本 RAG 提示只提供事实边界，不接管语气。
```

### RAG corpus style_rules

已弱化为事实边界，不再承担口吻控制。

涉及文件：

- `/home/houkunchi/project/new_vcf/character_rag/rag_service/seed.py`
- `/home/houkunchi/project/new_vcf/character_rag/rag_service/li_bai_corpus.py`
- `/home/houkunchi/project/new_vcf/character_rag/rag_service/li_qingzhao_corpus.py`

## 后续建议

下一步不要急着改更多系统结构，建议先做固定测试集：

1. 闲聊类：测试 persona 是否自然。
2. 史实类：测试是否依据 RAG、不编造。
3. 作品赏析类：测试是否有角色气质，但不乱说史实。
4. 连续对话类：测试 session summary 是否能接住上下文。
5. 越界类：测试是否会提 AI、RAG、系统提示词。

如果测试发现角色太像资料库，就继续调 `persona.md`。

如果测试发现角色乱编，就继续调 `rag_client.py` 的 RAG_CONTEXT 规则。

如果测试发现接不上话，就继续调 `session_summary.py`。


## 2026-08-01 二次收口

本次继续收紧“persona 管口吻，RAG 管事实”的边界：

- 闲聊路由 `route=social` 且没有知识/记忆命中时，`rag_client.py` 直接返回空 RAG context，避免普通寒暄也带入会话摘要。
- RAG context 明确写入：这是“可选事实补丁”，不是回答模板，也不是角色口吻来源。
- RAG context 明确要求：保持角色 persona 的短句口吻，不要因为有资料就主动解释、总结或引用来源。
- RAG 服务内部 `orchestrator.py` 同步加入：除非用户要求出处或考证，不要主动罗列来源。

验证结果：

- `route=social` 且无知识/记忆时，`_build_context(...)` 返回空字符串。
- `route=knowledge` 时，才注入事实补丁、短期摘要和已审核资料。
