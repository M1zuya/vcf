# SenseVoice + CTC-WS/GPU-PB 上下文容错

## 目标

在保留生产 `SenseVoiceSmall + fsmn-vad` 的前提下，让用户复述人物上一轮回复时，对“深度深度”/“争渡争渡”这类近音误识别具备容错能力，并将热态整段 ASR 延迟控制在 100 ms 内。

## 链路

1. SenseVoice 仍只执行一次前向推理和原有 CTC 贪心解码。
2. 推理期间截取 SenseVoice 已计算的 CTC log-probability；跳过开头 4 个语言、情绪、事件和 ITN 标签位置。
3. 从人物上一轮实际回复中召回 2～12 字、与原识别长度相差不超过 1 字的近音片段；拼音软匹配阈值为 `0.58`，最多保留 4 个候选。
4. 将原识别与候选组成小束，在 GPU 上一次并行计算精确 CTC 序列分数。GPU 不支持时自动回退到 NumPy CTC 动态规划。
5. 普通短句允许候选每 token 最多损失 `3.0` nats；双方均为重复短语时放宽到 `5.2` nats。超过上限即保留原识别。
6. 只有 CTC 元数据缺失、捕获失败或功能关闭时，才允许原有纯文本纠错兜底；纯文本规则不能推翻 CTC 的明确拒绝。

这是一套针对现有 SenseVoice 的 CTC-WS 风格候选召回与 GPU parallel beam（GPU-PB）小束评分实现，不依赖 NeMo/Riva，也不加载第二个 ASR 模型。

## 结构化日志

每条非空 ASR 输出 `[asr_ctc_context_decision]` JSON，包含原始/最终文本、候选、是否修改、原因、拼音分、原始/候选 CTC 分、每 token 声学差、阈值、评分后端和耗时。原 `[asr_context_decision]` 日志继续保留，用于观察兼容兜底层。

## 配置与回退

- `ASR_CTC_CONTEXT_ENABLED=1`：总开关；设为 `0` 可立即退回旧的纯文本安全网。
- `ASR_CTC_NORMAL_MAX_LOSS=3.0`：普通候选每 token 最大 CTC 损失。
- `ASR_CTC_REPEAT_MAX_LOSS=5.2`：重复短语每 token 最大 CTC 损失。

## 真实录音基准（2026-08-02）

同一批 18 条真实录音、同一 SenseVoice 模型，普通组也注入完整李清照诗句作为强干扰上下文：

| 指标 | 原 SenseVoice | CTC 上下文后 |
|---|---:|---:|
| 全体 CER | 26.45% | 3.31% |
| 上下文组 CER | 52.63% | 3.51% |
| 普通组误改 | - | 0/9 |
| 热态总延迟 P50 | - | 74.90 ms |
| 热态总延迟 P95 | - | 84.65 ms |
| CTC 上下文阶段 P50/P95 | - | 3.15/5.22 ms |

`context_04` 的音频被 SenseVoice 识别为“晚回州”，系统保守修正为“晚回舟”，没有凭上下文补出声学证据很弱的“兴尽”；因此该条仍有 2 个参考字错误。这是有意的误替换保护。

复现脚本：`scripts/bench_sensevoice_ctc_context.py`；结果：`benchmarks/asr_context/results/sensevoice_ctc_context_20260802.json`。
