# ASR 上下文模型 A/B 基准

同一批真实麦克风录音分别测试生产 `SenseVoiceSmall`、`ContextualParaformer` 和 `SeACo-Paraformer`。上下文模型同时运行无热词与有热词两组，普通问句也携带相同热词，用于观察误偏置。

指标包括字符错误率（CER）、完全匹配率、热态首结果延迟 P50/P95、实时率和 GPU 显存。首个模型调用只用于预热，不计入延迟统计。

录音与人工参考文本位于 `manifest.jsonl`。人工参考来自当天测试时说出的固定测试句；扩大结论前仍应增加不同说话人、噪声和自由表达样本。

运行示例：

```bash
CUDA_VISIBLE_DEVICES=7 python scripts/bench_asr_context_models.py \
  --model contextual_paraformer \
  --manifest benchmarks/asr_context/manifest.jsonl \
  --hotwords benchmarks/asr_context/hotwords.txt \
  --device cuda:0
```
