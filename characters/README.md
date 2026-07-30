# 角色包

每个角色只维护自己的 `manifest.json`、人设、知识、声音和视频资产；引擎代码不复制。

填充新角色时：

1. 写入 `persona.md` 与知识文件。
2. 填写 `assets.voice_reference`、`assets.idle_video`、`assets.wav2lip_profile`。
3. 完成 Fish 参考 prompt 缓存与 Wav2Lip 视频预处理后，将 `ready` 设为 `true`。

`ready: false` 的角色会在页面展示，但不能选择，避免人物、声音、视频错配。
