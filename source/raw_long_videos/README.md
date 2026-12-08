# Raw Long Videos Seed Pool (`source/raw_long_videos/`)

存放高信息熵野生中长视频（10 分钟 ~ 1 小时）的只读索引与 ASR 指针。

- **严禁将大体积 `.mp4` 文件放入 Git 或拷贝进 Harbor Docker 镜像**；统一通过宿主机只读卷挂载到容器 `/mnt/videos_ro/`。
- 每条新增视频入池前须计算内容指纹（`content_hash`）并在 `source/seeds_manifest.jsonl` 中完成跨源去重。
- 推荐字段：`video_id`, `video_uri`, `duration_sec`, `asr_path`, `scene_cuts_path`, `entropy_score`。
