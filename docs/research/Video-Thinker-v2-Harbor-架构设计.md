# Video-Thinker v2：基于 `source + runtime + skill/workflow` 与 Harbor 格式的实现方案

> **历史方案**　本文保留当时的设计设想和目录示例。现行流程见[架构说明](../architecture.md)，运行命令见[快速开始](../quickstart.md)。

> **核心定位**：用 Claude Code (`cc`) / Codex 生态的 `source + runtime + skill/workflow` 架构封装 `Video-Thinker v2` 的**自动化造数与洗数工厂**，并将每道洗净的视频推理题导出为标准 **Harbor Task**，无缝对接 Agent 评测与多模态强化学习（HarborRL / verl / NeMo Gym）。

---

## 一、 整体分层与职责边界

```mermaid
flowchart LR
    A["1. 造数工厂 (cc/codex: source+runtime+skill+workflow)"] --> B["2. 标准化产物 (Harbor Task 题目包)"]
    B --> C["3. 沙盒执行与验证 (Harbor Rollout -> reward.json)"]
    C --> D["4. 外层权重训练 (SFT / 过程监督 GRPO Trainer)"]
```

* **造数工厂（`cc/codex` 驱动）**：负责野生视频自动建图、反事实出题、三盲与视觉留一洗题、切片语义核验、`pass@k` 分流，并批量导出 Harbor 任务。
* **Harbor 沙盒层（单题隔离执行）**：每道题独立容器运行，提供局部重看/抽帧工具，Agent 退出后由 `tests/test.sh` 对单条轨迹打出多维分项写入 `/logs/verifier/reward.json`。
* **外层 Trainer（权重更新层）**：汇总同一道题 `G` 次 Harbor Rollout 的 `reward.json`，统一计算 `Evidence-in-Advantage` 组内优势重分配并反向传播更新模型权重（不在单容器内完成）。

---

## 二、 `source + runtime + skill/workflow` 工程目录设计

遵循**“合成种子进 `source`、容器环境与确定性工具进 `runtime`、语义协议进 `skill`、编排调度进 `workflow`”**原则，同时兼容 Claude Code 与 Codex：

```text
video-thinker-v2/
├── source/                         # 合成种子池（Synthesis Seeds，唯一原料入口）
│   ├── seeds_manifest.jsonl        # 标准化种子清单（统一 ID、内容指纹去重、时长/音轨/领域/能力标签）
│   ├── dense_annotated/            # 种子1：存量精标种子索引（ActivityNet/VidSTG/YouCook2 锚点）
│   ├── raw_long_videos/            # 种子2：高信息熵野生中长视频索引（只读外挂卷，含 ASR 指针）
│   ├── programmatic_3d/            # 种子3：3D 扫描元数据(ScanNet) / 代码渲染运动参数种子
│   └── hard_cases/                 # 种子4：评测与 RL 失败难例回流种子（数据飞轮）
├── runtime/                        # 隔离运行环境 + 确定性工具箱
│   ├── Dockerfile                  # 统一基础镜像 vt2-runtime:latest (ffmpeg/decord/scenedetect/cv2/asr)
│   ├── tools/                      # 确定性核心脚本：切镜、Allen 13种代数、DAG合并、三盲/留一遮挡、tIoU、zoom_clip.py
│   └── batch_runner.py             # 规模化异步批处理引擎（生产 20K+ 数据时替代逐条对话）
├── skills/                         # 挂载至 .claude/skills/ 或 .codex/skills/
│   ├── video-graph-builder/        # SKILL.md: 消费种子 -> 分段打标 + 原子事实清单单步蕴含建图
│   ├── counterfactual-qa-gen/      # SKILL.md: 互不蕴含采样 + 漏看一段造强干扰项/混合题型
│   ├── three-blind-auditor/        # SKILL.md: 三盲与视觉留一审计 + pass@k SFT/RL 智能分流
│   ├── clip-semantic-verifier/     # SKILL.md: 切出 <time> 原片由无剧透 VLM 核验 <caption> 真伪
│   └── harbor-task-exporter/       # SKILL.md: 打包标准 Harbor Task 并跑 solve.sh CI 验通
└── workflows/
    └── synth_pipeline.md           # 状态机编排：seed -> graph -> qa -> audit -> verify -> export
```

---

## 三、 标准 Harbor Task 输出格式规范

每道通过质检的视频推理题导出为 1 个独立自包含目录，严格兼容 Harbor 规范：

```text
harbor_dataset_vt2/
├── dataset.toml                    # 数据集全局配置（基础镜像、只读视频卷挂载路径）
└── tasks/
    └── vt2_{video_id}_{qid}/
        ├── task.toml               # 超时、资源上限、难度(跳数 k)、题型标签
        ├── instruction.md          # 给 Agent 的考题与输出规范（严禁剧透图谱/真值）
        ├── environment/
        │   ├── Dockerfile          # FROM vt2-runtime:latest（轻量初始化，秒级构建）
        │   └── workspace/          # 初始 16 帧缩略图 overview/ + 重看工具 zoom_clip.py
        ├── solution/
        │   └── solve.sh            # Oracle 黄金轨迹写入脚本（用于 CI 验证任务 100% 可解）
        └── tests/
            ├── test.sh             # Verifier 入口：跑 verify.py 生成 reward.txt 与 reward.json
            ├── verify.py           # 算 answer_acc、e_time (多区间 tIoU)、e_sem (局部语义分)
            └── ground_truth.json   # 隐藏真值（Agent 不可见）：标准答案 y、等效区间 E*、事件描述
```

### 核心接口约定

1. **Agent 输出约定（`/workspace/output.json`）**：在 `instruction.md` 中约束模型输出结构化结果，包含 `<time>` 区间列表、对应 `<caption>` 视觉线索以及最终 `<answer>`。
2. **Verifier 多维输出（`/logs/verifier/reward.json`）**：
   ```json
   {
     "reward": 1.0,
     "answer_acc": 1.0,
     "format_ok": 1.0,
     "e_time": 0.84,
     "e_sem": 0.92,
     "e_combined": 0.7728,
     "zoom_calls": 1
   }
   ```
   * `/logs/verifier/reward.txt` 同步写入标量主分（兼容基础评测器）。
   * 外层 GRPO Trainer 收集同一题 `G` 次 Rollout 的 `reward.json`，计算解耦优势函数：
     $$A_i = z(a^{(i)}) + \lambda (e_{\text{combined}}^{(i)} - \bar{e}_{\text{combined}}), \quad \lambda \le \frac{1}{\sqrt{G - 1}}$$
     （当组内全错时强制置 `λ = 0`，避免奖励瞎编推理）。

---

## 四、 工程落地 4 条关键避坑规则

1. **视频资产外挂，严禁打进 Docker 镜像**：所有 Harbor Task 共用同一基础镜像 `vt2-runtime:latest`，原视频池以**只读卷（Read-Only Volume）**挂载到容器（如 `/mnt/videos_ro/`），避免 20K 任务镜像爆炸。
2. **原型用 `cc/codex`，量产走批处理**：用 `cc/codex` + `SKILL.md` 做单视频调试、Prompt 迭代、Bad Case 修复与模板导出；真正批量生产 20K+ 数据时，通过 `workflow` 触发 `source/batch_runner.py` 异步并发调用 VLM Batch API。
3. **打通“容器抽帧 → 多模态视觉读图”桥接**：容器内 `zoom_clip.py` 切出局部高清帧写入 `/workspace/clips/*.jpg` 后，外层 Agent Harness 必须将图片以视觉模态（Image Content）喂回给多模态模型，避免纯文本终端退化为“盲看”。
4. **Agent 阶段与 Verifier 阶段网络隔离**：Agent 运行时保持容器断网防作弊；待 Agent 退出进入 `tests/test.sh` 阶段，再允许 Verifier 访问宿主机内网托管的轻量 VLM 服务（如本地 `vLLM`）计算语义核验分 `e_sem`。
