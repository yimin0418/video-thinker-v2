# Programmatic & 3D Ground-Truth Seeds (`source/programmatic_3d/`)

存放代码渲染运动参数（如 SynRL 类时序原语）或 3D 扫描几何真值（如 ScanNet / ARKitScenes 相机位姿与物体 3D BBox）。

- 此类种子无需调用大模型打事件伪标签，可由确定性几何/物理脚本直接生成 100% 精确答案与时空状态账本。
- 导出为 Harbor Task 时共用相同的 `task.toml` / `tests/verify.py` 规范。
