# 注册新策略

[注册表](../workflows/registry.py) 以名称查找策略，记录所属控制模式、版本、说明和执行函数。新策略只需调用公共接口。下面的示例可在仓库根目录保存为 `my_runner.py`。

```python
from workflows.registry import register_mode
from workflows.synthesis import main


@register_mode("first_state", control="workflow", version="1",
               description="Submit the first state-change candidate")
def first_state(ctx):
    if "state_change" in ctx.families:
        candidates = ctx.generate("state_change")
        if candidates:
            ctx.submit(candidates[0]["id"])
    ctx.stop("completed")


if __name__ == "__main__":
    raise SystemExit(main())
```

```bash
python3 my_runner.py --list-modes
python3 my_runner.py --mode first_state --annotation examples/annotations/relations_fixture.json
```

注册在当前 Python 进程内生效，需在解析参数之前导入策略。要使标准命令长期可见，在注册表中显式导入受信任的实现并注册。配置只选择已注册名称，重名会报错。自定义 Python 策略拥有进程权限。仓库外的实现发生变化时应更新 `version`，隔离旧记录。

## 接入前验证

1. 用 `--list-modes` 检查新名称和版本。命名仅允许小写字母开头、后接小写字母、数字、下划线或连字符，最长 48 个字符。
2. 用上面的合成标注运行，预期生成 1 道 `state_change` 草稿，默认目录是 `artifacts/synthesis/first_state/`。原命令追加 `--replay` 应无新请求。
3. 新增控制器测试，覆盖拒绝候选、非法动作、决策步数耗尽和回放。可参考[注册测试](../tests/test_mode_registry.py)和[控制器测试](../tests/test_execution_modes.py)。

`ctx.generate()` 生成可用题型，`ctx.inspect(event_id)` 查看已有采样帧，`ctx.submit(id)` 按统一规则审查候选，`ctx.stop(reason)` 明确结束。通过 `ctx.decide` 发出模型决策请求时要提供输出校验函数。模型无权通过动作提交标准答案。

只要新增的是调度策略，就可以复用现有出题器。要增加一种全新题型，还需要在生成、证据检查、判分和导出环节实现相应支持。查看[架构与扩展边界](architecture.md)。
