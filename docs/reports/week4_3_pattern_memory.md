# UMI-TIDE Week 4.3/4.4 Progress Report: Parameter Pattern Memory

**Date**: 2026-05-09
**Status**: Week 4.3 基础设施完成；Week 4.4 补充实验通过。

## Summary

Week 4.3 完成分层切分、数据来源口径、强基线、记忆专用任务、参数模式记忆和参数归因模块，但当时 `ParameterPatternMemory` 未接入执行路径，判定实验未通过。

Week 4.4 将 `pattern_memory` 接入执行逻辑后，记忆专用任务达到 33.33% 成功率，相对 `schema_only_params` 的 0% 提升 33.33 个百分点，超过预设 +5 个百分点门槛；本地样本 20 条和 50 条均无回退。

## Infrastructure Fixes

1. `classify_task_by_function_coverage` 改为使用 `coverage_info["seen_test_functions"]` 和 `coverage_info["unseen_test_functions"]`，分类不再依赖某个基线是否成功写入记忆。
2. 未见函数数量为 0 时，表 3 输出“无样本”，避免打印误导性指标。
3. `real_bfcl` 拆成 `official_bfcl` 和 `local_bfcl_sample`，本地样本不再被报告成官方数据。
4. `tests/test_stratified_split.py` 增加分层切分不变量测试，覆盖函数覆盖、构建样本、参数差异和覆盖信息分类。

## Strong Baseline

`schema_only_params` 是当前强基线。Week 4.2 已证明 `schema_only_params` 与 `memory_schema_params` 在本地 BFCL 格式样本上表现相同，参数准确率主要来自工具结构定义和提示抽取。

`pattern_memory` 是 Week 4.4 的目标策略。它在测试阶段先运行 schema 抽取，再用构建阶段学习到的参数模式覆盖或补齐参数，并通过 `param_sources` 记录每个参数来源。

## Implementation

| File | Change |
|------|--------|
| `umi_tide/eval/public_benchmark.py` | 新增 `pattern_memory` 配置；构建阶段学习模式；测试阶段 schema 后模式覆盖；报告函数按 `pattern_memory` 判定 |
| `umi_tide/memory/param_pattern_memory.py` | 从 `prompt + expected_params` 学习模式；支持百分比转小数、地名截断、枚举映射、默认温度单位、航班反向表达 |
| `umi_tide/eval/public_dataset.py` | `EvaluationTrace` 增加 `param_sources` |
| `umi_tide/eval/param_attribution.py` | 归因统计只看测试阶段，并使用 `param_sources` 计算记忆参与和新增正确参数 |
| `umi_tide/eval/week43_validation.py` | 验收目标改为 `pattern_memory` |
| `tests/test_week44.py` | 覆盖模式学习、模式应用、反泄漏、+5% 判定和本地样本无回退 |

## Validation Results

复跑命令：

```bash
python3 -m umi_tide.eval.week43_validation --local-tasks 20
```

本地 BFCL 格式样本：

| Dataset | schema_only_params | pattern_memory | Delta |
|---------|--------------------|----------------|-------|
| local sample, 20 tasks | 87.5% | 87.5% | 0.0% |
| local sample, 50 tasks | 93.75% | 93.75% | 0.0% |

记忆专用任务：

| Baseline | Success | Delta vs schema_only |
|----------|---------|----------------------|
| schema_only_params | 0.00% | baseline |
| pattern_memory | 33.33% | +33.33% |
| oracle_value | 100.00% | +100.00% |

通过标准：

| Criterion | Result |
|----------|--------|
| `pattern_memory` 相对 `schema_only_params` 提升至少 5 个百分点 | 通过，实际 +33.33 个百分点 |
| 本地样本无回退 | 通过，20 条和 50 条均持平 |

## Attribution

`pattern_memory` 在 6 个测试样本中成功 2 个：

| Task | Status | Main memory contribution |
|------|--------|--------------------------|
| `enum_test` | 成功 | `price_tier: affordable -> low` |
| `pref_test` | 成功 | `unit: celsius` 默认偏好 |
| `correct_success_rate` | 失败 | `rate` 修正成功，但 `principal` 抽取错误 |
| `correct_test` | 失败 | `rate` 修正成功，但 `principal` 抽取错误 |
| `alias_test` | 失败 | `downtown NYC -> New York` 未覆盖 |
| `cross_test` | 失败 | `to_city` 修正成功，但 `from_city` 和 `date` 仍错误 |

当前正结果证明“模式记忆相对 schema 抽取有增量”，但增量仍来自少数手写模式，泛化能力没有被证明。

## Remaining Risks

1. 记忆专用任务只有 6 个测试样本，33.33% 对单个样本高度敏感。
2. `pattern_memory` 仍偏规则库，尚未证明能从更开放的任务分布中稳定学习可复用模式。
3. 函数选择仍然过于容易，当前主要验证参数填充，没有验证复杂工具选择。
4. 官方 BFCL 数据入口存在，但尚未接入可复现的数据下载、版本锁定和官方子集报告。

## Next Step

建议进入 Week 5，而不是继续命名 Week 4.5。Week 4 的目标是修复公开基准口径并证明参数记忆存在增量；现在已达到最小通过标准。下一阶段应从“小样本正结果”转向“稳健性和外部有效性”。
