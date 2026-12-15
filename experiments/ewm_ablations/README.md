# SP4 消融实验

这两个实验共享 2026 年 11 月的训练和推理实现。补丁基于 EWM 提交 `5bc90f4db5fbaaacc923d9cd2f49b78b64c98e18`，需在独立工作树中使用。主线的 RGB-Diff、RGB+Event 和 OpenWAM-α 使用各自的加载器，不能直接加载这两种实验 checkpoint。

| Hydra 预设 | 输入及预测 | checkpoint 格式 |
| --- | --- | --- |
| `train_ewm_prune16` | 在每个视角保留 16 个空间位置，路由使用当前事件与最多 4 步前的历史事件，预测事件和动作 | `ewm_sparse_event_latent_v1` |
| `train_ewm_current_event_action` | 只取当前事件的因果 VAE 首片，结合 RGB、状态和文本预测动作，无未来视觉监督 | `ewm_current_event_action_v1` |

## 准备源码和测试

使用包含上述提交的 Git 克隆。在主线仓库根目录执行，目标目录须为新路径。下列操作不复制数据和权重。

```bash
export EWM_PROJECT_ROOT="$PWD"
export NEW_PROJECT_ROOT="$PWD"
export EWM_EIGHT_CACHE="$PWD/tmp/training_data_cache/ablation_sp4"
pkg="$PWD/experiments/ewm_ablations"
work="$PWD/tmp/ablation-sp4"
git worktree add --detach "$work" 5bc90f4db5fbaaacc923d9cd2f49b78b64c98e18
git -C "$work" apply --check "$pkg/implementation.patch"
git -C "$work" apply "$pkg/implementation.patch"
cp "$pkg"/train_ewm_*.yaml "$work/OpenWAM/configs/"
cd "$work"
export PYTHONPATH="$work/OpenWAM:$work/benchmark/src:$work/policies/src:$work"
python -m pytest -q OpenWAM/tests/test_{current_event_action,current_event_protocol,event_token_pruning,event_token_pruning_compile,lean_window_cache,sparse_current_fill}.py
```

## 数据和训练

使用与主线相同的八任务导出和预训练权重。以下命令接续上面的 shell。CPU 阶段写入独立缓存目录。第二步需要 GPU，按每个训练窗口缓存原生 BF16 LeanVAE 编码，并抽查首片因果性。建议先确认磁盘空间。

```bash
cd "$work/OpenWAM"
python scripts/train_ewm/prepare_piper_dynamic_data.py --stage cpu \
    --root "$EWM_PROJECT_ROOT" --cache-root "$EWM_EIGHT_CACHE"
python scripts/train_ewm/prepare_ablation_caches.py
# 在已分配的两张 GPU 上选择一个预设启动训练
torchrun --standalone --nproc_per_node=2 scripts/train.py --config-name train_ewm_prune16
```

评测使用此工作树下的 `scripts/eval_piper_final.sh`，显式传入 `--dataset-root`、`--pretrained-root` 和检查点目录。Prune16 的回合后可视化用当前潜变量填充未选区域。Current Event Action 关闭预测录制。各实验独立设置输出目录，勿覆盖已有训练产物。
