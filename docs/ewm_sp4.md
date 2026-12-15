# SP4 八任务训练与测评

SP4 在 LeanVAE 潜空间使用 4×4 patch。每个 256×256 视角每个潜时间片有 64 个视觉 token。当前帧加 24 个未来步，视觉目标每 2 步采样一次，经过时间压缩后共 4 个潜时间片。双视角总计 512 个视觉 token，动作保留 24 步。共享注意力宽度为 768，模型有 12 层、8 个头。

## 选择训练预设

下表中的名字直接传给 `scripts/train.py --config-name`。模型接收双视角当前 RGB、状态和文本，表中注明是否另用当前事件帧。所有预设都预测动作。

| Hydra 预设 | 视觉宽度 | 动作宽度 | 当前事件 | 视觉目标 |
| --- | ---: | ---: | --- | --- |
| `train_ewm_sp4_event_action_small` | 384 | 512 | 有 | 事件 |
| `train_ewm_sp4_event_action_large` | 1280 | 896 | 有 | 事件 |
| `train_ewm_sp4_rgb_action_small` | 384 | 512 | 无 | RGB |
| `train_ewm_sp4_rgb_action_large` | 1280 | 896 | 无 | RGB |
| `train_ewm_sp4_rgb_action_event_medium` | 768 | 512 | 有 | RGB |
| `train_ewm_sp4_rgb_action_event_large` | 1280 | 896 | 有 | RGB |
| `train_ewm_sp4_rgb_diff_medium` | 768 | 512 | 有 | 相邻 RGB 亮度差分 |

`train_ewm_sp4` 继承 `train_ewm_eight`。默认每卡 batch 32，双卡全局 batch 64，共 80,000 个优化步。可选的 `model.expert_init_seed` 固定相同宽度动作专家的初始化，实验预设默认不启用。更改 `model.visual_hidden_dim` 时需使用对应结构的权重。LeanVAE 还支持 patch 2、8、16 和 32，`model.event_spatial_compression` 需同时设置为 patch 的 8 倍。

## 准备数据

在已安装 OpenWAM 依赖的模型环境中，从仓库根目录开始。数据置于 `datasets/piper_<task>`，预训练权重放在 `pretrained/{dinov3-vitl16,t5-small,leanvae}`。每次实验使用独立输出目录。以下命令使用 Bash。

```bash
export EWM_PROJECT_ROOT="$PWD"
export NEW_PROJECT_ROOT="$PWD"
export EWM_EIGHT_CACHE="$PWD/tmp/training_data_cache/piper_dynamic_v1"
cd OpenWAM
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python scripts/train_ewm/prepare_piper_dynamic_data.py --stage cpu
# 已分配 GPU 后再构建 DINO 缓存
python scripts/train_ewm/prepare_piper_dynamic_data.py --stage dino --batch-size 32
```

已有缓存可通过 `EWM_EIGHT_STATS` 和 `EWM_DINO_CACHE` 分别指定共享归一化 JSON 和 `current_dino_fixed32` 目录。事件缓存按 `$EWM_EIGHT_CACHE/piper_<task>/event_frames` 读取。使用 `dataloader.use_event_frame_cache=false` 可改读源数据中的事件帧。

可选的 RGB 缓存按视频解码为 uint8 数组。默认直接使用 PyAV。只有在所有数组生成后才应导出缓存环境变量，源视频变化后应重新生成。下面的验证比较抽样窗口的全部字段。

```bash
rgb_cache="$EWM_EIGHT_CACHE/rgb_frames"
python scripts/train_ewm/build_rgb_cache.py --datasets "$EWM_PROJECT_ROOT/datasets" \
  --output "$rgb_cache" --workers 4 conveyor moving_carton turntable_cups rotating_tube \
  tennis_rolling tennis_falling tennis_parabolic tennis_container
export EWM_RGB_FRAME_CACHE_ROOT="$rgb_cache"
python scripts/train_ewm/validate_rgb_cache.py
# 需要恢复 PyAV 直读时执行 unset EWM_RGB_FRAME_CACHE_ROOT
```

## 检查与训练

`rgb_action_event` 使用当前事件潜变量作为去噪条件，使用当前 RGB 潜变量作为 RGB 解码起点。`rgb_diff_action` 先在 30 Hz 上计算相邻 RGB 的 BT.601 亮度差，将负差、正差分别映射到两个通道，再按间隔 2 采样。当前条件仍是真实事件帧。预设的 `rgb_diff_clip=356.610574` 由八任务训练集每任务 16 个窗口标定。重新标定仅生成报告，需显式配置新的训练值。

```bash
# 以下检查不会启动训练，需具备上面准备的数据和权重
python scripts/train_ewm/verify_sp4.py rgb_action_event_medium
python scripts/train_ewm/verify_sp4.py rgb_action_event_large
python scripts/train_ewm/verify_sp4.py rgb_diff_medium
python scripts/train_ewm/calibrate_rgb_diff.py --output "$EWM_EIGHT_CACHE/new_calibration.json"

# 在双卡分配内启动所选实验
torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --config-name train_ewm_sp4_rgb_diff_medium
```

## 正式测评

沿用[正式测评协议](evaluation_protocol.md)。`rgb_action_event` 对应 `ewm_rgb_action_event_latent_v1`，`rgb_diff_action` 对应 `ewm_rgb_diff_action_latent_v1`。模型服务校验输入事件、相机、时间戳与预测时域。两者均在回合结束后解码。差分预测作为 `future_rgb_diff` 单独传输，视频以蓝色显示变暗、红色显示变亮，强度对应归一化差分幅值。

```bash
cd "$EWM_PROJECT_ROOT"
export PIPER_POLICY_PYTHON="$(command -v python)"
bash scripts/eval_piper_final.sh \
  --checkpoint-dir "$PWD/OpenWAM/outputs/ewm_sp4_rgb_diff_medium" \
  --checkpoint-step 80000 --output-dir "$PWD/results/sp4_rgb_diff_id" \
  --conditions id --preflight
```

预检只检查模型元数据与场景计划。正式评估还需要仿真运行时和 GPU。Prune16 和 Current Event Action 的独立复现步骤见[消融实验](../experiments/ewm_ablations/README.md)。
