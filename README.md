# SuperMimic on RoboParty RP1 (28 DoF)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.9 + cu128](https://img.shields.io/badge/PyTorch-2.9%2Bcu128-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo mjwarp](https://img.shields.io/badge/MuJoCo-mjwarp-1F6FEB.svg)](https://github.com/google-deepmind/mujoco_warp)

[![Robots](https://img.shields.io/badge/robots-G1%20%7C%20RP1%20%7C%20RPO%20%7C%20Mars__v3-6A5ACD.svg)](#四个-profile-怎么切)
[![RP1 norm_return](https://img.shields.io/badge/RP1%20norm__return-0.758-brightgreen.svg)](RESULTS.md)
[![RP1 failed clips](https://img.shields.io/badge/RP1%20failed-3%20of%2040-brightgreen.svg)](RESULTS.md)
[![Status](https://img.shields.io/badge/status-research-orange.svg)](#授权)

[![GitHub last commit](https://img.shields.io/github/last-commit/track-tech/SuperMimic-RoboParty-RP1-.svg)](https://github.com/track-tech/SuperMimic-RoboParty-RP1-/commits/main)
[![GitHub repo size](https://img.shields.io/github/repo-size/track-tech/SuperMimic-RoboParty-RP1-.svg)](https://github.com/track-tech/SuperMimic-RoboParty-RP1-)

把 [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic)（SuperMimic 在 UniLab 上的独立复现）
移植到 **RoboParty RP1**（28 个驱动关节），并让同一份代码同时支持 **Unitree G1**（29 DoF）、
**RoboParty RPO / Origin**（23 DoF）和 **Mars_v3**（6 DoF 点足）。

> **English TL;DR.** A patch set + asset pipeline + retargeting config that runs the
> SuperMimic world-model RL algorithm on RoboParty's RP1 humanoid. Four robots are
> supported through one `SUPERMIMIC_ROBOT={g1|rp1|rpo|mars}` switch. Deterministic
> 40-clip evaluation: G1 0.774 / 5 failed, **RP1 0.758 / 3 failed**, RPO 0.557 / 11 failed.

---

## 结果（同一套 40 段 LAFAN1 动作、eval_mode）

| 机器人 | DoF | 训练量（envs × 轮） | 最佳 ckpt | norm_return | 失败段数 |
|---|---|---|---|---|---|
| Unitree G1 | 29 | 2048 × 12000 | 6000 | 0.774 | 5/40 |
| **RoboParty RP1** | **28** | **4096 × 26000** | **26000** | **0.758** | **3/40** |
| RoboParty RPO | 23 | 2048 × 12000 | 12000 | 0.557 | 11/40 |
| Mars_v3（点足无踝） | 6 | 4096 × 1200 | — | 未收敛 | — |

- RP1 的 3 段失败是 `dance2_subject4`、`fight1_subject3`、`run2_subject1`——
  **"摔倒再爬起来"（`fallAndGetUp*`）全部通过**，失败数比 G1（5 段）还少，回报只差 0.016。
- 训练规模的影响（同一份数据）：2048 envs → 0.659 / 6 段失败；**4096 envs → 0.714 / 3 段**；
  再从 12000 轮续到 26000 轮 → **0.758 / 3 段**。4096 envs 在 4090 上峰值显存 16.5 GB，
  吞吐只比 2048 慢 4%，几乎是免费的。
- 曲线与失败清单见 [RESULTS.md](RESULTS.md)，完整交接记录（含踩过的坑）见
  [docs/RP1-migration-notes.zh.md](docs/RP1-migration-notes.zh.md)。
- **Mars_v3 的结论**：profile / task / 资产全部跑通，动作数据也做到 100% 贴地，但训练不收敛
  （`ep_len` 卡在 15.8 步）。根因是**这份 IK 参考对 6 自由度点足机器人不动态可行**——即使
  策略输出恒为 0（完全跟随参考）也 0.32 s 摔倒。详见交接文档第十二节。

---

## 仓库内容

```
patches/unisupermimic/   # 对 Uni-SuperMimic 的改动，保持上游相对路径
  src/unisupermimic/tasks/motion_tracking/g1/supermimic/*.py
  src/unisupermimic/conf/supermimic/task/{rp1,rpo,mars}_super_mimic/*.yaml
  src/unisupermimic/rl/algos/supermimic/learner.py   # policy_init_scale
assets/robots/rp1/       # RP1 的 MuJoCo 模型（执行器/solver 已适配）
assets/robots/rpo/       # RPO 的 MuJoCo 模型
assets/robots/mars/      # Mars_v3 的 MuJoCo 模型 + 场景
gmr_patches/             # 对 RoboParty GMR 的改动（IK 配置 + 注册 + headless）
scripts/
  setup/                 # 一键复现脚本
  retarget/              # 自己写的 headless 重定向（原版依赖 MuJoCo 窗口）
  assets/                # MJCF → position 执行器 / 加 stand keyframe / 补 geom 名
  checks/                # 站立、增益、参考动作质量、贴地、限位/限速等诊断脚本
  render/                # 出视频 + 拼图 + 左右并排
  analysis/              # 训练曲线对比
docs/                    # 交接文档、架构图与结果图
```

**不包含**（体积或授权原因，用 `scripts/setup/` 里的脚本重新生成）：
网格 STL、40 段重定向 CSV、checkpoint、演示 mp4。

---

## 快速开始

```bash
# 0) 依赖：Python 3.11 + torch + triton 3.4.0 + unilab 1.5.2 + mujoco；重定向另开一个 3.12 venv
git clone https://github.com/Motphys/Uni-SuperMimic.git ~/Uni-SuperMimic
git clone https://github.com/Roboparty/GMR.git          ~/GMR
git clone <this repo>                                   ~/sm-rp1

# 1) 拉机器人网格（RoboParty 官方描述包，CERN-OHL-W-2.0）
bash scripts/setup/01_fetch_assets.sh ~/sm-rp1

# 2) 应用补丁（幂等，改了哪些文件见 patches/）
bash scripts/setup/02_apply_patches.sh ~/Uni-SuperMimic ~/sm-rp1

# 3) 装 GMR 补丁（IK 配置 + headless 化）
bash scripts/setup/03_setup_gmr.sh ~/GMR ~/sm-rp1

# 4) 下载 LAFAN1 BVH 并重定向到 RP1（40 段，10 进程并行约 6 分钟）
bash scripts/setup/04_fetch_motions.sh ~/sm-rp1 ~/GMR ~/Uni-SuperMimic

# 5) 训练（约 2 小时 10 分）
bash scripts/setup/05_train.sh ~/Uni-SuperMimic rp1

# 6) 评测 + 出视频
bash scripts/setup/06_eval_render.sh ~/Uni-SuperMimic ~/sm-rp1 <ckpt.pt>
```

---

## 四个 profile 怎么切

一份代码、四个机器人，靠环境变量选择：

```bash
SUPERMIMIC_ROBOT=g1    uilab ... task=g1_super_mimic/mjwarp     # 默认，29 DoF
SUPERMIMIC_ROBOT=rp1   uilab ... task=rp1_super_mimic/mjwarp    # RP1，28 DoF
SUPERMIMIC_ROBOT=rpo   uilab ... task=rpo_super_mimic/mjwarp    # RPO，23 DoF
SUPERMIMIC_ROBOT=mars  uilab ... task=mars_super_mimic/mjwarp   # Mars_v3，6 DoF 点足
```

`robot.py` 末尾的开关按环境变量动态 import `robot_rp1.py` / `robot_rpo.py` / `robot_mars.py`，
所有模块导出的变量名一致（沿用上游的 `G1_JOINT_NAMES` 名字），因此 `kinematics.py` /
`manager_terms.py` 的调用点一行都不用改。**环境变量必须和模型匹配**，否则关节表和观测维度对不上。

维度是从关节数和跟踪刚体数推出来的，不再写死：

| | G1 | RP1 | RPO | Mars_v3 |
|---|---|---|---|---|
| 关节数 | 29 | 28 | 23 | 6 |
| 跟踪刚体 | 14 | 14 | 14 | 7 |
| obs | 99 | 96 | 81 | 30 |
| context (ξ) | 33 | 32 | 27 | 10 |
| goal/frame | 73 | 71 | 61 | 27 |
| critic 额外 | 113 | 111 | 101 | 46 |

---

## 对上游 Uni-SuperMimic 改了什么

| 文件 | 改动 | 为什么 |
|---|---|---|
| `robot.py` | 末尾加 profile 开关（g1/rpo/rp1/mars），并转发 `REWARD_OVERRIDES` / `RESET_NOISE` | 上游把 G1 写死 |
| `robot_rp1.py` / `robot_rpo.py` / `robot_mars.py` | 新增 | 关节表、跟踪刚体、碰撞 geom、力矩表、站姿、`TORSO_BODY_NAME` |
| `mdp.py` | `NUM_J / OBS_DIM / XI_DIM / GOAL_FRAME_DIM / CRITIC_EXTRA` 全部改为推导；加 profile 级 `REWARD_OVERRIDES` | 支持任意 DoF；小机器人需要更紧的奖励带宽（`body_pos_std` 0.3 → 0.09 m） |
| `motion.py` | CSV 列数 `36` → `7 + NUM_J` | 同上 |
| `manager_terms.py` | ① 6 处 `context[:, 1:30]` / `xi[:, 30:33]` 改成 `1+NUM_J` 形式；② `tensor_body_names` 与 `find_bodies` 改用 profile 常量；③ 重置噪声改成 profile 可覆盖的 `_RESET_NOISE` | 支持任意 DoF；上游的重置噪声是绝对值（±0.5 m/s），对 0.25 m 的机器人等于"一脚踢飞" |
| `kinematics.py` | 固定关节刚体（`body_jntnum == 0`）也进运动链，轴线置零 | 否则点足的脚根本不在链里，`TRACKED_BODIES` 直接 KeyError |
| `env.py` | `geom_names is None` 时不覆盖 | RPO 的 MJCF 没有具名 geom |
| `registry.py` | 注册 `RP1SuperMimic` / `RPOSuperMimic` / `MarsSuperMimic` | 任务名要和 config 目录对应 |
| `evaluate.py` | `make_eval_env` 按 run 目录名推断 task（原来写死 G1）。注意目录名被 `.upper()` 过，所以 Mars 的判断要写 `MARS` | 否则报 `CrossBackendIncompatibleError` |
| `render.py` | ① 从 scene 的 `<include>` 推导机器人 xml 与根刚体名；② `qpos[:36]` 改成按实际宽度切；③ 幽灵用专用半透明材质；④ 去掉共面地面并加 MSAA | 三台机器人的 MJCF 差异太大（自带地面、`material=` 上色、根刚体名不同） |
| `rl/algos/supermimic/learner.py` | 新增 `algo.policy_init_scale`（默认 1.0，不改动上游行为） | 小机器人从"零残差"冷启动；未初始化的策略输出会让它 0.3 s 就倒 |
| `conf/.../task/{rp1,rpo,mars}_super_mimic/*` | 新增 | 28 / 23 / 6 关节、`context_dim` 32 / 27 / 10、backend overlay |

---

## 关键坑（都踩过，详见 docs）

1. **RP1 的 MJCF 自带一个地面**，和 scene 的 `floor` 共面 → 渲染出波纹。只在渲染路径里内联
   去掉，物理不动（否则和训练时的动力学不一致）。
2. **`<position>` 执行器用 `forcerange`，不是 `ctrlrange`**：后者夹的是位置目标。
3. **mjwarp 不支持 `mjSOL_PGS`**，MJCF 必须 Newton/CG。
4. **RP1 的 `robot.xml` 自带 `<?xml?>` 声明**，内联进 scene 会变成文档中间的声明 → 解析失败。
5. **接 target 的末端关节拿不到参考**：RPO 的 `ankle_roll` 恒 0（foot task 挂在 pitch link 上）、
   RP1 的 `wrist_pitch` 恒 0（hand task 挂在 wrist_yaw 上）。影响小但要知道。
6. **`soft_limit_factor=0.9` 会和参考动作打架**：RPO 的参考有 83% 的帧踩在软限位外（G1 只有 40%）。
7. **position 执行器是 `gainprm=[kp,0,0]` / `biasprm=[0,-kp,-kv]`**，改增益时只改
   `biasprm[2]` 不改 `biasprm[1]` 会把伺服变成"弹回零位"，诊断脚本会给出完全错误的结论。
8. **GMR 的 `setup.py` 依赖 `smplx @ git+github`**，别 `pip install -e .`，直接加 `PYTHONPATH`。
9. **落地对齐要用"最低几何点"，不是刚体原点**：脚是胶囊/网格，原点比鞋底高 2–6 cm，
   按原点对齐会让整段参考埋进地面（实测 RP1 100% 的帧穿地、中位 −3.2 cm）。用
   `mj_geomDistance` 对一个临时平面取精确最低点，`scripts/checks/check_ground_clearance.py` 可查。

---

## 算法要点（避免误读）

SuperMimic **不是 PPO**。策略梯度来自"在世界模型里想象 32 步、对策略做解析梯度"：
`loss = -(Σ γ^t·alive_t·r_t + γ^32·alive_32·V(s_32))`，梯度穿过世界模型回传。
critic 用同一套解析奖励做 λ-return 回归。真实数据只用来在线重训世界模型（Dyna）。
策略网络输出是**确定性**动作，没有 log_prob、没有重要性采样比、没有 clip。

奖励是一个写死的稠密模仿误差（每个跟踪刚体的位置/朝向/线速度/角速度 + 根位姿，高斯核，
满载 5.0/步），yaml 里没有可调权重——G1 / RP1 / RPO 共用同一套常数，Mars_v3 通过
profile 的 `REWARD_OVERRIDES` 收紧带宽。

---

## 授权

本仓库的补丁与脚本：MIT。但它依赖/派生于若干第三方项目，见 [THIRD_PARTY.md](THIRD_PARTY.md)：
Uni-SuperMimic（Motphys）、RoboParty GMR、RP1/RPO 描述包（CERN-OHL-W-2.0）、LAFAN1（Ubisoft）。
机器人网格与动作数据不在本仓库内，由脚本从原始来源获取。

---

## 架构

![SuperMimic 架构](docs/supermimic_architecture.png)

离线数据（CPU）→ 环境侧（4096 并行，mjwarp）→ 学习器（世界模型 + 32 步想象 rollout）
→ 部署（纯 MLP，零 GPU 依赖）。
