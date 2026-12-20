# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Track a moving goal pose in real time with model predictive control.
使用模型预测控制（MPC）实时跟踪动态目标位姿
.. raw:: html

    <div style="display:flex;gap:8px;">
    <video autoplay="True" loop="True" muted="True" preload="auto" style="width:50%"><source src="../videos/get_started_mpc.webm" type="video/webm"></video>
    <video autoplay="True" loop="True" muted="True" preload="auto" style="width:50%"><source src="../videos/get_started_humanoid_mpc.webm" type="video/webm"></video>
    </div>

Model Predictive Control (MPC) re-optimizes a short trajectory at every
control step, producing smooth actions that drive the robot toward the goal
while respecting joint limits and avoiding collisions. By warm-starting each
solve from the previous solution, cuRobo's MPC achieves real-time rates
suitable for closed-loop control and teleoperation.

Unlike single-shot motion planning (which computes one trajectory up front),
MPC continuously adapts to changing goals and dynamic obstacles. This makes
it the right choice when the target is not known in advance or when the
environment changes during execution.

By the end of this tutorial you will have:

- Configured and initialized cuRobo's MPC solver
- Set up a tracking problem from the robot's retract configuration
- Offset the end-effector goal by 20 cm and converged on it
- Saved a trajectory plot as a PDF

Step 1: Run the tutorial
--------------------------

.. code-block:: bash

   python -m curobo.examples.getting_started.reactive_control

To try MPC with a humanoid robot:

.. code-block:: bash

   python -m curobo.examples.getting_started.reactive_control --visualize --robot unitree_g1.yml

Step 2: Check the output
--------------------------

When the tutorial finishes successfully you will see::

    Target link: panda_hand
    Running MPC for 100 steps...
      Step 25/100  position error: 0.XXXX
      Step 50/100  position error: 0.XXXX
      Step 75/100  position error: 0.XXXX
      Step 100/100 position error: 0.XXXX
    Trajectory plot saved to: ~/.cache/curobo/examples/reactive_control/reactive_control.pdf

Step 3: Understand the pipeline
---------------------------------

The example runs five stages:

1. **Configure MPC**: Create an ``MPCSolverCfg`` with the robot config, scene
   model, ``optimization_dt`` (time resolution of the planned trajectory), and
   ``interpolation_steps`` (intermediate steps between optimization knots).

2. **Setup the problem**: Initialize the MPC solver with the robot's retract
   configuration and zero velocity/acceleration via ``setup``.

3. **Set the goal**: Compute the current end-effector pose with FK, offset it
   by 20 cm in Y, then initialize MPC with one IK solution, one RRT path, and
   a B-spline fit. This reseeding path does not run TrajOpt.

4. **Control loop**: At each step call ``optimize_action_sequence``, extract the
   next command after the current-state boundary sample, and feed it back as
   the current state for the next iteration. The solver warm-starts from the
   previous solution.

5. **Save**: Stack the collected joint positions into a trajectory and plot
   the joint positions over time with ``matplotlib``.

Step 4: Interactive MPC with Viser
------------------------------------

For an interactive version with a web-based 3D viewer, run:

.. code-block:: bash

   python -m curobo.examples.getting_started.reactive_control --visualize

Open http://localhost:8080 in your browser. Drag the control frames to update
the target pose and watch the robot track the goal in real time. Obstacles
in the scene are also interactive. Use ``--robot`` to change the robot and
``--port`` to change the server port.


当前 JointState
    ↓
compute_kinematics()          FK 求当前工具位姿
    ↓
GoalToolPose                  设置目标位姿
    ↓
update_goal_tool_poses_with_graph_seed()
    ├─ IK 求解目标关节
    ├─ RRT 求无碰撞路径
    └─ B-spline 拟合为 MPC 种子
    ↓
optimize_action_sequence(current_state)   每轮重新优化
    ↓
action_sequence               形状 [batch, steps, joints]
    ↓
JointTargetServo              按速度/加速度/jerk 限制生成下一状态
    ↓
new current_state             再反馈给下一轮 MPC



"""

# Standard Library
import argparse
import sys
import time
from pathlib import Path

# Third Party
import torch

# CuRobo
from curobo import runtime
from curobo.model_predictive_control import ModelPredictiveControl, ModelPredictiveControlCfg
from curobo.servo import JointTargetServo
from curobo.types import ContentPath, GoalToolPose, JointState, Pose
from curobo.viewer import ViserVisualizer


# ============================================================================
# 中文导读 / MPC 调参速查
# ============================================================================
# 这个文件有两条执行路径：
#   1. reactive_control()
#      无界面模式：机器人从默认姿态出发，末端目标在 Y 方向偏移 20 cm，
#      运行固定步数后把关节位置画成 PDF。
#   2. interactive_mpc_example()
#      Viser 交互模式：在浏览器 3D 场景里拖动目标控制框，
#      目标变化时重新做 IK + RRT（快速扩展随机树）+ B-spline 种子，再持续走 MPC 闭环。
#解释：
#**RRT（快速扩展随机树）**采样型规划器，用来在关节空间找一条从起点到目标、避开障碍物的粗略路径。这条路径通常折线多、抖动大，不能直接下发给机械臂
#**B‑spline**：用控制点表示平滑曲线 / 轨迹。优化的时候，不再直接优化一串离散路点，而是优化 B‑spline 的控制点，更容易保证速度、加速度、jerk 连续。
#**种子（trajectory seed，轨迹种子）**：可以理解为节点

# 核心数据流：
#   当前关节状态 JointState
#     -> mpc.compute_kinematics()          得到当前末端/工具位姿
#     -> 修改工具目标 Pose                  得到期望末端位姿
#     -> update_goal_tool_poses_with_graph_seed()
#          IK 求目标关节角 + RRT 找可行路径 + B-spline 生成 MPC 种子
#     -> optimize_action_sequence()         每轮基于当前状态重新优化
#     -> result.action_sequence             MPC 输出的未来关节命令窗口
#     -> JointTargetServo                   把命令变成限速/限加速度的关节目标
#     -> 新的 current_state                 再反馈回下一轮 MPC
#
# 主要可调参数（按层级）：
#   【任务层】
#     - 目标偏移量：reactive_control() 中的 0.2；interactive 则由 Viser 拖动
#     - num_steps / --num-steps：闭环控制步数，不是 MPC 的内部 horizon
#     - robot、scene_model：机器人模型和碰撞场景
#   【MPC 优化层】
#     - optimization_dt：每一步 MPC 优化的时间分辨率（秒）
#     - interpolation_steps：优化 knot 之间的插值细分；本版本要求必须为 4
#     - num_seeds：并行轨迹种子数；当前 MPC 结果路径只实现单 seed，保持 1
#     - use_graph_seed：目标变化时是否用 IK/RRT/B-spline 重新播种；设 False 时
#       setup() 后的 warmup_graph_seed() 也应一并删除，否则会报 graph seeding disabled
#     - cold_start_optimization_num_iters / warm_start_optimization_num_iters
#     - num_control_points、squared_l2_regularization_weight
#     - optimizer_collision_activation_distance：碰撞代价的激活距离
#     - position_tolerance、orientation_tolerance：收敛判定阈值
#     - non_terminal_tool_pose_weight_factor：非末端时刻的位姿跟踪权重
#     - use_deceleration_on_failure：失败时是否输出减速安全轨迹
#     - use_cuda_graph：正常运行保持 True，调试时可关闭
#   【控制器/执行层】
#     - JointTargetServo 的 kp、kd：关节位置反馈比例增益和速度阻尼增益
#     - servo_dt_s：伺服步长，需与控制循环周期匹配
#     - action_sequence 的采样索引、目标速度/加速度的传入方式
#   【命令行】
#     --visualize、--robot、--port、--num-steps、--test
#
# 调试提醒：
#   1) result.position_error 是 MPC 内部收敛指标，不是根据执行后的 current_state
#      重新做 FK 得到的末端误差；调试时建议自己调用 compute_kinematics(current_state)
#      对比真实目标位姿。
#   2) 当前循环取 action_sequence 的最后一个采样作为伺服目标。action_sequence 的
#      形状为 [batch, steps, joints]；如果目标变化后出现抖动，应优先打印并检查
#      action_sequence 的数值是否仍在关节限位内、是否出现异常大的关节值，
#      再比较不同的命令采样方式（例如 optimize_next_action() 的 next_action）。
#   3) test() 只检查 PDF 是否生成，不验证真实末端误差是否收敛到 position_tolerance。

def _make_joint_state(
    position: torch.Tensor,
    joint_names: list[str],
    velocity: torch.Tensor | None = None,
    acceleration: torch.Tensor | None = None,
) -> JointState:
    """把关节位置张量包装成带完整速度/加速度字段的 JointState。

    cuRobo 的 MPC/JointState 接口要求显式速度、加速度（部分路径还要求 jerk）。
    这里对未提供的导数补零，保证初始状态是“静止”的，避免 None 进入状态转移。

    Args:
        position: 形状为 [batch, dof] 的关节位置张量。
        joint_names: 与 position 最后一维对应的活动关节名。
        velocity: 可选速度；默认全零。
        acceleration: 可选加速度；默认全零。

    Returns:
        一个带 position/velocity/acceleration 的 JointState。
    """
    # JointState.from_position 会补全位置对应的零速度/零加速度/零 jerk。
    joint_state = JointState.from_position(position, joint_names=joint_names)
    joint_state.velocity = torch.zeros_like(position) if velocity is None else velocity
    # 如果调用者给了速度/加速度，就用给定值覆盖默认的零；未给则保持零。
    joint_state.acceleration = (
        torch.zeros_like(position) if acceleration is None else acceleration
    )
    return joint_state


def reactive_control(num_steps: int = 100):
    """Run a headless MPC control loop that tracks a target pose.

    This function sets up an MPC solver for the Franka robot, offsets the
    end-effector goal by 20 cm in the Y direction, and runs a fixed number
    of MPC iterations to converge on the target. The resulting joint-position
    trajectory is saved as a PDF plot.

    Args:
        num_steps: Number of MPC iterations to run.

    Returns:
        bool: True if the trajectory was saved successfully.
    """
    # ------------------------------------------------------------------
    # 1. 配置 MPC 与关节伺服器
    # ------------------------------------------------------------------
    # ModelPredictiveControlCfg.create() 是主要调参入口。这里显式给出的
    # 参数如下；未给出的字段使用 YAML/类默认值（见 MPCSolverCfg）。
    #
    # 其他常用可调字段及其默认值：
    #   position_tolerance=0.005 m       末端位置收敛阈值；越小要求越精确
    #   orientation_tolerance=0.05 rad  末端姿态收敛阈值
    #   optimizer_collision_activation_distance=0.01
    #                                   离障碍物多近开始启用碰撞代价（越大越保守）
    #   warm_start_optimization_num_iters=200
    #   cold_start_optimization_num_iters=300
    #                                   热启动/冷启动的 L-BFGS 迭代预算；越大越贵也可能更稳
    #   num_control_points=None          B-spline 控制点数量；越多越灵活但求解更慢
    #   squared_l2_regularization_weight=None
    #                                   速度/加速度/jerk 的平滑正则权重列表；越大越平滑
    #   non_terminal_tool_pose_weight_factor=0.0
    #                                   非末端时刻的位姿跟踪权重；增大可增强中间路径跟踪
    #   use_deceleration_on_failure=True 优化失败时输出减速轨迹
    #   deceleration_time=None, max_deceleration_time=2.0
    #                                   减速时间/上限；失败时保护机械臂
    #
    # 推荐调试顺序：
    #   先确认目标可达且无碰撞 -> 再调 Graph seed / 场景碰撞距离 ->
    #   再调 optimization_dt 与 Servo kp/kd -> 最后调 horizon/控制点/正则权重。
    config = ModelPredictiveControlCfg.create(
        robot="franka.yml",                 # 机器人配置：关节数、限位、工具帧、碰撞球
        scene_model="collision_table.yml",  # 场景：场景中的桌子/障碍物用于碰撞约束
        use_cuda_graph=True,                # 正常运行时保持 True 提速；仅在调试内核/逻辑时设 False
        optimization_dt=0.025,              # MPC 每一步的时间分辨率；影响轨迹时间尺度、响应速度与控制频率
        interpolation_steps=4,              # B-spline 插值细分；当前 MPC 配置要求必须为 4（否则会报错）
        num_seeds=1,                        # 每次求解使用的轨迹种子数；使用 Graph seed 时要求 1
        use_graph_seed=True,                # 目标变化时用 IK+RRT+B-spline 生成新种子，适合大幅目标变化
    )
    mpc = ModelPredictiveControl(config)

    # JointTargetServo 是“执行层”，不是 MPC 优化器的一部分：
    # MPC 给出离散的关节命令，Servo 再把命令平滑成满足速度/加速度/加加速度限制的
    # 实际关节轨迹。默认 kp=8.0、kd=0.1；抖振或响应慢时可以重点调这两个量。
    servo = JointTargetServo(
        joint_limits=mpc.kinematics.get_joint_limits(),
        servo_dt_s=config.optimization_dt,  # 必须与 MPC 控制循环/优化步长匹配
    )

    # ------------------------------------------------------------------
    # 2. 从默认（retract）姿态初始化
    # ------------------------------------------------------------------
    # current_state 是闭环中的“真实/测量状态”。这里从机器人默认关节位置开始，
    # batch 维为 1；初始速度和加速度均为零。
    current_state = _make_joint_state(
        mpc.default_joint_position.clone().unsqueeze(0),
        joint_names=mpc.joint_names,
    )
    # 让 Servo 的内部命令状态从同一个初始状态开始，避免从零状态突然跳变。
    servo.reset(current_state)

    # setup() 内部会做第一次 cold-start 优化，把 MPC 的缓冲区建立起来；
    # warmup_graph_seed() 预加载/编译 IK、RRT 和 B-spline 拟合路径，
    # 避免用户第一次拖动目标时才承担初始化延迟。
    mpc.setup(current_state)
    mpc.warmup_graph_seed()

    # ------------------------------------------------------------------
    # 3. 设置目标：把当前末端工具位姿在 Y 方向偏移 20 cm
    # ------------------------------------------------------------------
    # compute_kinematics(current_state) 对应当前关节状态做 FK，得到
    # tool_poses；目标只需修改工具位置，工具姿态保持不变。
    kin_result = mpc.compute_kinematics(current_state)
    goal_poses = kin_result.tool_poses.to_dict()
    target_link = mpc.tool_frames[0]
    # 注意：这里的 0.2 是任务层面的目标偏移，调它可以测试 MPC 的跟踪能力；
    # 若目标超出工作空间或发生碰撞，IK/RRT/MPC 可能失败或失稳。
    goal_poses[target_link].position[..., 1] += 0.2

    # Graph seed 不是运行中的控制器：它只负责给下一轮 MPC 一个可行初始轨迹。
    # 内部流程是：IK 求目标关节解 -> 机器人 RRT 搜索无碰撞路径 ->
    # 用 B-spline 拟合为 action_horizon 长度的种子。
    # use_joint_goal 默认为 True，因此还会同时启用 IK 目标关节跟踪；
    # 若想测试纯笛卡尔目标跟踪，可在调试时传入 use_joint_goal=False。
    graph_seed_success = mpc.update_goal_tool_poses_with_graph_seed(
        GoalToolPose.from_poses(goal_poses, ordered_tool_frames=mpc.tool_frames, num_goalset=1),
        current_state=current_state,
    )

    print(f"Target link: {target_link}")
    # last_graph_seed_* 是 Graph seed 各阶段耗时；RRT/IK 失败时也会保留目标，
    # 但不会得到新的种子轨迹。Graph seed 成功不等于闭环 MPC 一定收敛。
    print(
        f"Graph seed: {'success' if graph_seed_success else 'failed'} "
        f"({mpc.last_graph_seed_time * 1000.0:.2f} ms total, "
        f"{mpc.last_graph_seed_ik_time * 1000.0:.2f} ms IK, "
        f"{mpc.last_graph_seed_graph_time * 1000.0:.2f} ms RRT, "
        f"{mpc.last_graph_seed_fit_time * 1000.0:.2f} ms fit)"
    )
    print(f"Running MPC for {num_steps} steps...")

    # ------------------------------------------------------------------
    # 4. 闭环控制：每轮都重新优化，只执行当前命令窗口
    # ------------------------------------------------------------------
    # 这不是“一次规划、一直执行”的开环轨迹；每次 optimize_action_sequence()
    # 都是从当前状态重新求解，并用上次结果做 warm start。
    # current_state 的初始位置也会放进轨迹，因此最后 PDF 有 num_steps + 1 个时刻。
    trajectory_positions = [current_state.position.squeeze(0).clone()]

    for step in range(num_steps):
        # optimize_action_sequence() 不是只返回一个动作，而是返回一个命令窗口：
        # action_sequence.position 形状为 [batch, steps, dof]。
        result = mpc.optimize_action_sequence(current_state)

        if result.action_sequence is not None and result.action_sequence.position.shape[1] > 0:
            # 本示例用命令窗口的“最后一个采样”作为伺服目标。
            # 调试时这里是最值得检查的地方之一：action_sequence 的数值是否仍
            # 在关节限位内？目标速度/加速度是否过大？是否出现高频振荡？
            target_state = _make_joint_state(
                result.action_sequence.position[:, -1, :].clone(),
                joint_names=mpc.joint_names,
                velocity=result.action_sequence.velocity[:, -1, :],
                acceleration=result.action_sequence.acceleration[:, -1, :],
            )
            # Servo 不直接跳到 MPC 命令，而是按 kp/kd 和关节速度/加速度/jerk
            # 限制生成下一步命令；这一步才是真正被“执行”的关节状态。
            servo.set_target(target_state)
            current_state = servo.step(current_state)

            trajectory_positions.append(current_state.position.squeeze(0).clone())

        if (step + 1) % 25 == 0:
            # result.position_error 来自 MPC 的内部收敛指标，不能直接等同于
            # 执行后用 FK 算出的实际末端误差；调试时可额外调用
            # mpc.compute_kinematics(current_state) 与目标位姿比较。
            pos_err = result.position_error
            err_str = f"{pos_err.item():.4f}" if pos_err is not None else "N/A"
            print(f"  Step {step + 1}/{num_steps}  position error: {err_str}")

    # ------------------------------------------------------------------
    # 5. 保存关节轨迹图
    # ------------------------------------------------------------------
    import matplotlib.pyplot as plt

    out = Path(runtime.cache_dir) / "examples" / "reactive_control"
    out.mkdir(parents=True, exist_ok=True)
    save_path = out / "reactive_control.pdf"

    # trajectory_positions 每个元素是 [dof]；stack 后是 [time, dof]。
    # 时间轴这里按每轮 MPC 优化步长 optimization_dt 计算。
    positions = torch.stack(trajectory_positions, dim=0).cpu().numpy()
    t = [i * config.optimization_dt for i in range(positions.shape[0])]

    fig, ax = plt.subplots(figsize=(10, 5))
    for j, name in enumerate(mpc.joint_names):
        ax.plot(t, positions[:, j], label=name)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Joint position (rad)")
    ax.set_title("Reactive Control Trajectory")
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(str(save_path))
    plt.close(fig)

    print(f"Trajectory plot saved to: {save_path}")
    return True


def interactive_mpc_example(robot_file="franka.yml", port=8080):
    """Launch an interactive Viser viewer for real-time MPC tracking.

    Sets up a web-based 3D viewer where you can drag control frames to update
    the target pose and watch the robot track the goal with MPC in real time.
    Obstacles in the scene are also interactive.

    每次目标或障碍物发生变化时，会更新 MPC 问题并重新做 Graph seed；
    即使目标不变，也会按控制周期持续 optimize_action_sequence() 闭环求解。

    Args:
        robot_file: Robot config file name.
        port: Viser server port.
    """
    # ------------------------------------------------------------------
    # 1. 创建 3D 可视化器（Viser Web 服务器）
    # ------------------------------------------------------------------
    # connect_ip="0.0.0.0" 会让同一局域网内的其他设备也能打开网页；
    # 若只想本机访问，可改为 "127.0.0.1"。
    viser_viz = ViserVisualizer(
        content_path=ContentPath(robot_config_file=robot_file),
        connect_ip="0.0.0.0",
        connect_port=port,
        add_control_frames=True,           # 为工具/目标/障碍物生成可拖动的控制框
        visualize_robot_spheres=False,     # 调碰撞球可视化时可设 True
        add_robot_to_scene=True,           # 加载机器人 URDF 到页面
    )

    # ------------------------------------------------------------------
    # 2. 配置 MPC（交互模式使用 collision_test 场景和 0.03 s 步长）
    # ------------------------------------------------------------------
    # 与无界面版本的差异：
    #   - scene_model 换成 collision_test.yml：包含一个较高的障碍物，便于测试避障；
    #   - optimization_dt 设为 0.03：交互循环按约 33 Hz 运行；
    #   - optimizer_collision_activation_distance=0.03：离障碍物 3 cm 内开始施加碰撞代价；
    #     这个值越大越早/越强地避障，但过大可能让可行域变窄、动作变保守。
    config = ModelPredictiveControlCfg.create(
        robot=robot_file,
        scene_model="collision_test.yml",
        use_cuda_graph=True,
        optimization_dt=0.03,
        interpolation_steps=4,
        optimizer_collision_activation_distance=0.03,
        num_seeds=1,
        use_graph_seed=True,
    )

    # ------------------------------------------------------------------
    # 3. 把场景障碍物加入 Viser，并保留上一帧位姿用于检测“是否被拖动”
    # ------------------------------------------------------------------
    scene_cfg = config.scene_collision_cfg.scene_model
    obstacle_frames = viser_viz.add_scene(scene_cfg, add_control_frames=True)
    old_obstacle_poses = {
        k: Pose.from_numpy(obstacle_frames[k].position, obstacle_frames[k].wxyz)
        for k in obstacle_frames.keys()
    }

    # MPC 优化器、Servo 和当前状态的初始化与无界面版本一致。
    mpc = ModelPredictiveControl(config)
    servo = JointTargetServo(
        joint_limits=mpc.kinematics.get_joint_limits(),
        servo_dt_s=config.optimization_dt,
    )

    current_state = _make_joint_state(
        mpc.default_joint_position.clone().unsqueeze(0),
        joint_names=mpc.joint_names,
    )
    servo.reset(current_state)

    mpc.setup(current_state)
    mpc.warmup_graph_seed()

    # 交互模式启动时，先把目标设成当前末端位姿（不偏移），
    # 这样机器人一开始是稳定的；之后由用户拖动目标。
    # 这里的 run_ik=False 表示只更新笛卡尔目标，不额外做 IK 目标关节跟踪；
    # 后续用户拖动目标时会走 Graph seed（默认 use_joint_goal=True）。
    kin_result = mpc.compute_kinematics(current_state)
    target_link_poses = kin_result.tool_poses.to_dict()
    mpc.update_goal_tool_poses(
        GoalToolPose.from_poses(
            target_link_poses, ordered_tool_frames=mpc.tool_frames, num_goalset=1,
        ),
        run_ik=False,
    )

    print(f"\nInteractive MPC running at http://localhost:{port}")
    print(f"Target links: {mpc.tool_frames}")
    print("Drag the end-effector gizmo to update the goal pose.")
    print("Press Ctrl+C to exit.\n")

    # 用 Pose.__eq__ 与上一帧比较；pose_changed 是“本帧是否有目标或障碍物变化”的标记。
    previous_target_poses = None
    pose_changed = False

    # ------------------------------------------------------------------
    # 4. 交互闭环：读场景/目标 -> 变化时重新播种 -> MPC -> Servo -> 渲染
    # ------------------------------------------------------------------
    while True:
        loop_start = time.perf_counter()
        # 读取障碍物控制框的当前位姿；拖动障碍物后同步给碰撞检查器。
        obstacle_poses = {
            k: Pose.from_numpy(obstacle_frames[k].position, obstacle_frames[k].wxyz)
            for k in obstacle_frames.keys()
        }

        for k in obstacle_poses.keys():
            if obstacle_poses[k] != old_obstacle_poses[k]:
                # 只更新位姿，不重建 MPC；下一轮优化会使用新的障碍物位置。
                mpc.scene_collision_checker.update_obstacle_pose(k, obstacle_poses[k])
                pose_changed = True
        old_obstacle_poses = {k: v.clone() for k, v in obstacle_poses.items()}

        # 读取工具目标框位姿。其坐标系应与 FK/GoalToolPose 使用的机器人基座坐标系
        # 一致；固定基座机器人通常就是 world/base 重合的坐标系。
        target_poses = viser_viz.get_control_frame_pose()

        if previous_target_poses is None:
            previous_target_poses = target_poses
        else:
            for frame_name in target_poses.keys():
                if target_poses[frame_name] != previous_target_poses[frame_name]:
                    previous_target_poses = {k: v.clone() for k, v in target_poses.items()}
                    pose_changed = True
                    break

        if pose_changed:
            # 目标/障碍物变化时，重新做 IK + RRT + B-spline seed。
            # get_control_frame_pose() 返回的是工具 frame 名；这里 replace 是为了
            # 兼容可能带 target_ 前缀的实现（当前实现通常已经是实际 frame 名）。
            target_link_poses = {
                k.replace("target_", ""): v for k, v in target_poses.items()
            }
            # 默认 use_joint_goal=True：除了笛卡尔目标，还会跟踪 IK 找到的关节目标。
            # use_graph_seed 的 RRT 在目标大范围变化/需要绕障时很有用；代价是
            # 每次拖动都会有一次 IK+RRT 计算，所以拖动过程可能不如纯 MPC 流畅。
            graph_seed_success = mpc.update_goal_tool_poses_with_graph_seed(
                GoalToolPose.from_poses(
                    target_link_poses,
                    ordered_tool_frames=mpc.tool_frames,
                    num_goalset=1,
                ),
                current_state=current_state,
            )
            # 只打印耗时；这里的成功仍然是“播种成功”，不是闭环收敛保证。
            print(
                f"Graph seed: {'success' if graph_seed_success else 'failed'} "
                f"({mpc.last_graph_seed_time * 1000.0:.2f} ms)"
            )
            pose_changed = False

        # 每轮都重新优化；即使目标不动，MPC 也会用当前状态做一次闭环修正。
        mpc_result = mpc.optimize_action_sequence(current_state)

        if (
            mpc_result.action_sequence is not None
            and mpc_result.action_sequence.position.shape[1] > 0
        ):
            # 与无界面模式相同：取命令窗口最后一个采样作为伺服目标。
            # 若拖动后抖动，优先检查 action_sequence 是否出现异常大的关节值，
            # 以及 Servo 的 kp/kd、优化步长是否合适。
            target_state = _make_joint_state(
                mpc_result.action_sequence.position[:, -1, :].clone(),
                joint_names=mpc.joint_names,
                velocity=mpc_result.action_sequence.velocity[:, -1, :],
                acceleration=mpc_result.action_sequence.acceleration[:, -1, :],
            )
            servo.set_target(target_state)
            current_state = servo.step(current_state)

            # 把执行后的关节状态送到网页机器人模型。
            viser_viz.set_joint_state(current_state.squeeze(0))

        # 控制周期尽量接近 optimization_dt；计算超时就下一轮立即继续（不累积欠账）。
        loop_time = time.perf_counter() - loop_start
        time.sleep(max(0.0, config.optimization_dt - loop_time))


def test():
    """Run reactive control example as a self-test.

    这里是一个“冒烟测试”：只检查 reactive_control() 能返回并且 PDF 文件存在，
    并不检查真实末端误差是否降到 position_tolerance，也不检查是否存在抖动。
    """
    assert reactive_control(), "Reactive control failed"
    out = Path(runtime.cache_dir) / "examples" / "reactive_control"
    assert (out / "reactive_control.pdf").exists(), "reactive_control.pdf not created"


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Reactive Control with cuRobo")
    parser.add_argument("--test", action="store_true", help="Run as self-test with assertions")
    parser.add_argument(
        "--num-steps", type=int, default=100, help="Number of MPC steps (default: 100)",
    )
    parser.add_argument(
        "--visualize", action="store_true",
        help="Launch interactive Viser viewer for real-time MPC",
    )
    parser.add_argument(
        "--robot", type=str, default="franka.yml", help="Robot config file (default: franka.yml)",
    )
    parser.add_argument(
        "--port", type=int, default=8080, help="Viser server port (default: 8080)",
    )
    # 参数说明：
    #   --test      运行无界面 MPC 并只检查 PDF 是否生成
    #   --visualize 打开 Viser 的 3D 交互页面
    #   --num-steps 无界面模式的控制步数（默认 100）
    #   --robot     机器人配置文件，例如 franka.yml、unitree_g1.yml
    #   --port      Viser Web 端口（默认 8080）
    args = parser.parse_args()

    if args.test:
        test()
        sys.exit(0)

    if args.visualize:
        interactive_mpc_example(robot_file=args.robot, port=args.port)
        return

    reactive_control(num_steps=args.num_steps)


if __name__ == "__main__":
    main()
