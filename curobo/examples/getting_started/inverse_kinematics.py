# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Solve inverse kinematics on the GPU with multi-seed optimization.

.. raw:: html

    <div style="display:flex;gap:8px;">
    <video autoplay="True" loop="True" muted="True" preload="auto" style="width:50%"><source src="../videos/get_started_ik.webm" type="video/webm"></video>
    <video autoplay="True" loop="True" muted="True" preload="auto" style="width:50%"><source src="../videos/get_started_differential_ik.webm" type="video/webm"></video>
    </div>

Inverse kinematics (IK) finds the joint angles that place a robot's
end-effector at a desired 6-DOF pose. cuRobo formulates IK as a nonlinear
optimization problem and solves many random seeds in parallel on the GPU,
achieving high success rates and sub-millimeter accuracy in a single call.
The same solver supports batched targets, scene-aware collision avoidance,
self-collision checking, and runtime world updates.

By the end of this tutorial you will have:

- Solved IK for a single target pose and verified the result with FK
- Solved IK for 100 target poses in a single batched call
- Added obstacles and self-collision checking for collision-free IK
- Updated the obstacle scene at runtime without recreating the solver
- Launched an interactive Viser viewer for real-time drag-and-solve IK
- Visualized a 3D reachability map as a colored point cloud

Step 1: Run the tutorial
--------------------------

.. code-block:: bash

   python -m curobo.examples.getting_started.inverse_kinematics

This runs single, batched, and collision-free IK in sequence. Three interactive
visualization modes are also available:

.. code-block:: bash

   python -m curobo.examples.getting_started.inverse_kinematics --visualize

Full IK (LM + LBFGS): drag the end-effector gizmo to solve IK in real time;
drag obstacles to see collision avoidance adapt.

.. code-block:: bash

   python -m curobo.examples.getting_started.inverse_kinematics --differential

Differential IK: smooth reactive control that tracks the gizmo continuously,
suitable for teleoperation-style interaction.

.. code-block:: bash

   python -m curobo.examples.getting_started.inverse_kinematics --reachability

To try reachability with a dual-arm robot:

.. code-block:: bash

   python -m curobo.examples.getting_started.inverse_kinematics --reachability --robot dual_ur10e.yml

Reachability map: a 100x100 grid of IK queries is solved on a 2D slice plane
and displayed as an image (green = reachable, red = unreachable). Drag the
gizmo to move or rotate the plane; use the slider to resize it.

All three modes open at http://localhost:8080 in your browser.

Step 2: Check the output
--------------------------

When the tutorial finishes successfully you will see::

    === Single IK ===
    IK solved!
      Joint angles: tensor(...)
      Position error: 0.XXX mm

    === Batched IK (100 poses) ===
    Solved 95/100 poses (95% success)
    Mean position error: 0.XXX mm
    Max position error:  0.XXX mm

    === Collision-Free IK ===
    Single collision-free IK solved!
      Position error: 0.XXX mm

    After adding obstacle -- still solved!
      Position error: 0.XXX mm

    Batched collision-free IK: 48/50 solved

Step 3: Understand the pipeline
---------------------------------

The tutorial demonstrates four levels of IK solving:

1. **Single IK**: Create an ``InverseKinematics`` with ``num_seeds=32``, define a target
   ``Pose`` (position + quaternion in wxyz order), and call ``solve_pose``.
   The solver runs 32 parallel optimization seeds and returns the best
   solution. Verify by running FK on the solution and checking the position
   error.

2. **Batched IK**: Pass a ``Pose`` with shape ``(B, 3)`` positions and
   ``(B, 4)`` quaternions to ``solve_pose``. All B targets are solved in
   parallel on the GPU, useful for reachability analysis or grasp pose
   evaluation.

3. **Collision-free IK**: Pass ``scene_model`` and ``self_collision_check=True``
   when creating the solver config. The optimizer adds collision cost terms
   that keep every robot link sphere clear of obstacles and other links.

4. **Runtime world updates**: Call ``update_world`` with a new ``Scene``
   to add, remove, or move obstacles without recreating the solver.

Step 4: Interactive IK with Viser (advanced)
----------------------------------------------

All three interactive modes launch a `Viser <https://viser.studio>`_ web viewer
that renders the robot, its collision spheres, and scene obstacles.

- **Full IK** (``--visualize``): Uses the complete LM + LBFGS optimization
  pipeline. A 6-DOF gizmo lets you drag the end-effector target; the solver
  re-runs on every gizmo update. Obstacles are interactive -- drag them to new
  positions and the solver automatically avoids them.

- **Differential IK** (``--differential``): Smooth, continuous tracking where
  each solve warm-starts from the previous solution, producing small
  joint-space steps ideal for reactive control and teleoperation.

- **Reachability map** (``--reachability``): Solves a dense grid of IK queries
  on a 2D slice plane and visualizes success as a colored point cloud
  (green = reachable, red = unreachable). Drag the gizmo to reposition or
  rotate the plane; use the slider to resize it.

Step 5: Reachability analysis with batched IK
-----------------------------------------------

.. raw:: html

    <video autoplay="True" loop="True" muted="True" preload="auto" width="100%"><source src="../videos/get_started_reachability.webm" type="video/webm"></video>

A common use of batched IK is **reachability analysis**: given a robot
configuration and scene, which end-effector poses can the robot actually reach?
cuRobo's ``solve_pose`` solves thousands of IK queries in a single GPU call,
making it practical to sweep a dense grid of candidate poses and classify each
as reachable or unreachable.

The ``--reachability`` mode demonstrates this by sampling a 100x100 grid of
positions on a 2D slice plane, solving IK for every grid point, and coloring
the result (green = solved, red = failed). Because the solver is
collision-aware, the reachability map automatically reflects obstacles and
self-collision constraints -- adding an obstacle carves out an unreachable
region in real time.

This workflow is useful for:

- **Workcell design**: verify that a robot can reach all required task poses
  before committing to a layout.
- **Grasp filtering**: pre-screen candidate grasp poses and discard
  unreachable ones before running the full motion planner.
- **Multi-arm coverage**: with robots like ``dual_ur10e.yml``, visualize the
  overlapping workspace of two arms to plan handoff zones.
"""

# ===========================================================================
# 中文导读（文件结构）
#   这个示例演示 cuRobo 的逆运动学（IK）四种用法，入口在 main()：
#     1) single_ik_example         单个目标位姿 → 解 7 个关节角（32 个随机初值并行）
#     2) batched_ik_example        100 个目标一次批量求解（可达性/抓取筛选的基础）
#     3) collision_free_ik_example 桌子 + 自碰撞约束，并演示运行时加障碍物 update_world
#     4) interactive_ik_example    --visualize：viser 网页里拖 gizmo 实时解 IK
#        differential_ik_example  --differential：LM + 速度/加速度正则 + 伺服，平滑跟踪
#        reachability_example     --reachability：在 2D 切片上做 100×100 次 IK 画热图
#   单目标数据流：Pose(位置+四元数) → GoalToolPose → ik.solve_pose() → 关节角 + 误差
#   单位约定：长度=米，四元数顺序=wxyz，position_error 字段单位=米
# ===========================================================================
# 标准库
import argparse
import sys
import time
import copy

# 第三方
import numpy as np
import torch

# cuRobo 公共 API（Cfg=纯配置数据；InverseKinematics=GPU 求解器）
from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from curobo.scene import Cuboid, Scene
from curobo.servo import JointTargetServo
from curobo.types import ContentPath, GoalToolPose, JointState, Pose
from curobo.viewer import ViserVisualizer


# ---------------------------------------------------------------------------
# 小工具（只给 differential_ik_example 用）：把 IK 输出整理成 servo 需要的 (batch, dof)
#   - IK 结果的 position 可能是 (dof,) / (batch, dof) / (batch, 1, dof)
#   - servo.step 需要二维输入；速度项不能是 None，缺省补 0
# ---------------------------------------------------------------------------
def _as_servo_joint_state(
    joint_state: JointState,
    require_velocity: bool = False,
) -> JointState:
    """Convert solver joint state output to the servo's ``(batch, dof)`` shape."""
    # clone：不改调用方传入的对象
    servo_state = joint_state.clone()
    if servo_state.position.ndim == 1:
        # ① 统一成二维 (batch, dof)
        servo_state = servo_state.unsqueeze(0)
    if servo_state.position.ndim == 3:
        servo_state = servo_state.squeeze(1)
    # ② servo 需要速度；没有就补零
    if require_velocity and servo_state.velocity is None:
        servo_state.velocity = torch.zeros_like(servo_state.position)
    return servo_state


# ---------------------------------------------------------------------------
# 1) 单目标 IK：给一个 6-DOF 末端位姿，解出关节角
#    num_seeds=32：并行跑 32 组随机初值，取最优（IK 非凸，多初值是成功率的保证）
# ---------------------------------------------------------------------------
def single_ik_example():
    """Solve IK for a single target pose.

    Returns:
        True if IK succeeded.
    """
    # ① 配置：机器人 franka.yml + 32 个随机初值
    config = InverseKinematicsCfg.create(
        robot="franka.yml",
        num_seeds=32,
    )
    # ② 建求解器（构造一次，之后反复调用）
    ik = InverseKinematics(config)
    # 第 0 个工具帧 = panda_hand（franka.yml 里定义的工具坐标系名）
    target_link = ik.tool_frames[0]

    # ③ 目标位姿：位置 (m) + 四元数 (wxyz)；[1,0,0,0] 表示零位姿态（无旋转）
    goal_pose = Pose(
        position=torch.tensor([[0.4, 0.0, 0.4]], device="cuda", dtype=torch.float32),
        quaternion=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda", dtype=torch.float32),
    )

    # ④ 求解：GoalToolPose.from_poses 把 {工具帧名: Pose} 打包成求解器输入
    result = ik.solve_pose(GoalToolPose.from_poses({target_link: goal_pose}, num_goalset=1))

    # ⑤ 结果：success(bool) / js_solution(关节角) / position_error(米)
    if result.success.item():
        print("IK solved!")
        # js_solution 形状 [1,1,9]：7 个主动关节 + 2 个锁定夹爪关节(0.04)
        print(f"  Joint angles: {result.js_solution.position}")
        print(f"  Position error: {result.position_error.item() * 1000:.3f} mm")
        return True
    else:
        print("IK failed -- target may be unreachable")
        return False


# ---------------------------------------------------------------------------
# 2) 批量 IK：100 个目标一次求解（GPU 并行）
#    典型用途：可达性分析、抓取位姿预筛选
# ---------------------------------------------------------------------------
def batched_ik_example():
    """Solve IK for a batch of target poses.

    Returns:
        True if at least one pose was solved.
    """
    # 目标数；下面 max_batch_size 必须 >= 这个数
    n_poses = 100
    config = InverseKinematicsCfg.create(
        robot="franka.yml",
        num_seeds=32,
        max_batch_size=n_poses,
    )
    ik = InverseKinematics(config)
    target_link = ik.tool_frames[0]
    # 100 个目标：固定在 y=0、z=0.4，x 从 0.2 到 0.8 m 均匀采样
    positions = torch.zeros(n_poses, 3, device="cuda", dtype=torch.float32)
    positions[:, 0] = torch.linspace(0.2, 0.8, n_poses)
    positions[:, 1] = 0.0
    positions[:, 2] = 0.4

    # 姿态全部用零位（四元数 wxyz = [1,0,0,0]）
    quaternions = torch.zeros(n_poses, 4, device="cuda", dtype=torch.float32)
    quaternions[:, 0] = 1.0

    # Pose 支持 batch 维度：position (B,3)、quaternion (B,4)
    goal_poses = Pose(position=positions, quaternion=quaternions)

    # 一次 solve_pose 解全部目标
    result = ik.solve_pose(GoalToolPose.from_poses({target_link: goal_poses}, num_goalset=1))

    # 成功结果是长度 B 的布尔掩码
    n_success = result.success.sum().item()
    print(f"Solved {n_success}/{n_poses} poses ({100 * n_success / n_poses:.0f}% success)")

    successful = result.success.squeeze()
    if n_success > 0:
        # 用掩码挑出成功的，统计误差（*1000 转成毫米）
        pos_errors = result.position_error[successful]
        print(f"Mean position error: {pos_errors.mean().item() * 1000:.3f} mm")
        print(f"Max position error:  {pos_errors.max().item() * 1000:.3f} mm")
    return n_success > 0


# ---------------------------------------------------------------------------
# 3) 带碰撞约束的 IK：场景碰撞（桌子）+ 机器人自碰撞
#    还演示 update_world：运行时换障碍物，不用重建求解器
# ---------------------------------------------------------------------------
def collision_free_ik_example():
    """Solve collision-free IK with obstacles.

    Returns:
        True if single collision-free IK succeeded.
    """
    # 与前面相同的目标位姿 (0.4, 0, 0.4)
    goal_pose = Pose(
        position=torch.tensor([[0.4, 0.0, 0.4]], device="cuda", dtype=torch.float32),
        quaternion=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda", dtype=torch.float32),
    )

    # Solve single collision-free IK with table scene
    # ① 带场景 + 自碰撞的配置；scene_model 指向 collision_table.yml
    config = InverseKinematicsCfg.create(
        robot="franka.yml",
        scene_model="collision_table.yml",
        num_seeds=32,
        self_collision_check=True,
    )
    ik = InverseKinematics(config)
    target_link = ik.tool_frames[0]

    # 注意：目标在桌面高度附近，求解器要同时满足到达 + 不碰桌子
    result = ik.solve_pose(GoalToolPose.from_poses({target_link: goal_pose}, num_goalset=1))

    if result.success.item():
        print("Single collision-free IK solved!")
        print(f"  Position error: {result.position_error.item() * 1000:.3f} mm")
    else:
        print("Single collision-free IK failed")

    # 在当前场景上再加一个方块障碍：位置 (0.5,0,0.3)，尺寸 0.1×0.3×0.2 m
    # Solve with an additional obstacle (new solver instance with collision cache)
    new_obstacle = Cuboid(
        name="box_1",
        pose=[0.5, 0.0, 0.3, 1, 0, 0, 0],
        dims=[0.1, 0.3, 0.2],
    )
    # collision_cache 声明容量：本求解器最多可放 10 个 cuboid（超过要重建）
    config_with_cache = InverseKinematicsCfg.create(
        robot="franka.yml",
        scene_model="collision_table.yml",
        num_seeds=32,
        self_collision_check=True,
        collision_cache={"cuboid": 10},
    )
    # ② 用带缓存的配置新建求解器
    ik2 = InverseKinematics(config_with_cache)
    # ③ update_world：直接替换整个场景（只放这个方块）；不需要重建 IK
    ik2.update_world(Scene(cuboid=[new_obstacle]))

    result = ik2.solve_pose(GoalToolPose.from_poses({target_link: goal_pose}, num_goalset=1))
    if result.success.item():
        # 目标不变，加了障碍后仍能解 —— 机械臂会换个姿态绕开
        print("\nAfter adding obstacle -- still solved!")
        print(f"  Position error: {result.position_error.item() * 1000:.3f} mm")

    # Batched collision-free IK (fresh solver instance)
    # ④ 批量碰撞 IK：50 个目标；同样需要 max_batch_size
    n_poses = 50
    positions = torch.zeros(n_poses, 3, device="cuda", dtype=torch.float32)
    positions[:, 0] = torch.linspace(0.3, 0.7, n_poses)
    positions[:, 1] = 0.0
    positions[:, 2] = 0.4

    quaternions = torch.zeros(n_poses, 4, device="cuda", dtype=torch.float32)
    quaternions[:, 0] = 1.0

    goal_poses = Pose(position=positions, quaternion=quaternions)

    config_batch = InverseKinematicsCfg.create(
        robot="franka.yml",
        scene_model="collision_table.yml",
        num_seeds=32,
        self_collision_check=True,
        max_batch_size=n_poses,
    )
    ik3 = InverseKinematics(config_batch)
    result = ik3.solve_pose(GoalToolPose.from_poses({target_link: goal_poses}, num_goalset=1))

    n_success = result.success.sum().item()
    print(f"\nBatched collision-free IK: {n_success}/{n_poses} solved")
    return True


# ---------------------------------------------------------------------------
# 4) 交互式完整 IK（--visualize）
#    viser 是浏览器里的 3D 前端；拖动末端 gizmo → 实时重解 IK；拖障碍 → 更新碰撞
#    求解器配置：LBFGS 优化器 + 1 个初值（交互要快，不并行多初值）
# ---------------------------------------------------------------------------
def interactive_ik_example(robot_file="franka.yml", port=8080):
    """Launch an interactive Viser viewer for real-time IK solving."""

    # ① 起 viser 服务（端口来自 --port）；control frame 是每个工具帧的拖拽 gizmo
    viser_viz = ViserVisualizer(
        content_path=ContentPath(robot_config_file=robot_file),
        connect_ip="0.0.0.0",
        connect_port=port,
        add_control_frames=True,
        visualize_robot_spheres=False,
        add_robot_to_scene=True,
    )

    # ② 求解器配置：指定优化器/评价/场景/是否用 CUDA Graph
    config = InverseKinematicsCfg.create(
        robot=robot_file,
        optimizer_configs=["ik/lbfgs_ik.yml"],
        metrics_rollout="metrics_base.yml",
        transition_model="ik/transition_ik.yml",
        scene_model="collision_test.yml",
        use_cuda_graph=True,
        num_seeds=1,
        seed_solver_num_seeds=1,
    )
    # warp 版碰撞检测（比原版快）
    config.scene_collision_cfg.use_warp_collision = True
    # 把场景里的障碍物也画出来并生成拖拽手柄：{名字: 手柄}
    scene_cfg = config.scene_collision_cfg.scene_model
    obstacle_frames = viser_viz.add_scene(scene_cfg, add_control_frames=True)
    # 记录障碍初始位姿，用于判断用户有没有拖
    old_obstacle_poses = {
        k: Pose.from_numpy(obstacle_frames[k].position, obstacle_frames[k].wxyz)
        for k in obstacle_frames.keys()
    }

    # ③ 建求解器
    ik_solver = InverseKinematics(config)
    # 交互模式下关掉 LM 初始化和提前退出：每帧都跑完整 LBFGS，结果更稳定
    ik_solver.config.use_lm_seed = False
    ik_solver.config.exit_early = False

    # ④ 起点：用默认关节角做 FK 得到末端位姿，作为第一个目标
    goal_state = ik_solver.default_joint_state.clone()
    kin_state = ik_solver.compute_kinematics(goal_state).clone()
    goal_tool_poses = kin_state.tool_poses.to_dict()

    # 只取主动关节（7 个）作为求解状态
    current_state = ik_solver.get_active_js(ik_solver.default_joint_state.clone())
    current_state = current_state.unsqueeze(0)

    # ⑤ 先解一次：完成预热，并确定初始机器人姿态
    ik_solver.solve_pose(
        goal_tool_poses=GoalToolPose.from_poses(
            goal_tool_poses,
            ordered_tool_frames=ik_solver.tool_frames,
            num_goalset=1,
        ),
        current_state=current_state.clone(),
        return_seeds=1,
    )

    # ⑥ 进入交互主循环：轮询 gizmo / 障碍是否有变化
    print(f"\nInteractive IK running at http://localhost:{port}")
    print("Drag the end-effector gizmo to solve IK in real time.")
    print("Press Ctrl+C to exit.\n")

    previous_target_poses = None
    pose_changed = False
    current_state = current_state.clone()

    # while True：每 ~1ms 检查一次用户操作
    while True:
        # 1) 读障碍物当前位姿；被拖动过就更新碰撞体
        obstacle_poses = {
            k: Pose.from_numpy(obstacle_frames[k].position, obstacle_frames[k].wxyz)
            for k in obstacle_frames.keys()
        }

        for k in obstacle_poses.keys():
            if obstacle_poses[k] != old_obstacle_poses[k]:
                ik_solver.scene_collision_checker.update_obstacle_pose(
                    k, obstacle_poses[k]
                )
                pose_changed = True
        old_obstacle_poses = {k: v.clone() for k, v in obstacle_poses.items()}

        # 2) 读用户拖动的目标位姿（控制帧 key 形如 target_panda_hand）
        target_poses = viser_viz.get_control_frame_pose()
        if previous_target_poses is None:
            previous_target_poses = copy.deepcopy(target_poses)
        else:
            for frame_name in target_poses.keys():
                if target_poses[frame_name] != previous_target_poses[frame_name]:
                    previous_target_poses = {
                        k: v.clone() for k, v in target_poses.items()
                    }
                    pose_changed = True
                    break

        # 3) 有变化才求解；current_state 作为热启动（从上一次解出发，机器人不会乱跳）
        if pose_changed:
            active_js = ik_solver.get_active_js(current_state)
            target_link_poses = {
                k.replace("target_", ""): v for k, v in target_poses.items()
            }
            # 请求求解；return_seeds=1 只返回最好的 1 个解
            result = ik_solver.solve_pose(
                goal_tool_poses=GoalToolPose.from_poses(
                    target_link_poses,
                    ordered_tool_frames=ik_solver.tool_frames,
                    num_goalset=1,
                ),
                current_state=active_js.squeeze(1).clone(),
                return_seeds=1,
            )
            # 成功才把解应用到机器人；失败就保持上一个姿态
            if result.success:
                pose_changed = False

                current_state = result.js_solution.clone()
                viser_viz.set_joint_state(
                    result.js_solution.squeeze(0).squeeze(0)
                )
        # 让出 CPU（每分钟轮询上千次）
        time.sleep(0.001)


# ---------------------------------------------------------------------------
# 5) 差分 IK（--differential）
#    与 4) 的区别：
#      - 只用 LM 求解器（不用 LBFGS）；加 速度/加速度 正则项，动作平滑
#      - 解出的关节角先进入 JointTargetServo 伺服，由伺服按 dt 限速执行
#    适合：遥操作、实时跟踪、不让机械臂在 IK 分支之间跳变
# ---------------------------------------------------------------------------
def differential_ik_example(robot_file="franka.yml", port=8080):
    """Launch an interactive Viser viewer using differential (LM-based) IK.

    Unlike the full IK pipeline that uses LBFGS optimization, differential IK
    uses only the Levenberg-Marquardt seed solver with velocity and acceleration
    regularization. This produces smooth, reactive motions that stay in the
    current homotopy class, which is particularly important for 6-DOF robots where
    the LBFGS can jump between isolated IK solution branches.

    The solver minimizes a weighted combination of:
    - Pose error (position + orientation tracking)
    - Velocity regularization (damping, prevents overshoot)
    - Acceleration regularization (smoothing, prevents jerky transitions)
    """

    viser_viz = ViserVisualizer(
        content_path=ContentPath(robot_config_file=robot_file),
        connect_ip="0.0.0.0",
        connect_port=port,
        add_control_frames=True,
        visualize_robot_spheres=False,
        add_robot_to_scene=True,
    )

    # ① 求解器配置：重点看几个正则权重与 dt
    config = InverseKinematicsCfg.create(
        robot=robot_file,
        optimizer_configs=["ik/lbfgs_ik.yml"],
        metrics_rollout="metrics_base.yml",
        transition_model="ik/transition_ik.yml",
        scene_model="collision_test.yml",
        use_cuda_graph=True,
        num_seeds=1,
        seed_solver_num_seeds=1,
        # 加速度/速度正则权重 + dt：越小越灵敏、越大越平滑
        acceleration_regularization_weight=100.0,
        velocity_regularization_weight=1.0,
        seed_velocity_weight=1.0,
        seed_acceleration_weight=1.0,
        optimization_dt=0.1,
        success_requires_convergence=False,
        seed_position_weight=1.0,
        seed_orientation_weight=0.1,

    )
    # 关掉提前退出：每帧都完整优化
    config.exit_early = False
    config.scene_collision_cfg.use_warp_collision = True
    scene_cfg = config.scene_collision_cfg.scene_model
    obstacle_frames = viser_viz.add_scene(scene_cfg, add_control_frames=True)
    old_obstacle_poses = {
        k: Pose.from_numpy(obstacle_frames[k].position, obstacle_frames[k].wxyz)
        for k in obstacle_frames.keys()
    }

    # ② 建求解器
    ik_solver = InverseKinematics(config)
    # ③ 一阶伺服：把「目标关节角」变成带速度/加速度限制的关节指令
    servo = JointTargetServo(
        joint_limits=ik_solver.kinematics.get_joint_limits(),
        servo_dt_s=config.optimization_dt,
    )

    goal_state = ik_solver.default_joint_state.clone()
    kin_state = ik_solver.compute_kinematics(goal_state).clone()
    goal_tool_poses = kin_state.tool_poses.to_dict()

    current_state = ik_solver.default_joint_state.clone()
    current_state = current_state.unsqueeze(0)
    # 伺服状态复位到当前关节状态（速度补 0）
    servo.reset(
        _as_servo_joint_state(
            ik_solver.get_active_js(current_state),
            require_velocity=True,
        )
    )

    # ④ 预热一次 IK
    ik_solver.solve_pose(
        goal_tool_poses=GoalToolPose.from_poses(
            goal_tool_poses,
            ordered_tool_frames=ik_solver.tool_frames,
            num_goalset=1,
        ),
        current_state=current_state,
        return_seeds=1,
    )

    # ⑤ 交互主循环
    print(f"\nDifferential IK running at http://localhost:{port}")
    print("Drag the end-effector gizmo to solve IK in real time.")
    print("Uses LM solver with velocity/acceleration regularization.")
    print("Press Ctrl+C to exit.\n")

    current_state = current_state.clone()

    # 每 ~1ms 轮询一次
    while True:
        obstacle_poses = {
            k: Pose.from_numpy(obstacle_frames[k].position, obstacle_frames[k].wxyz)
            for k in obstacle_frames.keys()
        }

        for k in obstacle_poses.keys():
            if obstacle_poses[k] != old_obstacle_poses[k]:
                ik_solver.scene_collision_checker.update_obstacle_pose(
                    k, obstacle_poses[k]
                )
        old_obstacle_poses = {k: v.clone() for k, v in obstacle_poses.items()}

        target_poses = viser_viz.get_control_frame_pose()
        active_js = ik_solver.get_active_js(current_state)
        target_link_poses = {
            k.replace("target_", ""): v for k, v in target_poses.items()
        }
        # 1) 读当前目标并求解（始终用当前状态热启动）
        result = ik_solver.solve_pose(
            goal_tool_poses=GoalToolPose.from_poses(
                target_link_poses,
                ordered_tool_frames=ik_solver.tool_frames,
                num_goalset=1,
            ),
            current_state=active_js.squeeze(1),
            return_seeds=1,
        )
        # 2) 成功时把解交给伺服
        if result.success.any():
            # 伺服目标 = IK 解
            servo.set_target(
                _as_servo_joint_state(ik_solver.get_active_js(result.js_solution))
            )
            # 按 servo_dt 走一步（限速），得到实际执行的关节指令
            command_state = servo.step(
                _as_servo_joint_state(
                    ik_solver.get_active_js(current_state),
                    require_velocity=True,
                )
            )
            # 把锁定关节（夹爪）补回，得到完整关节状态
            current_state = ik_solver.get_full_js(command_state)
            # 更新网页里的机器人
            viser_viz.set_joint_state(current_state.squeeze(0).squeeze(0))
        time.sleep(0.001)


# ---------------------------------------------------------------------------
# 6) 可达性热图（--reachability）
#    在一个可拖动的 2D 切片上做 100×100 次 IK：绿=可达、红=不可达
#    用途：工作空间分析、抓取候选位姿筛选、多臂覆盖
# ---------------------------------------------------------------------------
def reachability_example(robot_file="franka.yml", port=8080):
    """Launch an interactive reachability slice viewer in Viser.

    Displays a 2D reachability heatmap on a draggable slice plane, similar to
    the ESDF slice in the volumetric-mapping tutorial.  A transform-controls
    gizmo defines the plane; the solver evaluates ~10 000 IK queries on the
    plane's local XY grid (all at the default tool orientation) and renders the
    result as an image: green = reachable, red = unreachable.  A yellow
    wireframe square outlines the query region.  Drag the gizmo or adjust the
    extent slider to explore different workspace cross-sections.
    """
    import viser.transforms as vtf

    # 网格大小：n_per_axis² 个查询 + 1 个当前末端（多出来那个是给主工具帧的）
    BATCH_TARGET = 500
    n_per_axis = int(BATCH_TARGET ** 0.5)
    actual_batch = n_per_axis * n_per_axis
    total_batch = actual_batch + 1

    viser_viz = ViserVisualizer(
        content_path=ContentPath(robot_config_file=robot_file),
        connect_ip="0.0.0.0",
        connect_port=port,
        add_control_frames=False,
        visualize_robot_spheres=False,
        add_robot_to_scene=True,
    )
    server = viser_viz._server

    # 求解器配置：self_collision + 场景；max_batch_size 要盖住全部查询
    config = InverseKinematicsCfg.create(
        robot=robot_file,
        self_collision_check=True,
        scene_model="collision_test.yml",
        max_batch_size=total_batch,
    )
    scene_cfg = config.scene_collision_cfg.scene_model
    obstacle_frames = viser_viz.add_scene(scene_cfg, add_control_frames=True)

    # 生成求解器，并关掉提前退出（批量时不提前停止）
    ik = InverseKinematics(config)
    ik.exit_early = False
    all_target_links = ik.tool_frames
    primary_link = all_target_links[0]

    # 用默认位姿的末端位置作为切片中心
    kin_state = ik.compute_kinematics(ik.default_joint_state)
    tool_pose = kin_state.tool_poses[primary_link]
    center = tool_pose.position.squeeze().cpu().numpy()

    # 切片平面：一个可拖动的坐标系，它的局部 XY 平面就是查询网格
    slice_gizmo = server.scene.add_transform_controls(
        "/reachability_gizmo",
        scale=0.15,
        position=tuple(center.tolist()),
        wxyz=(1.0, 0.0, 0.0, 0.0),
    )

    # 每个工具帧一个 gizmo，可以固定/调整目标姿态
    tool_frame_gizmos = {}
    for link_name in all_target_links:
        link_pose = kin_state.tool_poses[link_name]
        link_pos = link_pose.position.squeeze().cpu().numpy()
        link_quat = link_pose.quaternion.squeeze().cpu().numpy()
        tool_frame_gizmos[link_name] = server.scene.add_transform_controls(
            f"/tool_frame_{link_name}",
            scale=0.10,
            position=tuple(link_pos.tolist()),
            wxyz=tuple(link_quat.tolist()),
        )

    # GUI 滑块：控制切片边长
    with server.gui.add_folder("Reachability"):
        grid_extent_slider = server.gui.add_slider(
            "Grid Extent (m)",
            min=0.1,
            max=2.0,
            step=0.05,
            initial_value=1.0,
        )

    old_obstacle_poses = {
        k: Pose.from_numpy(obstacle_frames[k].position, obstacle_frames[k].wxyz)
        for k in obstacle_frames.keys()
    }
    # 记录上次 gizmo / 滑块状态，用于判断是否需要重算
    prev_gizmo_pos = np.array(slice_gizmo.position, dtype=np.float32)
    prev_gizmo_wxyz = np.array(slice_gizmo.wxyz, dtype=np.float32)
    prev_tool_poses = {
        name: (
            np.array(g.position, dtype=np.float32),
            np.array(g.wxyz, dtype=np.float32),
        )
        for name, g in tool_frame_gizmos.items()
    }
    prev_extent = grid_extent_slider.value

    # 进入交互循环
    print(f"\nReachability viewer running at http://localhost:{port}")
    print(f"Slice: {n_per_axis}x{n_per_axis} = {actual_batch} IK queries per update")
    print("Drag the gizmo to move/rotate the slice plane.")
    print("Adjust the 'Grid Extent' slider to resize it.")
    print("Press Ctrl+C to exit.\n")

    needs_update = True
    # 每 20ms 检查一次 gizmo 或滑块是否变化
    while True:
        obstacle_poses = {
            k: Pose.from_numpy(obstacle_frames[k].position, obstacle_frames[k].wxyz)
            for k in obstacle_frames.keys()
        }
        for k in obstacle_poses.keys():
            if obstacle_poses[k] != old_obstacle_poses[k]:
                ik.scene_collision_checker.update_obstacle_pose(k, obstacle_poses[k])
                needs_update = True
        old_obstacle_poses = {k: v.clone() for k, v in obstacle_poses.items()}

        cur_pos = np.array(slice_gizmo.position, dtype=np.float32)
        cur_wxyz = np.array(slice_gizmo.wxyz, dtype=np.float32)
        cur_tool_poses = {
            name: (
                np.array(g.position, dtype=np.float32),
                np.array(g.wxyz, dtype=np.float32),
            )
            for name, g in tool_frame_gizmos.items()
        }
        cur_extent = grid_extent_slider.value
        if (
            not np.allclose(cur_pos, prev_gizmo_pos)
            or not np.allclose(cur_wxyz, prev_gizmo_wxyz)
            or cur_extent != prev_extent
            or any(
                not np.allclose(cur_tool_poses[n][0], prev_tool_poses[n][0])
                or not np.allclose(cur_tool_poses[n][1], prev_tool_poses[n][1])
                for n in all_target_links
            )
        ):
            needs_update = True
            prev_gizmo_pos = cur_pos
            prev_gizmo_wxyz = cur_wxyz
            prev_tool_poses = cur_tool_poses
            prev_extent = cur_extent

        if not needs_update:
            time.sleep(0.02)
            continue
        needs_update = False

        # 1) 有变化：构造切片局部坐标 → 世界坐标的变换矩阵
        extent = cur_extent
        half = extent / 2.0
        gizmo_pos = cur_pos
        rot = vtf.SO3(cur_wxyz).as_matrix().astype(np.float32)
        pose_matrix = np.eye(4, dtype=np.float32)
        pose_matrix[:3, :3] = rot
        pose_matrix[:3, 3] = gizmo_pos
        pose_t = torch.tensor(pose_matrix, device="cuda", dtype=torch.float32)

        # 2) 在切片局部 XY 上生成 n×n 网格点，变换到世界坐标
        lin = torch.linspace(
            -half, half, n_per_axis, device="cuda", dtype=torch.float32
        )
        uu, vv = torch.meshgrid(lin, lin, indexing="xy")
        local_pts = torch.stack(
            [
                uu.reshape(-1),
                vv.reshape(-1),
                torch.zeros(actual_batch, device="cuda", dtype=torch.float32),
                torch.ones(actual_batch, device="cuda", dtype=torch.float32),
            ],
            dim=-1,
        )
        grid_world_pts = (pose_t @ local_pts.T).T[:, :3]

        primary_pos_np, primary_quat_np = cur_tool_poses[primary_link]
        primary_quat = torch.tensor(
            primary_quat_np, device="cuda", dtype=torch.float32
        )
        primary_pos = torch.tensor(
            primary_pos_np, device="cuda", dtype=torch.float32
        ).unsqueeze(0)

        # 3) 把主工具帧的当前目标拼到网格点后面（一起批量求解）
        all_positions = torch.cat([grid_world_pts, primary_pos], dim=0)
        all_quaternions = primary_quat.unsqueeze(0).expand(
            total_batch, -1
        ).contiguous()

        goal_dict = {
            primary_link: Pose(
                position=all_positions, quaternion=all_quaternions
            ).clone(),
        }
        # 其它工具帧保持当前目标不变
        for link_name in all_target_links[1:]:
            lp, lq = cur_tool_poses[link_name]
            link_pos = torch.tensor(
                lp, device="cuda", dtype=torch.float32
            ).unsqueeze(0).expand(total_batch, -1).contiguous()
            link_quat = torch.tensor(
                lq, device="cuda", dtype=torch.float32
            ).unsqueeze(0).expand(total_batch, -1).contiguous()
            goal_dict[link_name] = Pose(
                position=link_pos, quaternion=link_quat,
            )

        # 4) 一次批量求解全部网格点
        result = ik.solve_pose(
            GoalToolPose.from_poses(
                goal_dict,
                ordered_tool_frames=all_target_links,
                num_goalset=1,
            ),
        )

        # 5) 取出 success：前 n² 个是网格，最后 1 个是主工具帧
        all_success = result.success.squeeze().cpu().numpy().astype(bool)
        grid_success = all_success[:actual_batch].reshape(n_per_axis, n_per_axis)
        gizmo_success = all_success[actual_batch]

        # 6) 着色：绿=可达，红=不可达（img 形状 [n, n, 3]）
        img = np.zeros((n_per_axis, n_per_axis, 3), dtype=np.uint8)
        img[grid_success] = [0, 200, 0]
        img[~grid_success] = [200, 0, 0]

        if gizmo_success:
            gizmo_js = result.js_solution[actual_batch]
            viser_viz.set_joint_state(gizmo_js.squeeze(0))

        # 7) 把热图贴到切片平面上
        server.scene.add_image(
            name="/reachability_gizmo/slice_image",
            image=img,
            render_width=extent,
            render_height=extent,
        )

        corners_local = np.array(
            [[-half, -half, 0], [half, -half, 0],
             [half, half, 0], [-half, half, 0]],
            dtype=np.float32,
        )
        corners_world = (rot @ corners_local.T).T + gizmo_pos
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        lines = np.array(
            [[corners_world[i], corners_world[j]] for i, j in edges],
            dtype=np.float32,
        )
        yellow = np.array([255, 255, 0], dtype=np.uint8)
        server.scene.add_line_segments(
            "/reachability_bounds",
            points=lines,
            colors=yellow,
            line_width=3.0,
        )

        # 8) 打印可达比例
        n_success = int(grid_success.sum())
        print(
            f"Reachability: {n_success}/{actual_batch} "
            f"({100 * n_success / actual_batch:.0f}%) | "
            f"Grid: {n_per_axis}x{n_per_axis} = {actual_batch} | "
            f"Extent: {extent:.2f} m"
        )


# 自测：断言三个基础模式都成功（CI 用）；失败时 assert 抛异常
def test():
    """Run IK examples as a self-test."""
    assert single_ik_example(), "Single IK failed"
    assert batched_ik_example(), "Batched IK failed"
    assert collision_free_ik_example(), "Collision-free IK failed"


# 命令行入口
def main():
    """Main entry point."""
    # 参数说明：
    #   --mode single|batch|collision_free|all  跑哪种非交互示例（默认 all）
    #   --test                                  自测（带断言，不弹网页）
    #   --visualize    交互式完整 IK（浏览器，gizmo 拖拽）
    #   --differential 差分 IK（平滑跟踪/遥操作用）
    #   --reachability 可达性热图（切片上 100x100 次 IK）
    #   --robot <yml>  机器人配置（默认 franka.yml）
    #   --port <n>     viser 端口（默认 8080）
    parser = argparse.ArgumentParser(
        description="Inverse Kinematics with cuRobo",
    )
    parser.add_argument(
        "--mode",
        choices=["single", "batch", "collision_free", "all"],
        default="all",
        help="Which IK example to run (default: all)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run as self-test with assertions",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Launch interactive Viser viewer with full IK (LM + LBFGS)",
    )
    parser.add_argument(
        "--differential",
        action="store_true",
        help="Launch interactive Viser viewer with differential IK (LM only, smooth reactive control)",
    )
    parser.add_argument(
        "--reachability",
        action="store_true",
        help="Launch interactive reachability map (3D grid colored by IK success)",
    )
    parser.add_argument(
        "--robot",
        type=str,
        default="franka.yml",
        help="Robot config file (default: franka.yml)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Viser server port (default: 8080)",
    )
    args = parser.parse_args()

    # --test：只跑自测，跑完退出
    if args.test:
        test()
        sys.exit(0)

    # 交互模式优先级：reachability > differential > visualize
    if args.reachability:
        reachability_example(robot_file=args.robot, port=args.port)
        return

    if args.differential:
        differential_ik_example(robot_file=args.robot, port=args.port)
        return

    if args.visualize:
        interactive_ik_example(robot_file=args.robot, port=args.port)
        return

    # 按 --mode 依次跑三个基础示例
    if args.mode in ("single", "all"):
        print("=== Single IK ===")
        single_ik_example()
        print()

    if args.mode in ("batch", "all"):
        print(f"=== Batched IK (100 poses) ===")
        batched_ik_example()
        print()

    if args.mode in ("collision_free", "all"):
        print("=== Collision-Free IK ===")
        collision_free_ik_example()


# 只有直接运行这个文件时才执行 main()；被 import 时不执行
if __name__ == "__main__":
    main()
