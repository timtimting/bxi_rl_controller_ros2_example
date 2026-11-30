# BXI ELF3 双臂控制程序

本分支现名为 `dual_arms_14dof`，原名 `dual_arms` 暂时保留为远程兼容入口；新增部署使用新分支名。

本程序适用于 ELF3 双臂机型。每侧手臂包含 3 个肩关节、1 个肘关节和 3 个腕关节，共 14 个驱动关节。MuJoCo 仿真与实机共用同一套动作控制程序，支持姿态切换、鼓掌、悬挂摆臂及关节行程测试。

## 可用关节：仅双臂，共 14 个

`dual_arms_14dof` 分支的默认实机配置与双臂仿真模型均使用以下 14 个驱动关节，`l_`、`r_` 分别表示机器人自身的左侧、右侧。

| 部位 / 轴 | 左臂关节名 | 右臂关节名 | 数量 |
| --- | --- | --- | --- |
| 肩部 Y | `l_shoulder_y_joint` | `r_shoulder_y_joint` | 2 |
| 肩部 X | `l_shoulder_x_joint` | `r_shoulder_x_joint` | 2 |
| 肩部 Z | `l_shoulder_z_joint` | `r_shoulder_z_joint` | 2 |
| 肘部 Y | `l_elbow_y_joint` | `r_elbow_y_joint` | 2 |
| 腕部 X | `l_wrist_x_joint` | `r_wrist_x_joint` | 2 |
| 腕部 Y | `l_wrist_y_joint` | `r_wrist_y_joint` | 2 |
| 腕部 Z | `l_wrist_z_joint` | `r_wrist_z_joint` | 2 |
| 合计 | 左臂 7 个 | 右臂 7 个 | **14** |

实机最终电机禁用掩码为 `0x60007FFF`，启用从 0 开始的电机索引 15–28；这些索引是禁用掩码的位序，并非原始 CAN 电机 ID。腰部、双腿和头部均禁用。IMU、固定躯干和仿真自由基座不计入驱动关节数。共享的全身 29/31 关节命名表用于协议映射，不代表这些关节均可用。

双臂 URDF 位于 `resources/elf3_half/urdf/elf3_half.urdf`。同目录的 `meshes/` 保存躯干和双臂的 15 个原始外形网格，以及两个腕部专用碰撞网格。

## 部署

运行环境为 Ubuntu 22.04 和 ROS 2 Humble。实机需预装 BXI 软件包及与机型匹配的 `hardware_elf3` 驱动。

更新前停止双臂控制程序，将 `bxi_rl_controller_ros2_example.tar` 和 `update_bxi.sh` 放入板子的 `~/bxi_ws/` 目录，以普通用户执行以下命令。脚本会备份原项目、解包并编译。

```bash
cd ~/bxi_ws
bash update_bxi.sh
```

## 启动

**实机运行。** 确认双臂有可靠支撑、活动范围内无人且急停可用。在板子的 root 终端进入已编译的项目目录，执行以下命令。

```bash
source install/setup.bash
ros2 launch bxi_example_py_elf3 example_demo_hw.launch.py
```

启动程序内置双臂配置，电机禁用掩码为 `0x60007FFF`。控制器收到有效的 IMU 数据、核验掩码和 14 个关节的反馈后，执行两阶段复位并进入零力矩待机。

零力矩时，位置字段记录关节实测角度。当双臂所有电机的位置增益、速度增益、目标速度和前馈力矩均为零时，14 个关节的位置检查允许上下限相对零度各放宽 20%。例如左肘的零力矩容许范围约为 −66° 至 114°，主动运动的目标角范围仍为 −55° 至 95°。

**仿真运行。** 在已安装 BXI MuJoCo 软件包的电脑上，以普通用户进入已编译的项目目录，执行以下命令。

```bash
source install/setup.bash
ros2 launch bxi_example_py_elf3 example_demo.launch.py
```

## IMU 接收保护与时间戳

实机默认在连续 1 秒未收到有效 IMU 数据时锁存进入 IMU 保护状态；数据恢复不会自动解除。接收间隔、启动等待和诊断耗时使用单调时钟，NTP 调整系统时间不会直接改变这些间隔。ROS 消息头仍发送系统时间，时间戳倒退或年龄告警仅作诊断，不代替设备采样年龄或接收超时判断。

## 手柄与键盘

控制器与输入节点使用同一 ROS 通信域。若板上的 `ros_elf_launch.service` 已运行且已识别手柄，可直接使用手柄。手动启动输入节点时，在另一终端进入项目目录并执行 `source install/setup.bash`，再选择一种输入方式。同一通信域内只运行一个遥控节点。

| 输入设备 | 启动命令 |
| --- | --- |
| 手柄 | `ros2 launch remote_controller remote_controller.launch.py` |
| 键盘 | `ros2 launch remote_controller remote_controller_keyboard.launch.py` |

| 操作 | 手柄 | 键盘 | 适用状态 |
| --- | --- | --- | --- |
| 进入初始姿态 | RB + B | Shift + 1（!） | 零力矩、零位、鼓掌或测试中 |
| 进入零位模式 | RB + Y | — | 零力矩、初始姿态或测试中 |
| 鼓掌 | RT + B | 8 | 初始姿态或零位 |
| 暂停或继续鼓掌 | X | — | 鼓掌中 |
| 开始悬挂摆臂 | LB + B | 5 | 初始姿态到位后 |
| 停止摆臂并返回初始姿态 | X | — | 悬挂摆臂中 |
| 开始行程测试，再次按下受控回零 | LB + Y | — | 零位到位后或行程测试中 |
| 切换至零力矩 | RB + A | — | 初始姿态、零位、鼓掌或测试中 |

零力矩模式下双臂会失去主动支撑。首次实机运行前应核对电机接线和零位，并确认驱动在控制命令中断时的保护行为。摆臂和行程测试的进入条件及运动范围见[动作说明](src/bxi_example_py_elf3/mods/com.bxi.half_demo/README.zh-CN.md)。
