# 循环舞蹈

本功能增加两个状态，默认复用 `com.bxi.basic_actions/dance` 的水手舞模型和起始帧，不修改原单次舞蹈。先进入 `normal`，再使用以下按键。

| 功能 | 状态 | 手柄组合 | 遥控输出 |
| --- | --- | --- | --- |
| 定次循环跳舞，默认共5次 | `com.bxi.basic_actions/dance_five` | LB + LT + B | `btn_10=16` |
| 循环跳舞，默认不限次数 | `com.bxi.basic_actions/dance_forever` | LB + RT + B | `btn_10=20` |
| 取消循环，回到普通站立/行走 | `com.bxi.basic_actions/normal` | RB + X | `btn_1=1` |
| 暂停/继续本轮舞蹈 | 当前舞蹈状态 | X | `btn_9=1` |

## 修改参数

只需修改同一份 [`mod.yaml`](../src/bxi_example_py_elf3/mods/com.bxi.basic_actions/mod.yaml) 中两个状态各自的 `params`，不用修改 Python。下面是配置位置示例，修改现有段落即可，不要追加第二个 `states` 键：

```yaml
states:
  dance_five:
    params:
      repeat_count: 5
      interval_sec: 2.0
      return_blend_sec: 0.5
      start_frame: 100
  dance_forever:
    params:
      repeat_count: 0
      interval_sec: 2.0
      return_blend_sec: 0.5
      start_frame: 100
```

| 参数 | 含义 |
| --- | --- |
| `repeat_count` | 完整播放总次数，包含第一次。正整数表示有限次，`0` 表示无限循环。 |
| `interval_sec` | 每轮结束并真正进入 `normal` 后，保持零速度的秒数；不包含回站过渡时间。 |
| `return_blend_sec` | 每轮结束或按 RB + X 退出时，回到 `normal` 的过渡秒数。 |
| `start_frame` | 每轮从舞蹈参考的哪一帧开始，使用非负整数。 |

例如把第一个状态改为 `repeat_count: 3`、`interval_sec: 4.0`，就是共跳3次、轮次之间在 normal 保持零速度4秒。两个状态的次数和间隔可以分别设置；状态名和按键保持兼容，不根据参数自动改名，可在同一文件的 `manifest.label` 中调整显示名称。

参数在控制节点启动时读取，不会在运行中热更新。使用 `--symlink-install` 时，确认安装目录的 Mod 配置确实链接到这份源码；普通安装需要重新构建或更新安装副本，再重启控制节点。可用 `ros2 pkg prefix --share bxi_example_py_elf3` 查看实际加载的安装目录。

默认每轮舞蹈结束后，用0.5秒过渡切回真正的 `normal` 状态，再以零速度指令稳定2秒后续跳。稳定期间仍由原 normal 策略输出支撑动作，摇杆与导航速度不会使机器人移动。计时使用单调时钟，不受系统校时影响；这是一段定时站立过程，不是传感器判定的平衡验收。

有限次模式完成后回到 `normal`，不再自动进入舞蹈。无限模式持续重复，直到主动取消或进入其他状态。按 RB + X 在舞蹈、回站过渡、站立等待及再次入舞过渡期间均可取消，之后不会自动续跳。RB + A 零力矩、RB + B 初始姿态及原有保护也会取消循环。不要同时按住其他肩键或扳机，以免组合映射为其他功能。

原按键保持不变：LB + X 是单次水手舞，LB + B 是普通奔跑。新组合在原遥控器配置中已有预留输出，因此不需要更改自启动服务。

部署时只需更新控制包内的循环舞蹈 Mod 文件并重新构建，不需要修改自启动服务或遥控器输出映射。离线验证不代表已完成实机动作验证。
