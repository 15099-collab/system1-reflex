# 快系统 Fast System (System 1)

一条「屏幕视频流 + 光标位置 + 慢系统目标 → 策略网络 → 键鼠动作」的低延迟闭环。
复刻马斯克 Groktimus / Digital Optimus 的**快系统**思路：快系统不是大模型，
而是一个行为克隆策略网络，负责毫秒级反应；慢系统（大模型规划器）低频下目标。

*A low-latency behavior-cloning policy loop: screen frames + cursor position +
a slow-system goal vector → small CNN → keyboard/mouse actions.*

## 原理

- 输入：最近 3 帧屏幕画面（帧堆叠给时序）+ 光标位置 + 8 维目标向量
- 输出：鼠标位移 (dx, dy) + 每个按键的概率
- 训练：录你真人的操作，网络学「看到这画面 → 你会怎么动」
- 延迟：小 CNN + 低分辨率，目标 30 FPS 闭环，单帧推理几毫秒

## 快速开始

```bash
# 1. 安装（GPU 训练先装对应 CUDA 版 torch，再装其余依赖）
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 2. 改 config.py：SCREEN 改成你的窗口区域，KEYS 改成你的键位，
#    TARGET_WINDOW_TITLE 填游戏窗口标题（防切出去乱按键）

# 3. 测抓屏速度（应明显高于 30 FPS）
python capture.py

# 4. 采集数据：正常操作，F8 停止。建议 20~60 分钟、场景多样
python record.py --duration 1200

# 5. 训练
python train.py

# 6. 离线评估：先看指标
python evaluate.py

# 7. 演练：只打印预测，不动键鼠
python infer.py --dry-run

# 8. 真跑：F8 停止，F9 暂停
python infer.py
```

云端 GPU 限时训练（例如只有 10 分钟机时）：数据和代码提前备好，
服务器上只跑这一条，到时自动停、最优模型已保存：

```bash
python train.py --width 2.0 --time-budget-minutes 8
```

更低延迟推理可导出 ONNX：

```bash
python export_onnx.py ckpt/best.pt -o model.onnx
python infer.py model.onnx --onnx
```

## 接慢系统

慢系统把当前目标写进 `goal.json`，快系统每个 tick 读取：

```json
{"goal": [1, 0, 0, 0, 0, 0, 0, 0]}
```

每一维的含义由你约定（进攻/撤退/打野/回城……）。录制时用
`python record.py --goal 1,0,0,0,0,0,0,0` 给数据打同样的标签，
模型才能学会「目标不同、动作不同」。不接慢系统时目标恒为零，
退化为纯模仿。

## 目录

```
config.py       全局配置（区域/键位/尺度/安全开关）
capture.py      屏幕采集（mss + DPI 感知）
record.py       数据采集（时序对齐、后台落盘）
dataset.py      数据集（懒加载拼帧、按会话划分验证集）
model.py        策略网络（CNN + 辅助输入，可加宽）
train.py        训练（类别权重、限时模式、配置快照）
evaluate.py     离线评估（鼠标误差、按键 F1）
infer.py        实时推理（演练模式、F8/F9、前台窗口检查）
act.py          键鼠控制（状态记账、位移钳制）
goal.py         慢系统目标向量接口
checkpoint.py   模型保存/加载与配置兼容校验
export_onnx.py  ONNX 导出与校验
tests/          冒烟测试（合成数据，不需要真录）
```

## 训练质量要点

1. **数据决定上限**：覆盖走位/攻击/闪避/技能，场景要多样；垃圾数据训不出好模型。
2. **配置别乱改**：录制、训练、推理的 `SCREEN` / `FRAME_*` / `KEYS` 必须一致，
   checkpoint 里存了配置快照，对不上会直接报错。
3. **行为克隆会漂移**：闭环跑偏后画面进入没见过的状态，误差累积。
   进阶解法是 DAgger（模型跑、你纠正、回灌再训）。
4. **先演练再真跑**：`evaluate.py` 看离线指标，`infer.py --dry-run` 看实时预测，
   都正常了才让它接管键鼠。

## 安全与合规

- 只用于你自己的电脑、你有权自动化的环境：单机游戏、自己的程序、无障碍辅助、研究。
- 带反作弊的在线游戏使用模拟键鼠可能封号，本项目不提供任何绕过反作弊的手段。
- `record.py` 是全局键鼠监听 + 屏幕录制，录制期间输入的密码、聊天都会进数据文件。
  录之前关掉无关窗口，数据文件不要外传、不要提交到 Git（`.gitignore` 已排除）。

## License

MIT
