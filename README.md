# 基于脑机接口视觉解码的机械臂控制系统

> 项目代号：`NB-Robot`  
> 面向 RhinoPi X1（QCS8550）的多模态机械臂智能体：文本 / 语音 / EEG -> 感知 -> 位姿换算 -> 机械臂执行。

`NB-Robot` 是一个运行在犀牛派 X1 `QCS8550` 开发板上的多模态机械臂控制项目。系统支持文本指令、语音输入和 EEG `.npy` 脑电样本三类入口，并通过 ReAct Agent 调度本地工具，完成目标理解、视觉定位、抓取参考位姿计算和机械臂移动。

适用场景包括嵌入式智能体集成、脑机接口应用验证和机器人多模态交互原型。

## 系统总体架构

![NB-Robot 系统总体架构](fig/image.png)

系统采用分层设计：

1. 多模态输入层：接收文本、语音和 EEG 文件。
2. 输入预处理层：本地 ASR 将语音转文本，EEG 检索得到目标类别。
3. Agent 调度层：`AgentSession / ReAct Agent` 维护上下文、Todo 和 tool-calling 循环。
4. Tool 执行层：通过 `ToolRegistry` 调用 `todo`、`eeg_target_inference`、`vision_perception`、`arm_move` 等工具。
5. 后端能力层：执行 EEG 检索、YOLO26 视觉检测、坐标换算和 RoArm-M2-S 串口控制。

核心思想是把三类问题解耦：EEG 负责“用户想抓什么”，视觉负责“目标在哪里”，机械臂负责“如何移动过去”。

## 功能概览

- 多模态输入：文本、语音、EEG `.npy` 文件统一接入 Agent。
- 本地语音识别：使用 `aidvoice/asr` 编译出的 `test_asr` 完成端侧 ASR。
- EEG 语义检索：基于 EEG encoder 与图像特征匹配输出目标类别。
- 端侧视觉感知：基于 YOLO26 QNN 模型检测目标并估算像素中心。
- 机械臂控制：通过串口向 `RoArm-M2-S` 发送 JSON 位姿指令。
- Gradio UI：展示对话、日志、Todo、摄像头图像、检测图和 EEG 参考结果。
- CLI Agent：支持在终端中直接运行完整工具调用链路。

## 代码结构

```text
.
├── README.md
├── docs.md                         # 详细技术文档与复现说明
├── requirements.txt
├── aidvoice/
│   └── asr/                        # 本地 ASR C++ 示例与 Python 调用入口
├── fig/
│   └── image.png                   # 系统总体架构图
├── robot/
│   ├── gradio_app.py               # Gradio 图形界面
│   ├── reactAgent.py               # CLI Agent 与 tool-calling 循环
│   ├── Tools/                      # Todo / EEG / 视觉 / 机械臂工具层
│   ├── Utils/                      # ASR 封装与 test_asr 目标目录
│   ├── Package/
│   │   ├── arm_control.py          # 机械臂串口控制
│   │   ├── NB/                     # EEG 检索模型、脚本、样本和特征
│   │   └── yolo26/                 # YOLO26 QNN 模型与检测示例
│   └── artifacts/                  # 运行时产物，默认不提交
└── roarm.urdf
```

## 环境要求

- Linux，推荐 RhinoPi X1 / QCS8550
- Python `3.10.x`
- `python3-pip`
- `ffmpeg` / `ffprobe`
- `cmake`
- `build-essential`
- AidLite / QNN runtime（板端单独安装，不在 `requirements.txt` 中）
- 摄像头设备，例如 `/dev/video0`
- RoArm-M2-S 机械臂串口设备，例如 `/dev/ttyUSB0`

安装系统工具：

```bash
sudo apt update
sudo apt install -y python3 python3-pip ffmpeg cmake build-essential
```

安装 Python 依赖：

```bash
python3 --version
python3 -m pip install --user -r requirements.txt
```

## 快速开始

### 1. 构建本地 ASR

```bash
cmake -S aidvoice/asr -B aidvoice/asr/build
cmake --build aidvoice/asr/build -j
mkdir -p robot/Utils/bin
cp aidvoice/asr/build/test_asr robot/Utils/bin/test_asr
```

如果在开发板上测试实时录音，先切换音频路由：

```bash
audio-route-qcs8550 --os Linux
```

### 2. 配置环境变量

```bash
cp robot/.env.example robot/.env
```

重点检查以下配置：

```env
ANTHROPIC_BASE_URL=https://your-compatible-endpoint
MODEL_ID=your-model-id
ANTHROPIC_API_KEY=your-api-key

CAMERA_DEVICE=/dev/video0
YOLO_TARGET_MODEL=Package/yolo26/models/cutoff_yolo26n_qcs8550_w8a8.qnn236.ctx.bin
YOLO_POST_MODEL=Package/yolo26/models/post_process.onnx

ARM_SERIAL_PORT=/dev/ttyUSB0
ARM_SERIAL_BAUDRATE=115200
VISION_TARGET_Z_MM=100
```

### 3. 验证单模块

建议先跑单模块，再启动完整 Agent。

```bash
python3 aidvoice/asr/main.py
```

```bash
python3 robot/Package/NB/test.py
```

```bash
python3 robot/Package/yolo26/python/run_test.py \
  --target_model robot/Package/yolo26/models/cutoff_yolo26n_qcs8550_w8a8.qnn236.ctx.bin \
  --imgs robot/Package/yolo26/python/bus.jpg \
  --invoke_nums 1
```

### 4. 启动 Gradio 图形界面

```bash
cd robot
python3 gradio_app.py --host 0.0.0.0 --port 7860
```

浏览器访问：

```text
http://127.0.0.1:7860
```

界面支持文本输入、语音上传 / 录音和 EEG `.npy` 上传。EEG 示例可使用：

```text
robot/Package/NB/assets/eeg_samples/orange.npy
```

### 5. 启动命令行 Agent

```bash
cd robot
python3 reactAgent.py
```

示例指令：

```text
识别桌上的橙子，并把机械臂移动到目标上方
```

## 调试入口

- 摄像头异常：检查 `ls /dev/video*` 与 `.env` 中的 `CAMERA_DEVICE`。
- 串口异常：检查 `ls /dev/ttyUSB*` 与 `.env` 中的 `ARM_SERIAL_PORT`。
- 语音异常：确认 `ffmpeg`、`ffprobe` 和 `robot/Utils/bin/test_asr` 存在。
- EEG 异常：查看 `robot/artifacts/eeg/last_prediction.json`。
- 视觉异常：查看 `robot/artifacts/vision/captures/` 和 `robot/artifacts/vision/results/`。
- 机械臂异常：查看 `robot/artifacts/arm/arm_state.json`。

## 详细文档

完整算法说明、模块职责、环境配置、复现步骤、扩展方式和 FAQ 请阅读 [docs.md](docs.md)。
