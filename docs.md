# 基于脑机接口视觉解码的机械臂控制系统技术文档

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 项目名称 | 基于脑机接口视觉解码的机械臂控制系统 |
| 项目代号 | `NB-Robot` |
| 文档类型 | 技术文档 / 复现教程 / 调试手册 |
| 推荐 Python | `3.10.x` |
| 目标平台 | 犀牛派 X1 / RhinoPi X1 `QCS8550` |
| 主要硬件 | RhinoPi X1、RoArm-M2-S 机械臂、摄像头 |

本文档面向需要理解、部署、调试或扩展本项目的开发者。README 负责快速介绍与上手；本文档展开说明系统架构、核心算法、配置项、复现步骤和常见问题。

## 2. 项目定位

`NB-Robot` 不是单纯的聊天机器人，而是一个能把“用户意图”转化为“机械臂动作”的多模态智能体系统。系统支持三类输入：

- 文本指令：直接进入 Agent。
- 语音输入：先经过本地 ASR 转写，再进入 Agent。
- EEG `.npy` 脑电样本：先经过 EEG-to-Image 检索得到目标类别，再进入视觉和机械臂链路。

完整任务链路为：

1. 理解用户目标。
2. 识别或推断目标类别。
3. 在摄像头画面中定位目标。
4. 将目标像素位置换算为机械臂参考位姿。
5. 通过串口驱动机械臂移动到目标上方。

系统的关键解耦思路是：EEG 负责“想抓什么”，视觉负责“目标在哪里”，机械臂负责“如何移动过去”。

## 3. 总体架构

系统架构图见 README 中的 `fig/image.png`。整体分为五层：

### 3.1 多模态输入层

输入来源包括自然语言文本、音频文件 / 实时语音、EEG `.npy` 离线脑电样本。Gradio UI 与 CLI 都会把输入统一交给后续处理链路。

### 3.2 输入预处理与意图获取层

- 语音输入调用 `robot/Utils/asr.py`，使用 `ffprobe` 检查音频，必要时用 `ffmpeg` 规范化，再调用 `test_asr` 得到转写文本。
- EEG 输入调用 `eeg_target_inference`，通过 EEG encoder 与图像特征匹配，输出 `category_name`、`topk` 和 `vision_target_label`。

### 3.3 Agent 调度与推理层

核心文件为 `robot/reactAgent.py`。`AgentSession` 维护系统提示、对话历史、Todo 状态和工具注册表。模型根据上下文决定是否发起 tool call；如果调用工具，工具结果会以 `tool_result` 形式回填到历史中，继续推动下一轮推理。

### 3.4 Tool 调用与执行层

工具由 `robot/Tools/registry.py` 中的 `ToolRegistry` 统一注册和派发。默认工具包括：

| 工具 | 作用 |
| --- | --- |
| `todo` | 拆解任务、更新状态、辅助 UI 可视化 |
| `eeg_target_inference` | 根据 EEG 样本推断目标类别 |
| `vision_perception` | 摄像头抓拍、YOLO26 检测、目标位姿估算 |
| `arm_initialize` | 将机械臂移动到初始绝对位姿 |
| `arm_move` | 发送绝对位姿移动指令 |
| `arm_offset_move` | 基于当前位姿执行相对移动 |

### 3.5 后端能力与物理执行层

后端能力包括 EEG 检索引擎、YOLO26 QNN 视觉感知模块和 RoArm-M2-S 串口控制模块。运行时结果会保存到 `robot/artifacts/`，用于调试和复盘。

## 4. 代码结构

```text
.
├── README.md
├── docs.md
├── requirements.txt
├── roarm.urdf
├── fig/
│   └── image.png
├── aidvoice/
│   └── asr/
│       ├── CMakeLists.txt
│       ├── asr.cpp
│       ├── main.py
│       └── test_asr.cpp
└── robot/
    ├── .env.example
    ├── gradio_app.py
    ├── reactAgent.py
    ├── Tools/
    ├── Utils/
    ├── Package/
    └── artifacts/
```

### 4.1 主程序目录 `robot/`

| 路径 | 职责 |
| --- | --- |
| `robot/gradio_app.py` | 图形界面，处理文本、音频、EEG 上传和运行日志展示 |
| `robot/reactAgent.py` | CLI Agent、LLM tool-calling 循环、Todo 状态管理 |
| `robot/Tools/` | Agent 可调用工具的定义、注册和执行 |
| `robot/Utils/asr.py` | 音频格式检查、转码、本地 ASR 二进制调用 |
| `robot/Package/` | 底层模型推理、串口控制和资源文件 |
| `robot/artifacts/` | 运行时产物，包含抓拍图、检测图、EEG 结果和机械臂状态 |

### 4.2 工具层 `robot/Tools/`

| 文件 | 职责 |
| --- | --- |
| `__init__.py` | 构建默认工具注册表 |
| `registry.py` | 定义 `ToolDefinition`、`ToolRegistry`、`ToolExecutionContext` |
| `builtin_tools.py` | 提供 `todo` 工具 |
| `eeg_tool.py` | 封装 EEG 检索为 Agent 工具 |
| `vision_tool.py` | 摄像头抓拍、YOLO 检测、像素到位姿换算 |
| `arm_tool.py` | 机械臂初始化、绝对移动、相对移动和状态记录 |

### 4.3 底层资源 `robot/Package/`

| 路径 | 职责 |
| --- | --- |
| `arm_control.py` | RoArm-M2-S 串口 JSON 指令发送 |
| `NB/` | EEG 检索模型、ONNX / QNN 推理脚本、样本和图像特征 |
| `yolo26/` | YOLO26 QNN 模型、ONNX 后处理模型和检测测试脚本 |
| `env_config.py` | 部分底层模块的环境配置读取 |

## 5. 核心算法与模块说明

### 5.1 Agent 调度算法

`AgentSession` 是系统的调度核心。每次用户输入后，它会：

1. 将用户消息追加到历史。
2. 将系统提示、历史消息和工具 schema 发送给模型。
3. 解析模型返回的文本块或 `tool_use` 块。
4. 对 `tool_use` 调用本地 `ToolRegistry.execute()`。
5. 将工具结果回填为 `tool_result`。
6. 重复推理，直到模型输出最终自然语言结果。

`TodoManager` 用于显式维护任务列表，帮助长链路任务在 UI 和 CLI 中展示“待执行 / 执行中 / 已完成”的状态。

### 5.2 本地 ASR 链路

核心文件：

- `robot/Utils/asr.py`
- `aidvoice/asr/main.py`
- `aidvoice/asr/asr.cpp`

处理流程：

1. 用 `ffprobe` 检查音频编码、采样率和声道数。
2. 如果不是 `16kHz / 单声道 / pcm_s16le`，用 `ffmpeg` 转换。
3. 调用 `robot/Utils/bin/test_asr`。
4. 从输出中提取 `[[ASR_RESULT_BEGIN]]` 与 `[[ASR_RESULT_END]]` 之间的文本。
5. 将转写结果送入 Agent。

在 QCS8550 开发板上测试实时录音前，可先执行：

```bash
audio-route-qcs8550 --os Linux
```

### 5.3 EEG 语义检索链路

核心文件：

- `robot/Tools/eeg_tool.py`
- `robot/Package/NB/scripts/infer_qnn.py`
- `robot/Package/NB/scripts/infer_onnx.py`

EEG 模块实现的是 EEG-to-Image Retrieval：

1. 读取 EEG `.npy` 样本。
2. 使用 EEG encoder 得到脑电特征。
3. 与图像侧预提取特征计算相似度。
4. 返回 Top-K 候选类别、最高分类别和映射后的 `vision_target_label`。
5. 将类别交给视觉模块继续定位真实目标。

当前仓库保留的 EEG 示例类别包括：

```text
banana, baseball_bat, bench, boat, cat,
elephant, fork, orange, skateboard, spoon
```

参考算法来自论文《Subject-Aware Multi-Granularity Alignment for Zero-Shot EEG-to-Image Retrieval》，相关开源项目为 <https://github.com/LinJiang8/SAMGA>。

### 5.4 视觉感知与坐标换算

核心文件：

- `robot/Tools/vision_tool.py`
- `robot/Package/yolo26/python/run_test.py`

视觉模块流程：

1. 打开摄像头并抓拍图像。
2. 调用 YOLO26 QNN backbone。
3. 使用 ONNX postprocess 输出检测框、类别和置信度。
4. 选择目标检测框并计算像素中心点。
5. 基于相机 FOV、内参或固定外参估算机械臂坐标。
6. 生成 `recommended_arm_command`。

当前坐标换算适合 Demo：它依赖固定抓取平面和近似标定参数。正式部署时建议重新标定相机内参、相机到机械臂基座外参和目标工作平面高度。

### 5.5 机械臂控制

核心文件：

- `robot/Tools/arm_tool.py`
- `robot/Package/arm_control.py`

机械臂通过串口接收 JSON 指令。系统会记录当前位姿、最后一次指令和动作历史到：

```text
robot/artifacts/arm/arm_state.json
```

机械臂基坐标系约定：

- `+X` 向前
- `+Y` 向左
- `+Z` 向上

因此，相对移动时：

- 向左移动：增加 `y`
- 向右移动：减小 `y`
- 向上移动：增加 `z`
- 向下移动：减小 `z`

## 6. NB 数据资源说明

`robot/Package/NB/assets/` 包含三类资源：

| 路径 | 内容 |
| --- | --- |
| `eeg_samples/` | EEG `.npy` 样本，文件名对应类别 |
| `test_images/` | 与 EEG 类别对应的参考图像 |
| `image_features/` | 预提取的图像特征，用于加速检索 |

三类资源的关系是：`eeg_samples` 提供脑电输入，`image_features` 提供参考图像特征，`test_images` 用于展示或核对类别样本。

示例 EEG 输入：

```text
robot/Package/NB/assets/eeg_samples/orange.npy
```

## 7. 环境搭建

### 7.1 系统依赖

```bash
sudo apt update
sudo apt install -y python3 python3-pip ffmpeg cmake build-essential
```

### 7.2 Python 依赖

项目推荐使用系统 Python 3.10：

```bash
python3 --version
python3 -m pip install --user -r requirements.txt
```

`requirements.txt` 只包含项目直接依赖。AidLite / QNN runtime 属于板端运行环境，需要按设备镜像或厂商说明单独部署。

### 7.3 构建 ASR 二进制

```bash
cmake -S aidvoice/asr -B aidvoice/asr/build
cmake --build aidvoice/asr/build -j
mkdir -p robot/Utils/bin
cp aidvoice/asr/build/test_asr robot/Utils/bin/test_asr
```

构建结果：

```text
robot/Utils/bin/test_asr
```

### 7.4 环境变量

复制模板：

```bash
cp robot/.env.example robot/.env
```

关键配置：

| 变量 | 说明 |
| --- | --- |
| `ANTHROPIC_BASE_URL` | Anthropic 兼容接口地址，可为空或指向网关 |
| `ANTHROPIC_API_KEY` | 模型服务 API Key |
| `MODEL_ID` | Agent 使用的模型 ID |
| `CAMERA_DEVICE` | 摄像头设备路径，如 `/dev/video0` |
| `CAMERA_BACKEND` | OpenCV 摄像头后端，如 `V4L2` |
| `YOLO_TARGET_MODEL` | YOLO26 QNN 主模型路径 |
| `YOLO_POST_MODEL` | YOLO 后处理 ONNX 模型路径 |
| `ARM_SERIAL_PORT` | 机械臂串口，如 `/dev/ttyUSB0` |
| `ARM_SERIAL_BAUDRATE` | 串口波特率，默认 `115200` |
| `VISION_TARGET_Z_MM` | 抓取平面默认高度 |

## 8. 复现与验证流程

建议按“环境检查 -> 单模块验证 -> 完整链路”的顺序执行。

### 8.1 检查 Python 与依赖

```bash
python3 --version
python3 -m pip show anthropic gradio numpy onnxruntime opencv-python pyserial python-dotenv
```

### 8.2 语法检查

```bash
python3 -m py_compile \
  robot/*.py \
  robot/Tools/*.py \
  robot/Utils/*.py \
  robot/Package/*.py \
  robot/Package/NB/*.py \
  robot/Package/NB/scripts/*.py \
  robot/Package/yolo26/python/*.py \
  aidvoice/asr/main.py
```

### 8.3 验证 ASR

```bash
python3 aidvoice/asr/main.py
```

期望结果：程序能调用本地 ASR，并输出转写文本。

### 8.4 验证 EEG 推理

```bash
python3 robot/Package/NB/test.py
```

期望结果：ONNX / QNN 路径能正常运行，并输出 Top-K 结果。

### 8.5 验证 YOLO26 检测

```bash
python3 robot/Package/yolo26/python/run_test.py \
  --target_model robot/Package/yolo26/models/cutoff_yolo26n_qcs8550_w8a8.qnn236.ctx.bin \
  --imgs robot/Package/yolo26/python/bus.jpg \
  --invoke_nums 1
```

期望结果：模型加载成功，输出检测数量，并生成检测结果图。

### 8.6 验证机械臂串口

```bash
ls /dev/ttyUSB*
cd robot
python3 Package/arm_control.py --x 235 --y 0 --z 234 --t 3.14
```

期望结果：串口能打开，机械臂能接收位姿指令。

### 8.7 启动 CLI Agent

```bash
cd robot
python3 reactAgent.py
```

可输入：

```text
识别桌上的橙子，并把机械臂移动到目标上方
```

### 8.8 启动 Gradio UI

```bash
cd robot
python3 gradio_app.py --host 0.0.0.0 --port 7860
```

访问：

```text
http://127.0.0.1:7860
```

Gradio 支持文本、语音和 EEG 文件输入，并展示 Todo、工具日志、抓拍图、检测图和 EEG 参考图。

## 9. 运行产物

运行过程中会自动生成以下产物：

| 路径 | 内容 |
| --- | --- |
| `robot/artifacts/vision/captures/` | 摄像头原始抓拍 |
| `robot/artifacts/vision/results/` | 绘制检测框后的图像 |
| `robot/artifacts/eeg/last_prediction.json` | 最近一次 EEG 推理结果 |
| `robot/artifacts/arm/arm_state.json` | 机械臂当前位姿和动作历史 |
| `robot/Package/yolo26/python/detected_results.jpg` | YOLO 单模块测试输出 |

这些文件属于运行时产物，不应提交到版本库。

## 10. 调试指南

### 10.1 总体原则

- 先跑单模块，再跑完整 Agent。
- 先检查 `.env`，再排查代码。
- 先确认设备节点存在，再排查模型或算法。
- 先看 `robot/artifacts/` 中的中间产物，再判断下一步。

### 10.2 ASR 问题

- 确认 `ffmpeg` 和 `ffprobe` 可执行。
- 确认 `robot/Utils/bin/test_asr` 存在。
- 在开发板上录音前执行 `audio-route-qcs8550 --os Linux`。
- 如果转写为空，优先检查输出中是否包含 `[[ASR_RESULT_BEGIN]]` 标记。

### 10.3 EEG 问题

- 先执行 `python3 robot/Package/NB/test.py`。
- 查看 `robot/artifacts/eeg/last_prediction.json`。
- 重点检查 `category_name`、`vision_target_label`、`score` 和 `topk`。
- 如果 EEG 能输出类别但机械臂不动，问题通常在视觉或串口链路。

### 10.4 视觉问题

- 检查 `ls /dev/video*`。
- 检查 `.env` 中的 `CAMERA_DEVICE`。
- 查看 `robot/artifacts/vision/captures/` 是否生成新图。
- 查看 `robot/artifacts/vision/results/` 是否生成检测图。
- 若有抓图但没有检测框，优先检查模型路径、标签映射和 QNN runtime。

### 10.5 机械臂问题

- 检查 `ls /dev/ttyUSB*`。
- 确认 `.env` 中的 `ARM_SERIAL_PORT` 与真实串口一致。
- 确认机械臂已上电并允许串口控制。
- 单独运行 `python3 Package/arm_control.py ...` 验证底层发送。
- 查看 `robot/artifacts/arm/arm_state.json` 中最近一次指令。

### 10.6 Agent 问题

- 启动时报错：优先检查 `robot/.env` 中的 `MODEL_ID`、`ANTHROPIC_API_KEY` 和 `ANTHROPIC_BASE_URL`。
- 模型不调用工具：检查用户输入是否明确包含目标和动作意图。
- 工具调用失败：查看 Gradio 日志区或 CLI 的工具输出。
- 多步任务混乱：先让 Agent 调用 `todo` 拆解任务，再执行视觉或机械臂工具。

## 11. 扩展开发

### 11.1 新增 Agent 工具

新增工具建议遵循现有模式：

1. 在 `robot/Tools/` 下新增或修改 `*_tool.py`。
2. 定义工具 handler，参数保持 JSON 可序列化。
3. 使用 `ToolDefinition` 声明 `name`、`description` 和 `input_schema`。
4. 在对应 `register_*_tool()` 中注册工具。
5. 在 `robot/Tools/__init__.py` 的 `build_default_tool_registry()` 中加入注册函数。

工具输出应尽量返回结构化 JSON 字符串，便于模型继续推理，也便于 UI 展示。

### 11.2 新增 EEG 类别

需要同步准备：

- `robot/Package/NB/assets/eeg_samples/<class>.npy`
- `robot/Package/NB/assets/test_images/<class_dir>/`
- 对应的图像预提取特征
- EEG 类别到视觉标签的映射关系

新增后先运行 `python3 robot/Package/NB/test.py`，再接入 Agent。

### 11.3 调整视觉和机械臂标定

若更换摄像头、支架或机械臂安装位置，应重新确认：

- 相机内参或 FOV
- 相机到机械臂基座的外参
- `VISION_TARGET_Z_MM`
- `CAMERA_BASE_X_M`、`CAMERA_BASE_Y_M`、`CAMERA_BASE_Z_M`
- 工作平面高度和机械臂安全边界

## 12. 已知限制

- EEG 输入目前使用离线 `.npy` 样本，不是实时脑电采集链路。
- 视觉坐标换算采用 Demo 级近似标定，正式抓取前需要更严格标定。
- YOLO26 QNN 与 AidLite / QNN runtime 依赖目标板端环境。
- 机械臂真实动作依赖串口权限、供电状态和机械结构安全边界。
- Agent 对话链路依赖外部或兼容模型服务。

## 13. 本地检查记录

基于项目既有检查记录，以下命令曾用于验证主要链路：

```bash
python3 -m py_compile robot/*.py robot/Tools/*.py robot/Utils/*.py
python3 aidvoice/asr/main.py
python3 robot/Package/NB/test.py
python3 robot/Package/yolo26/python/run_test.py \
  --target_model robot/Package/yolo26/models/cutoff_yolo26n_qcs8550_w8a8.qnn236.ctx.bin \
  --imgs robot/Package/yolo26/python/bus.jpg \
  --invoke_nums 1
```

完整验证仍需要目标开发板、摄像头、机械臂串口、AidLite / QNN runtime 和模型服务环境同时可用。
