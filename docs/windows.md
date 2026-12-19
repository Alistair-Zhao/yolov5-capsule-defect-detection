# Windows 从零操作指南

[回到首页](../README.md) · [下载权重和图片](https://github.com/Alistair-Zhao/yolov5-capsule-defect-detection/releases/tag/v1.0.0) · [遇到报错](results.md)

想直接看检测效果，做完第 1 步就可以回首页跑单张图片。想自己训练，先熟悉标注，再检查数据，最后做两阶段训练。

## 1. 准备环境

### 打开正确的目录

1. 在首页点 **Code → Download ZIP**，右键解压。打开里面有 `train.py`、`detect.py` 和 `data` 的文件夹。下文把这一层叫作项目目录。
2. 路径尽量简短，例如 `D:\capsule`。把 `exp14.pt` 放到这一层。右键解压 `Datasets-AM.zip`，确认能看到 `Datasets-AM\test\IMG001.png`，路径中只有一层 `Datasets-AM`。
3. 在资源管理器地址栏输入 `cmd` 并回车。逐行输入下面的命令，先核对文件。后面用的都是 Windows 命令提示符语法。

```bat
dir detect.py
dir exp14.pt
dir /b Datasets-AM\test\*.png | find /c /v ""
```

最后一行应为 `326`。只下载了源码，可以先跳过后两条。

### 建独立环境

我复核时用的是 Windows 64 位、Python 3.8.20、PyTorch 2.1.0、torchvision 0.16.0。保留这组版本是为了能读取现有的权重。用独立环境，限定在本地复现实验中，只加载来源可靠的模型。

电脑还没有 Python 3.8 的话，可以从 [Python 3.8.10 下载页](https://www.python.org/downloads/release/python-3810/) 选 Windows installer (64-bit)，安装时保留 Python Launcher 和 pip。已有 64 位 Python 3.8 的可以跳过安装。先查版本，再用它创建项目专用环境。

```bat
py -3.8 --version
py -3.8 -m venv .venv
.venv\Scripts\activate
where python
python -m pip install pip==24.3.1 setuptools==75.3.2 wheel==0.45.1
```

`where python` 第一条应指向项目的 `.venv\Scripts\python.exe`。以后重新打开 CMD，进入项目目录再运行 `.venv\Scripts\activate` 就行。用 Conda 的话，也可以直接执行 `conda create -n capsule38 python=3.8.20 pip` 和 `conda activate capsule38`，跳过创建和激活 `.venv` 的命令。

### 安装 PyTorch，下面两条选一条

有支持 CUDA 12.1 的 NVIDIA 显卡和驱动，先运行 `nvidia-smi` 确认能看到显卡名称，再装 GPU 版。

```bat
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
```

只用 CPU 试跑，选这一条。

```bat
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
```

接着安装仓库需要的库，并确认当前 Python 能看到它们。

```bat
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python train.py --help
```

看到 `No broken requirements found` 和训练参数列表就可以继续。最后一条只显示帮助。输出 CPU 时，把后文的 `--device 0` 改为 `--device cpu`，去掉 `--half`。CPU 跑单张图方便，训练大模型会比较慢。

### 核对文件

```bat
certutil -hashfile exp14.pt SHA256
certutil -hashfile Datasets-AM.zip SHA256
python tools/check_data.py Datasets-AM
```

前两条对照 [SHA256SUMS](../SHA256SUMS)，字母大小写不影响结果。第三条会顺带检查解压后的 351 张原图。如果只下载了源码，用 `python tools/check_data.py` 即可。

## 2. 用 LabelImg 标注

[看 12 秒演示](images/labelimg.mp4) · [五类顺序](../data/classes.txt)

我习惯先拿副本练手。下面这几条会安装标注工具、创建练习文件夹，再复制一张有裂纹的图片。原训练标签不会跟着改。

```bat
python -m pip install -r requirements-labelimg.txt
mkdir private\images
mkdir private\labels
copy data\images\train\IMG034.png private\images\
copy data\classes.txt private\labels\classes.txt
python -m labelImg.labelImg private\images data\classes.txt private\labels
```

1. 左边看保存格式。显示 PascalVOC 就点一下切成 **YOLO**。用 **Open Dir** 核对图片来源是 `private\images`，用 **Change Save Dir** 核对输出是 `private\labels`。
2. 按 **W**，从裂纹左上角拖到右下角。选 **crack**，点 **OK**，按 **Ctrl+S**。有多张图时，**D** 下一张，**A** 上一张。
3. 关掉窗口，运行下面两条命令。第一条看自己画的框，第二条看我保留的参考框。坐标稍有不同很正常。

```bat
type private\labels\IMG034.txt
type data\labels\train\IMG034.txt
```

参考标注为 `1 0.560000 0.434500 0.298000 0.293000`。第一个数字 1 对应裂纹。后面依次是中心横坐标、中心纵坐标、宽和高，都除以了原图对应方向的尺寸。换算成百分比，框中心在图宽 56%、图高 43.45% 处，宽占 29.8%，高占 29.3%。

| 编号 | 标签 | 我画框时看的位置 | 参考图 | 框数 |
| ---: | --- | --- | --- | ---: |
| 0 | good | 正常胶囊的完整外轮廓 | [IMG035](../data/images/train/IMG035.png) | 8 |
| 1 | crack | 壳体裂开或破损的局部 | [IMG034](../data/images/train/IMG034.png) | 4 |
| 2 | squeeze | 挤压变形区域 | [IMG030](../data/images/train/IMG030.png) | 2 |
| 3 | scratch | 表面划伤区域 | [IMG067](../data/images/train/IMG067.png) | 7 |
| 4 | faulty_imprint | 印字异常区域 | [IMG043](../data/images/train/IMG043.png) | 2 |

**正常胶囊也有类别。** `good` 需要框住整粒，空标签表示这张图没有标注目标。这里沿用了 IMG046、IMG047 两份空标签。想重新做数据，先人工确认这两张该不该作为背景。其他数据里如果 4 代表 `poke`、5 代表 `faulty_imprint`，先按类别名重新映射，不要把 4 直接当作印字异常。

## 3. 检查训练数据

```bat
type data\custom_data.yaml
python tools/check_data.py
```

`data/images/train/IMG034.png` 要对应 `data/labels/train/IMG034.txt`。YOLOv5 通过目录名 `images` 找到相邻的 `labels`，文件名相同，扩展名不同。`nc` 是类别数量，`names` 的顺序决定从 0 开始的编号。检查通过时能看到下列数量。

| 目录 | 图片 | 标注框 | 空标签 |
| --- | ---: | ---: | ---: |
| train | 25 | 23 | 2 |
| val | 8 | 8 | 0 |

这里会提示 `8/8` 重复。为了对照原训练记录，我保留了当时的验证划分。做自己的项目时，先按拍摄批次或胶囊编号分组，同一粒胶囊的相邻照片放在同一组。留出从未用于训练、调参的图片，单独标注并测试。修改数据后换一份 YAML，别覆盖这里的样例。

## 4. 按原参数训练

**从这里才开始真正训练。** 如果你已有自己的 `best.pt`，可以直接去第 5 步。建议先留出结果存储空间，笔记本接电，观察显存情况。

### 第一阶段，训练 200 轮

起点是 `yolov5l.pt`，最后一个字母是小写 L。可以从 [Ultralytics YOLOv5 发布页](https://github.com/ultralytics/yolov5/releases) 下载同名预训练权重，放到项目目录。原始起点的 SHA-256 为 `b62dc74c169f3705e33af2881dd8c7ce0e4b23775593dd798bb667d065873657`。同名文件有不同版本，哈希不同会影响复现。只想做第二阶段，可以直接用我提供的 `exp10.pt`。

```bat
python train.py --img 640 --batch-size 16 --epochs 200 --data data/custom_data.yaml --weights yolov5l.pt --name exp10
```

`--img` 设置输入尺寸，`--batch-size` 是每个批次的图片数，`--epochs` 是计划遍历训练集的轮数。`--data` 指定类别表和数据目录，`--weights` 是起始权重，`--name` 固定输出目录名。原训练采用 SGD 和 [这份超参数](../data/hyps/hyp.scratch-low.yaml)。

看到数据扫描有 25 张训练图、2 张背景图，再看轮数开始变化。等命令行重新允许输入，先检查 `runs\train\exp10\weights\best.pt` 有没有生成。`best.pt` 是按验证表现选出的权重，`last.pt` 保留最后一轮的模型。`results.csv` 每轮一行。

先拿第一阶段的结果做一次中间检查。

```bat
python detect.py --source data/images/train --weights runs/train/exp10/weights/best.pt --name exp15
explorer runs\detect\exp15
```

`exp15` 是这次检测的输出名。下一阶段要加载的是训练目录下的权重。若终端自动给目录加了数字，后面的路径也要跟着改。

### 第二阶段，接着微调 50 轮

```bat
python train.py --img 640 --batch-size 20 --epochs 50 --data data/custom_data.yaml --weights runs/train/exp10/weights/best.pt --device 0 --name exp14
```

这次从第一阶段的最佳模型开始一个新的训练任务。直接使用下载的权重时，把 `runs/train/exp10/weights/best.pt` 换成 `exp10.pt`。`--resume` 留给中断后恢复同一次训练的情况。显存不足可把批次调为 8、4 或 2，并加 `--workers 0`，记下改过的值，方便后面比较。

## 5. 验证并测试自己的模型

用刚得到的权重检查 8 张原验证图，再对 326 张图做批量检测。

```bat
python val.py --data data/custom_data.yaml --weights runs/train/exp14/weights/best.pt --img 640 --batch-size 8 --device 0 --half --workers 0 --name my_val
python detect.py --weights runs/train/exp14/weights/best.pt --source Datasets-AM/test --img 640 --conf-thres 0.25 --device 0 --save-txt --save-conf --name my_test
explorer runs\detect\my_test
```

`val.py` 要用人工标签和预测框做比较。`detect.py` 只需要图片。`--save-txt` 输出坐标，`--save-conf` 在每行末尾加上置信度。阈值 0.25 决定显示哪些框，降低它一般会显示更多框，也可能带来误报。最后看看 [如何对照结果](results.md)。
