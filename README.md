# YOLOv5 工业视觉实战｜从零搭建胶囊表面缺陷检测系统

**351 张实拍原图 · 五类标注 · 两阶段训练权重 · Windows 操作指南**

这套项目里，我用 YOLOv5 定位胶囊表面的裂纹、挤压、划痕和印字异常。从 LabelImg 画第一个框，到用两次训练得到的权重检测一批图片，每一步都可以在 Windows 的命令提示符里自己操作。

第一次跑，建议先拿 **IMG034** 试一下。能在黑色和橙色交界处看到裂纹框，再换成自己的模型跑测试图。这样遇到问题，就能分清是环境没装好，还是训练效果需要调整。

| 裂纹 · IMG034 | 印字异常 · IMG043 | 划痕 · IMG067 |
| :---: | :---: | :---: |
| ![裂纹定位](docs/images/IMG034.png) | ![印字异常定位](docs/images/IMG043.png) | ![划痕定位](docs/images/IMG067.png) |

这三张是 `exp14.pt` 在训练样例上的输出，置信度阈值为 0.25。用来对照环境和输出格式。想看模型面对其他图片的表现，请用下面的 326 张图。

**[从零开始装环境、标注和训练](docs/windows.md) · [12 秒标注演示](docs/images/labelimg.mp4) · [验证记录与常见问题](docs/results.md)**

## 先下载哪些文件

| 文件 | 用途 | 放在哪里 |
| --- | --- | --- |
| [项目源码](https://github.com/Alistair-Zhao/yolov5-capsule-defect-detection/archive/refs/heads/main.zip) | 含训练代码、25 张训练图、五类标签和原验证集 | 解压后找到有 `detect.py` 的那一层 |
| [exp14.pt](https://github.com/Alistair-Zhao/yolov5-capsule-defect-detection/releases/download/v1.0.0/exp14.pt) | 第二阶段权重，第一次试跑用它 | 与 `detect.py` 同级 |
| [Datasets-AM.zip](https://github.com/Alistair-Zhao/yolov5-capsule-defect-detection/releases/download/v1.0.0/Datasets-AM.zip) | 351 张原图，含 326 张未参与这组训练的图片 | 在项目目录解压到 `Datasets-AM` |
| [exp10.pt](https://github.com/Alistair-Zhao/yolov5-capsule-defect-detection/releases/download/v1.0.0/exp10.pt) | 第一阶段权重，用来比较前后两次输出 | 可选，放在同级目录 |

[所有附件](https://github.com/Alistair-Zhao/yolov5-capsule-defect-detection/releases/tag/v1.0.0) · [文件校验值](SHA256SUMS) · [351 张图片清单](reports/manifest.csv)

已有自己的 `best.pt` 和运行环境，只需下载测试包。解压后会看到 `test`、`train-overlap` 和 `manifest.csv`。我把训练用过的 25 张图单独分到了 `train-overlap`，方便对照。**日常测试指向 `Datasets-AM/test` 即可。**

## 跑一张，再跑一批

下面的命令都在 **CMD** 里执行。还没装 Python 和 PyTorch 的话，先按 [环境准备](docs/windows.md#1-准备环境) 装好。打开项目文件夹，在地址栏输入 `cmd` 回车，激活环境后执行。

```bat
python detect.py --weights exp14.pt --source data/images/train/IMG034.png --img 640 --conf-thres 0.25 --device cpu --name single --save-txt --save-conf
```

看到 `1 crack` 后，打开 `runs\detect\single\IMG034.png`。我这边的 CPU 结果约为 `crack 0.59`。接着用自己训练的模型替换权重。把你那份 `best.pt` 复制到项目根目录，或者把命令里的文件名改成实际路径。

```bat
python detect.py --weights best.pt --source Datasets-AM/test --img 640 --conf-thres 0.25 --device cpu --name my_test --save-txt --save-conf
```

没有自己的权重就先用 `exp14.pt`。装好 CUDA 版 PyTorch 并确认显卡可用后，把 `--device cpu` 改成 `--device 0`。等终端显示 `326/326`，去 `runs\detect\my_test` 翻图。如果同名目录已经存在，以终端最后一行 `Results saved to` 为准。

## 怎么判断跑通了

我在 RTX 4060 Laptop 上用相同的 326 张图片测了两次。输入尺寸 640，置信度阈值 0.25。

| 权重 | 完成图片数 | 至少画出一个框的图片 | 总框数 |
| --- | ---: | ---: | ---: |
| exp10.pt | 326 | 29 | 30 |
| exp14.pt | 326 | 35 | 37 |

可以在 [逐图输出表](reports/test326.csv) 里搜索 `IMG161.png`，对比两份权重的类别和置信度。**输出 326 张结果图说明检测流程跑完了。框的数量不能用来计算准确率，没框也不能当作合格。** 原图包没有人工真值标签。

## 想自己训练

1. 先看 [五类标注规则](docs/windows.md#2-用-labelimg-标注)，分清整粒胶囊和局部缺陷分别怎么画。
2. 用 `python tools/check_data.py` 检查图片、标签和类别顺序。原训练配置里 8 张验证图全部出现在训练集，保留这套划分是为了复现流程。
3. 按 [两阶段训练](docs/windows.md#4-按原参数训练) 运行 `train.py`。我保留了当时的 [200 轮记录](reports/exp10.csv) 和 [50 轮记录](reports/exp14.csv)，可以拿来对照损失和指标走势。
4. 用 [验证和排错说明](docs/results.md) 检查模型。要评估自己模型的实际效果，请重新划分数据并给独立测试图片做标注。

## 来源

我负责整理数据和训练配置、复核结果和编写这份操作说明。检测与训练基于 [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)，代码保留 [AGPL-3.0 许可](LICENSE)。数据、权重及源码改动见 [来源说明](NOTICE.md)。

Alistair-Zhao
