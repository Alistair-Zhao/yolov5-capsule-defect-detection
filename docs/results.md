# 检测结果怎么看

[首页](../README.md) · [Windows 操作指南](windows.md) · [326 张图的逐图对照](../reports/test326.csv)

## 先确认环境

我在 Windows 上用两份已有的权重做了复核，没有重新训练。记录使用 Python 3.8.20、PyTorch 2.1.0+cu121、torchvision 0.16.0+cu121、RTX 4060 Laptop 8 GB。单张图片也用 CPU 跑过。

```bat
python detect.py --weights exp14.pt --source data/images/train/IMG034.png --img 640 --conf-thres 0.25 --device cpu --name single --save-txt --save-conf
type runs\detect\single\labels\IMG034.txt
```

| 输入 | 输出 |
| :---: | :---: |
| ![原图](../data/images/train/IMG034.png) | ![裂纹框](images/IMG034.png) |

我拿到的一行结果是 `1 0.5575 0.44 0.313 0.256 0.588868`。前五项和 YOLO 标注的格式一样，末尾是置信度。**不要直接把六列预测文件复制回五列训练标签。** 不同设备的小数末位可能有差别。

## 同一批图片换两份权重

```bat
python detect.py --weights exp10.pt --source Datasets-AM/test --img 640 --conf-thres 0.25 --device 0 --save-txt --save-conf --name test10
python detect.py --weights exp14.pt --source Datasets-AM/test --img 640 --conf-thres 0.25 --device 0 --save-txt --save-conf --name test14
```

两次分别输出到 `runs\detect\test10` 和 `runs\detect\test14`。我在 `IMG161.png` 上分别得到 `faulty_imprint 0.8216` 和 `faulty_imprint 0.7668`。可以把同一张原图和两个结果并排看。只想比较自己的模型，保持图片、尺寸和阈值不变，把 `--weights` 换成自己的权重，另起一个输出名。

| 输入 | exp10 有框的图片 | exp14 有框的图片 |
| --- | ---: | ---: |
| 25 张训练图 | 7 | 9 |
| 326 张测试图 | 29 | 35 |

有的图有多个框，有的图没有框。用 `--save-txt` 时，没有检测结果的图片通常不生成对应 TXT。先看终端有没有处理完 326 张，再看结果图。对没有人工标签的测试集，只能统计模型输出。这里 35 张有框，剩下 291 张都需要结合原图判断，不能推算出合格率。

## 为什么验证分数看起来高

```bat
python val.py --weights exp14.pt --data data/custom_data.yaml --img 640 --batch-size 8 --device 0 --workers 0 --half --name original_val
```

| 对象 | 人工框数 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 汇总 | 8 | 0.635 | 0.955 | 0.962 | 0.709 |
| good | 3 | 0.591 | 1.000 | 0.863 | 0.738 |
| crack | 1 | 0.518 | 1.000 | 0.995 | 0.697 |
| scratch | 3 | 1.000 | 0.818 | 0.995 | 0.607 |
| faulty_imprint | 1 | 0.430 | 1.000 | 0.995 | 0.796 |

Precision 看报出的框有多少是对的，Recall 看标出来的目标有多少被找到了。IoU 衡量预测框与人工框的重叠程度。mAP@0.5 在 IoU 取 0.5 时计算，最后一列对从 0.5 到 0.95 的多个阈值求平均。验证会统计一系列置信度阈值下的表现，和固定在 0.25 的展示结果口径不同。

**这 8 张验证图全部出现在训练集，而且没有 squeeze 样本。** 我把数值放在这里供复核代码和配置，不能拿 0.962 当作实际产线的识别准确率。

| 人工标注 | 验证时的预测 |
| :---: | :---: |
| ![人工标注](images/val-labels.jpg) | ![预测框](images/val-pred.jpg) |

[查看混淆矩阵](images/confusion.png) · [第一阶段逐轮记录](../reports/exp10.csv) · [第二阶段逐轮记录](../reports/exp14.csv)

## 常见问题

| 现象 | 先检查这里 |
| --- | --- |
| 找不到 `detect.py` | 在 CMD 输入 `dir detect.py`。打开解压后有源码的那一层目录。 |
| `No images or videos found` | 输入 `dir Datasets-AM\test`。解压多了一层目录时，修正 `--source`，指到直接放图片的文件夹。 |
| `No module named ...` | 用 `where python` 看第一条路径，激活项目环境后再用 `python -m pip install -r requirements.txt`。 |
| `torch.cuda.is_available()` 返回 False | 先用 `--device cpu` 跑单图。再看 `nvidia-smi` 是否能识别显卡、PyTorch 版本是否带 `+cu121`。 |
| `CUDA out of memory` | 先把 `--batch-size` 降到 4 或 2。Windows 加载进程异常时再加 `--workers 0`。 |
| 改了标注但结果没有变化 | 关闭程序，核对改的是哪一套数据。仅清理对应的 `data\labels\train.cache` 或 `val.cache`，再重新扫描。 |
| 新的结果找不到 | 重复使用同一个 `--name` 会自动追加编号。看终端的 `Results saved to`。 |
| 提示模型文件损坏 | 对照 [SHA256SUMS](../SHA256SUMS)，确认下到的是完整附件。两份权重各 93,900,748 字节。 |

### LabelImg 弹出 Qt platform plugin 错误

这是标注窗口没加载到 Qt 的平台插件。先关闭报错窗口，激活项目环境。下面的命令只改当前 CMD 窗口，路径按上文的 `.venv` 写。用 Conda 时，把第一行的 `%VIRTUAL_ENV%` 换成 `%CONDA_PREFIX%`。

```bat
set "QTROOT=%VIRTUAL_ENV%\Lib\site-packages\PyQt5\Qt5"
dir "%QTROOT%\plugins\platforms\qwindows.dll"
set "PATH=%QTROOT%\bin;%PATH%"
set "QT_PLUGIN_PATH=%QTROOT%\plugins"
set "QT_QPA_PLATFORM_PLUGIN_PATH=%QTROOT%\plugins\platforms"
python -m labelImg.labelImg private\images data\classes.txt private\labels
```

找不到 `qwindows.dll` 时，先在当前环境执行 `python -m pip install --force-reinstall -r requirements-labelimg.txt`。不要从其他软件目录里复制同名 DLL。

### 窗口能开，画框或滚轮缩放时退出

如果终端出现 `unexpected type 'float'`，我在 LabelImg 1.8.6 上这样处理。先查两个源码文件的位置，做一份备份，按报错位置查找对应调用。只改下面列出的参数，保留文件原来的缩进。

```bat
python -c "import libs.canvas, labelImg.labelImg; print(libs.canvas.__file__); print(labelImg.labelImg.__file__)"
```

在 `libs\canvas.py` 中，找到绘制矩形和两条辅助线的三处调用，分别改成下面三行。它们在各自原来的位置，别把三行粘在同一个条件里。

```python
p.drawRect(int(left_top.x()), int(left_top.y()), int(rect_width), int(rect_height))
p.drawLine(int(self.prev_point.x()), 0, int(self.prev_point.x()), self.pixmap.height())
p.drawLine(0, int(self.prev_point.y()), self.pixmap.width(), int(self.prev_point.y()))
```

在 `labelImg\labelImg.py` 中，找到对应的滚动条与缩放赋值，各自改成下面的写法。保存后重新打开 LabelImg。

```python
bar.setValue(int(bar.value() + bar.singleStep() * units))
self.zoom_widget.setValue(int(value))
h_bar.setValue(int(new_h_bar_value))
v_bar.setValue(int(new_v_bar_value))
```
