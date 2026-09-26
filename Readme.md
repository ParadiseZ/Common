# 一、环境配置

## 查看已提交内存大小（任务管理器➡️性能➡️内存）

* 小于48G(参考)时，调整虚拟内存，以达成物理内存+虚拟内存>=48G
* 调整步骤：设置➡️系统➡️系统信息（最下面）➡️高级系统设置➡️高级➡️性能 | 设置➡️高级➡️更改➡️选择设置虚拟内存的盘符➡️自定义大小，设置初始值和最大值➡️点击每个对话框的确定

## 下载X-AnyLabeling

https://github.com/CVHub520/X-AnyLabeling/releases

## 下载Python（版本不要太老）

按需[下载python](https://www.python.org/)：找到**Windows installer (64-bit)**，下载安装，记得记一下安装的路径

* 观察python、pip路径是否正确

  * 运行以下命令查看版本
  
    ```python
    python --version
    pip --version
    ```
  
    查看版本号和路径是否和预期一致
  
  * 不正确时配置环境变量（py3_12_7=后面的路径改为实际路径，保存到bat里运行）
  

```cmd
@echo off
setlocal

:: 指定要添加的路径
set "py3_12_7=Z:\Program\python\;Z:\Program\python\Scripts\"

:: 获取当前 PATH 环境变量
set "current_path=%PATH%"

:: 检查是否已经包含该路径
echo %current_path% | find /i "%py3_12_7%" >nul
if errorlevel 1 (
    :: 如果不包含，添加到 PATH 中
    setx /M PATH "%py3_12_7%;%current_path%"
    echo 路径已成功添加到环境变量。
) else (
    echo 该路径已经存在于环境变量中。
)

endlocal
pause
```

* 视网络情况设置镜像源：

  pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

* 安装python包

​	pip install ultralytics

* 卸载ultralytics 自带工具

​	pip uninstall torch torchvision

* 查看cuda版本
  nvidia-smi

* 安装和cuda版本一致的torch、torchvision。下面链接里的cu132指cuda13.2及以上版本
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

* 按需清理缓存
  pip cache purge

#  二、数据集增强

## 注意：在增强前使用tools/moveOtherImages.py，将没有标注的图像从val/images移动到val/part_img，否则会影响训练效果

* 用X-AnyLabeling，打开val/images目录，**导出**➡️YOYO HBB，选择数据集对应配置文件的txt文档➡️跳过空标签

**以下内容都在项目目录，cmd命令行里运行**

* 确认配置

  ```
  parser.add_argument("--num", type=int, default=10,
                        help="每张图片需要生成的增强份数")
  ```

  调整次数为合适的大小，一般8-15即可。

* 运行以下命令：

  python tools/trainDataAdd_json.py

* 检查datasets/train/labels文件夹下是否有文件

# 三、训练

**以下内容都在项目目录，cmd命令行里运行**

* 模型选择：推荐yolo26n用来文字检测，够用，yolo26s用来目标检测。如果你有更好的方案，欢迎交流。

* 确认配置：

  ```
  results = model.train(data=yaml_path, epochs=100, imgsz=800, 
                            resume=False ,device=0,batch = 0.9, amp = True,half = True, patience=10, 
                            rect = False, multi_scale=0.16,
                            fliplr=0.0         # 水平翻转关闭
                            )
  ```

  - **data**：数据集配置文件路径（YAML格式），包含训练集、验证集路径、类别数及类别名称等关键信息。
  - **epochs**：训练总轮数，此处设为100，即模型将遍历整个训练集100次。取决于数据集的大小
  - **imgsz**：输入图像尺寸，若需支持16:10或21:9等比例，建议设为较大值，且multi_scale设为合理值。
  - **resume**：是否恢复上次中断的训练，False表示从头开始训练。
  - **device**：训练使用的设备，0表示使用第一个GPU（若为CPU则填'cpu'，单引号也需要）。
  - **batch**：批量大小，设为0.4表示采用自动批处理策略（基于GPU内存动态调整，实际批大小约为总显存的40%）。
  - **amp**：是否启用自动混合精度训练，True可加速训练并减少显存占用。
  - **half**：是否以半精度（FP16）加载和存储模型权重及张量，True可进一步减少显存并提升推理速度。
  - **patience**：早停耐心值，设为10表示若验证集性能连续10个epoch未提升，则提前终止训练。
  - **rect**：是否启用矩形训练（将图像按长宽比填充为矩形而非正方形），False表示强制缩放到imgsz正方形。
  - **multi_scale**：多尺度训练策略，设为0.16表示每轮迭代时图像尺寸在基础尺寸的±16%范围内随机变化（即640~960像素），增强模型尺度鲁棒性。

* 运行以下命令进行训练：

​	python tools/train.py

# 四、查看模型训练效果

训练命令行的最后输出结果的最后一列，数值越低说明精度越低，可用以下步骤处理：

* 处理低精度的标签内容（val/images里标注文件是否有问题？）
* 查看数据增强内容有没有问题（用x-anylabeling查看train/image文件夹，看生成的标注是否有问题）

# 五、导出onnx模型

**以下内容都在项目目录，cmd命令行里运行**

* 安装以下包（注意ultralytics要求的版本）

```python
pip install onnx onnxruntime onnxslim
```

* 打开 tools/export_model.py文件，确认配置

  ```
  model = YOLO("D:\\Project\\YoloModel\\bh3_26062401\\best_txt.pt")
  model.export(format='onnx',half=True,imgsz=800,opset=20,nms=False)
  ```

  * 替换YOLO中的内容为实际模型路径。

  * 确认format参数值是否是onnx、imgsz内容是否和第三步里的输入图像尺寸，half=True以半精度（FP16）存储模型权重及张量
  * nms=False表示导出模型时不包含非极大值抑制（NMS）层
    * yolo26，设置为False时，需在程序模型配置的后处理里设置End-to-End；设为None时，需在程序模型配置的后处理里设置Legacy-NMS
    * 比26版本更低的模型请设置为None，需在程序模型配置的后处理里设置Legacy-NMS
  * 如果后续用 **CPU 或老款 GPU（如 GTX 10 系列以下）** 运行，**half=True**可能直接报错或不支持

* 运行以下命令：

​	python tools/export_model.py

#  六、继续训练

暂未研究，若使用上次训练后的模型上训练，可能导致精度下降，目前建议重新训练。
