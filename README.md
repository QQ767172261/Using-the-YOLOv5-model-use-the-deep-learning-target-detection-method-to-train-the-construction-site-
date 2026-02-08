采用YOLOv5模型使用深度学习目标检测方法训练工地航拍工程车装备车辆数据集 识别航拍状态下的自卸车混凝土车挖掘机起重机等
@[toc]
如何训练自己的数据集——
工地工程车装备车辆数据集，无人机拍摄，从高空视角pai，标注为YOLO风格。数据集包含6700+条目，9大类别，涵盖挖掘机、塔吊、翻斗车等
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/eae176afd8784072ae2322ad3f19a55d.png)

使用深度学习目标检测方法训练工地工程车装备车辆数据集（标注为YOLO风格），采用YOLOv5模型，因为它具有良好的性能和易用性。

以下是详细的步骤和代码示例，包括配置数据集、加载预训练模型、训练模型、评估模型以及如何加载训练好的模型进行推理并显示结果。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2cb7bb67092244209fcbd5197f7605d7.png)
9个label。
0.叉车 1.打桩机 2.异物
3.起重机 4.自卸车 5.鸟骸
6.混凝土泵车 7.塔吊 8.挖掘机
### 1. 安装依赖

首先确保安装了必要的库：

```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6ea0ed4656ab4e17b8b16ab91f474c53.png)

### 2. 配置数据集

假设你的数据集目录结构如下：
```
dataset/
├── images/
│   ├── train/
│   │   ├── img1.jpg
│   │   └── ...
│   └── val/
│       ├── img1.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── img1.txt
    │   └── ...
    └── val/
        ├── img1.txt
        └── ...
```

同时，你需要创建一个 `data.yaml` 文件来描述你的数据集路径和类别信息：

```yaml
train: ./dataset/images/train/
val: ./dataset/images/val/

nc: 9  # number of classes
names: ['excavator', 'tower_crane', 'dump_truck', ...]  # class names
```

### 3. 加载预训练模型并开始训练

你可以从YOLOv5的官方仓库中选择一个预训练模型开始训练。下面是如何定义训练命令的例子：

```bash
python train.py --img 640 --batch 16 --epochs 50 --data data.yaml --weights yolov5s.pt --cache
```

这里我们选择了`yolov5s.pt`作为预训练权重，它代表YOLOv5的小型版本，适合快速实验和资源受限环境。你可以根据需要选择更大的模型如`yolov5m`, `yolov5l`, 或 `yolov5x`。

### 4. 评估模型

训练完成后，可以使用以下命令对验证集进行评估：

```bash
python val.py --weights runs/train/exp/weights/best.pt --data data.yaml --img 640 --task val
```

这将输出包括精确率、召回率和mAP在内的多个评估指标。

### 5. 加载训练好的模型进行推理

为了演示如何加载训练好的模型并对新图像进行推理，下面提供了一个Python脚本示例：

```python
import torch
from PIL import Image
import cv2
import matplotlib.pyplot as plt

# Load the model
model = torch.hub.load('ultralytics/yolov5', 'custom', path_or_model='runs/train/exp/weights/best.pt')

def detect_image(image_path):
    # Inference
    results = model(image_path)
    
    # Results
    df = results.pandas().xyxy[0]  # or .show(), .save(), .crop()
    
    # Read image with OpenCV
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Draw bounding boxes on the image
    for index, row in df.iterrows():
        xmin, ymin, xmax, ymax = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
        label = row['name']
        confidence = row['confidence']
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (255, 0, 0), 2)
        cv2.putText(img, f'{label} {confidence:.2f}', (xmin, ymin-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)
    
    # Display the result
    plt.figure(figsize=(12, 8))
    plt.imshow(img)
    plt.axis('off')
    plt.show()

# 使用函数
detect_image('path/to/your/image.jpg')
```

这段代码首先加载训练好的YOLOv5模型，然后定义了一个名为`detect_image`的函数用于读取图像、执行推理并在原图上绘制预测框，最后显示处理后的图像。

