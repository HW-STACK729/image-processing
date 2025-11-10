import cv2
import numpy as np
import matplotlib.pyplot as plt

# 中文显示配置
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams['axes.unicode_minus'] = False

def show_img(title, img, is_bgr=True):
    """显示图像（自动转换BGR为RGB用于matplotlib显示）"""
    plt.figure(figsize=(6, 6))
    if is_bgr:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.show()
def fast_demo(img_path):
    # 1. 读取图像（灰度图）
    img = cv2.imread('1.png', 0)
    img = cv2.resize(img, (400, 400))
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)  # 转为彩色用于绘制角点
    
    # 2. FAST角点检测（参数配置）
    fast = cv2.FastFeatureDetector_create(
        threshold=15,  # 亮度阈值（像素差值）
        nonmaxSuppression=True,  # 非极大值抑制（推荐开启）
        type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16  # 邻域像素检测模式（9/16个点）
    )
    kp = fast.detect(img, None)
    
    # 3. 可视化（绘制角点）
    img_kp = cv2.drawKeypoints(img_color, kp, None, 
                              color=(0, 0, 255),  # 红色角点
                              flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)  # 显示角点大小
    show_img(f"FAST角点检测结果(共{len(kp)}个角点）", img_kp)

# 调用示例
fast_demo("1.png")