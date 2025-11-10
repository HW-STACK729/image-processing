import cv2
import numpy as np
import matplotlib.pyplot as plt

# 中文显示配置
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams['axes.unicode_minus'] = False

def show_img(title, img, is_bgr=True):
    plt.figure(figsize=(6, 6))
    if is_bgr:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.show()
def brief_demo(img1_path, img2_path):
    # 1. 读取图像并统一尺寸
    img1 = cv2.imread(img1_path, 0)  # 灰度图
    img2 = cv2.imread(img2_path, 0)
    target_size = (400, 400)
    img1 = cv2.resize(img1, target_size)
    img2 = cv2.resize(img2, target_size)
    
    # 2. FAST角点检测（BRIEF需先有角点）
    fast = cv2.FastFeatureDetector_create(
        threshold=20,  # 角点检测阈值（值越大，角点越少）
        nonmaxSuppression=True  # 非极大值抑制（减少重复角点）
    )
    kp1 = fast.detect(img1, None)
    kp2 = fast.detect(img2, None)
    
    # 3. BRIEF描述子生成（参数配置）
    brief = cv2.BriefDescriptorExtractor_create(
        bytes=32,  # 描述子长度（32/64，对应256/512比特）
        use_orientation=False  # BRIEF本身不支持旋转不变性
    )
    kp1, des1 = brief.compute(img1, kp1)
    kp2, des2 = brief.compute(img2, kp2)
    
    # 4. 特征匹配（汉明距离）
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    
    # 5. 可视化
    # 绘制FAST角点
    img_kp1 = cv2.drawKeypoints(img1, kp1, None, color=(0, 255, 0), flags=0)
    img_kp2 = cv2.drawKeypoints(img2, kp2, None, color=(0, 255, 0), flags=0)
    show_img("FAST角点(BRIEF前置)- 图像1", img_kp1, is_bgr=False)
    show_img("FAST角点(BRIEF前置)- 图像2", img_kp2, is_bgr=False)
    
    # 绘制匹配结果
    img_match = cv2.drawMatches(img1, kp1, img2, kp2, matches[:50], None,
                               flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    show_img("BRIEF特征匹配结果", img_match, is_bgr=False)

# 调用示例
brief_demo("1.png", "2.png")