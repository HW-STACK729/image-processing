import cv2
import numpy as np
import matplotlib.pyplot as plt

# 中文显示配置
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams['axes.unicode_minus'] = False

def show_img(title, img, is_bgr=True):
    """显示图像(自动转换BGR为RGB用于matplotlib显示)"""
    plt.figure(figsize=(6, 6))
    if is_bgr:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.show()
def orb_demo(img1_path, img2_path):
    # 1. 读取图像并统一尺寸
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    target_size = (400, 400)
    img1 = cv2.resize(img1, target_size)
    img2 = cv2.resize(img2, target_size)
    
    # 2. 初始化ORB（参数配置）
    orb = cv2.ORB_create(
        nfeatures=500,  # 最大特征点数量
        scaleFactor=1.2,  # 尺度金字塔缩放因子
        nlevels=8,  # 尺度金字塔层数（影响尺度不变性）
        edgeThreshold=31,  # 边缘阈值（过滤边缘特征点）
        firstLevel=0,
        WTA_K=2,  # 生成描述子时的点对数量
        scoreType=cv2.ORB_HARRIS_SCORE,  # 特征点评分方式（HARRIS或FAST）
        patchSize=31,  # 描述子计算的邻域大小
        fastThreshold=20  # FAST角点检测阈值
    )
    
    # 3. 提取特征点和描述子
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)
    
    # 4. 特征匹配（暴力匹配+汉明距离）
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)  # 交叉验证提升精度
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)  # 按距离排序
    
    # 5. 可视化
    # 绘制特征点
    img_kp1 = cv2.drawKeypoints(img1, kp1, None, color=(0, 255, 0), flags=0)
    img_kp2 = cv2.drawKeypoints(img2, kp2, None, color=(0, 255, 0), flags=0)
    show_img("ORB特征点 - 图像1", img_kp1)
    show_img("ORB特征点 - 图像2", img_kp2)
    
    # 绘制匹配结果（取前50个优质匹配）
    img_match = cv2.drawMatches(img1, kp1, img2, kp2, matches[:50], None,
                               flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    show_img("ORB特征匹配结果", img_match)

# 调用示例（替换为你的图像路径）
orb_demo("1.png", "2.png")   