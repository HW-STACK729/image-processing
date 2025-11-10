import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# 中文显示配置
mpl.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "SimSun"]
mpl.rcParams['axes.unicode_minus'] = False

# 辅助函数：显示图像
def show_img(title, img, cmap=None):
    plt.figure(figsize=(6, 6))
    plt.title(title)
    plt.imshow(img, cmap=cmap)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

# --------------------------
# 1. 读取PNG格式图像并统一尺寸（核心适配PNG）
# --------------------------
def load_png_and_unify_size(img_path1, img_path2, target_size=(256, 256)):
    """
    读取PNG图像（支持透明通道），转为灰度图并统一尺寸
    :param img_path1: 第一张PNG指纹路径（如'fingerprint1.png'）
    :param img_path2: 第二张PNG指纹路径（如'fingerprint2.png'）
    :param target_size: 目标尺寸 (宽, 高)
    :return: 尺寸统一后的两张灰度图
    """
    # 读取PNG图像（-1表示保留原始通道，包括透明通道）
    img1 = cv2.imread("1.png", -1)  # 读取所有通道（含Alpha通道）
    img2 = cv2.imread("2.png", -1)
    
    # 检查图像是否读取成功
    if img1 is None:
        raise FileNotFoundError(f"无法读取PNG图像：{img_path1}，请检查路径或文件格式")
    if img2 is None:
        raise FileNotFoundError(f"无法读取PNG图像：{img_path2}，请检查路径或文件格式")
    
    # 处理透明通道（若PNG有Alpha通道，用白色填充透明区域）
    def handle_alpha_channel(img):
        if img.shape[-1] == 4:  # 若有4个通道（BGR+Alpha）
            b, g, r, a = cv2.split(img)
            # 透明区域（a=0）用白色填充
            bg = np.ones_like(b) * 255
            b = np.where(a == 0, bg, b)
            g = np.where(a == 0, bg, g)
            r = np.where(a == 0, bg, r)
            img = cv2.merge([b, g, r])  # 合并为3通道BGR
        return img
    
    # 处理透明通道并转为灰度图
    img1 = handle_alpha_channel(img1)
    img2 = handle_alpha_channel(img2)
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)  # 转为灰度图
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    # 打印原始尺寸（调试用）
    print(f"PNG原始尺寸 - 指纹1: {img1_gray.shape[1]}x{img1_gray.shape[0]}，指纹2: {img2_gray.shape[1]}x{img2_gray.shape[0]}")
    
    # 统一尺寸
    img1_unified = cv2.resize(img1_gray, target_size, interpolation=cv2.INTER_AREA)
    img2_unified = cv2.resize(img2_gray, target_size, interpolation=cv2.INTER_AREA)
    
    print(f"统一后尺寸: {target_size[0]}x{target_size[1]}")
    return img1_unified, img2_unified

# 读取PNG图像（替换为你的PNG文件路径）
fingerprint1, fingerprint2 = load_png_and_unify_size(
    'fingerprint1.png',  # PNG格式
    'fingerprint2.png',  # PNG格式
    target_size=(256, 256)
)

# 显示PNG转换后的灰度图
show_img('PNG转换后的指纹1（灰度）', fingerprint1, cmap='gray')
show_img('PNG转换后的指纹2（灰度）', fingerprint2, cmap='gray')

# --------------------------
# 后续预处理、特征提取、匹配流程与之前一致
# --------------------------
def preprocess_fingerprint(img):
    equalized = cv2.equalizeHist(img)
    blurred = cv2.GaussianBlur(equalized, (5, 5), 1.0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    def thin_image(img):
        img = img.copy().astype(np.uint8)
        h, w = img.shape
        img = (img == 255).astype(np.uint8)
        while True:
            delete1 = np.zeros(img.shape, np.bool_)
            for i in range(1, h-1):
                for j in range(1, w-1):
                    if img[i, j] == 1:
                        neighbors = [img[i-1,j], img[i-1,j+1], img[i,j+1], img[i+1,j+1],
                                     img[i+1,j], img[i+1,j-1], img[i,j-1], img[i-1,j-1]]
                        cnt = np.sum(neighbors)
                        transitions = sum(1 for k in range(8) if neighbors[k]==0 and neighbors[(k+1)%8]==1)
                        if (1 <= cnt <=6 and transitions ==1 and
                            neighbors[0]*neighbors[2]*neighbors[4]==0 and
                            neighbors[2]*neighbors[4]*neighbors[6]==0):
                            delete1[i,j] = True
            img[delete1] = 0
            
            delete2 = np.zeros(img.shape, np.bool_)
            for i in range(1, h-1):
                for j in range(1, w-1):
                    if img[i, j] == 1:
                        neighbors = [img[i-1,j], img[i-1,j+1], img[i,j+1], img[i+1,j+1],
                                     img[i+1,j], img[i+1,j-1], img[i,j-1], img[i-1,j-1]]
                        cnt = np.sum(neighbors)
                        transitions = sum(1 for k in range(8) if neighbors[k]==0 and neighbors[(k+1)%8]==1)
                        if (1 <= cnt <=6 and transitions ==1 and
                            neighbors[0]*neighbors[2]*neighbors[6]==0 and
                            neighbors[0]*neighbors[4]*neighbors[6]==0):
                            delete2[i,j] = True
            img[delete2] = 0
            
            if not np.any(delete1) and not np.any(delete2):
                break
        return (img * 255).astype(np.uint8)
    
    thinned = thin_image(binary)
    return equalized, blurred, binary, thinned

p1 = preprocess_fingerprint(fingerprint1)
p2 = preprocess_fingerprint(fingerprint2)

show_img('1. 灰度均衡化', p1[0], cmap='gray')
show_img('2. 高斯降噪', p1[1], cmap='gray')
show_img('3. 二值化', p1[2], cmap='gray')
show_img('4. 脊线细化', p1[3], cmap='gray')

# SIFT特征提取与匹配
try:
    sift = cv2.SIFT_create()
except AttributeError:
    raise ImportError("请安装opencv-contrib-python：pip install opencv-contrib-python")

kp1, des1 = sift.detectAndCompute(p1[0], None)
kp2, des2 = sift.detectAndCompute(p2[0], None)

img_kp1 = cv2.drawKeypoints(p1[0], kp1, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
img_kp2 = cv2.drawKeypoints(p2[0], kp2, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
show_img('指纹1的SIFT特征点', img_kp1)
show_img('指纹2的SIFT特征点', img_kp2)

def match_fingerprints(des1, des2, kp1, kp2, img1, img2):
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matches = flann.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    
    if len(good) >=4:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        mask = mask.ravel().tolist()
        valid = sum(mask)
    else:
        mask = None
        valid = 0
    
    img_matches = cv2.drawMatches(img1, kp1, img2, kp2, good, None,
                                 matchColor=(0,255,0), matchesMask=mask,
                                 flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS)
    show_img('SIFT特征匹配结果', img_matches)
    
    if valid > 15:
        print(f"有效匹配对数：{valid} → 判定为同一指纹")
    else:
        print(f"有效匹配对数：{valid} → 判定为不同指纹")

match_fingerprints(des1, des2, kp1, kp2, p1[0], p2[0])