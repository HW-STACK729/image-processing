import cv2 
import numpy as np

def mySift(a, b):
    # 转为灰度图（SIFT处理灰度图更高效，且不影响尺寸）
    a_gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    b_gray = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    
    sift = cv2.SIFT_create() 
    kp1, des1 = sift.detectAndCompute(a_gray, None) 
    kp2, des2 = sift.detectAndCompute(b_gray, None) 
    
    # FLANN匹配器参数（保持原配置，兼顾速度和精度）
    FLANN_INDEX_KDTREE = 0 
    indexParams = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    searchParams = dict(checks=50)
    
    flann = cv2.FlannBasedMatcher(indexParams, searchParams) 
    matches = flann.knnMatch(des1, des2, k=2)  # 前2个匹配用于距离比筛选
    
    # 筛选优质匹配（距离比阈值0.7，经典参数）
    good = [[m] for m, n in matches if m.distance < 0.7 * n.distance] 
    good_count = len(good)  # 统计优质匹配点数量
    
    # 绘制匹配结果（不显示未匹配特征点，画面更简洁）
    resultimage = cv2.drawMatchesKnn(
        a, kp1, b, kp2, good, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    ) 
    
    # 在图像上标注匹配点数量（红色文字，清晰醒目）
    cv2.putText(
        resultimage, f"优质匹配点: {good_count}",
        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3
    )
    return resultimage 

if __name__ == "__main__": 
    # 读取图像
    a = cv2.imread('1.png') 
    b = cv2.imread('2.png') 
    
    # 检查图像是否读取成功
    if a is None or b is None:
        raise FileNotFoundError("请确保1.png和2.png存在且路径正确")
    
    # 强制统一a和b尺寸（确保完全相同，以b的尺寸为基准）
    target_size = (b.shape[1], b.shape[0])  # (宽, 高)，与OpenCV尺寸格式一致
    a = cv2.resize(a, target_size)
    print(f"a尺寸: {a.shape[1]}x{a.shape[0]}, b尺寸: {b.shape[1]}x{b.shape[0]}")  # 验证尺寸相同
    
    # 核心修改：逆时针旋转90度（尺寸保持与b一致）
    c = cv2.rotate(b, cv2.ROTATE_90_COUNTERCLOCKWISE) 
    print(f"c尺寸: {c.shape[1]}x{c.shape[0]}")  # 输出与b尺寸一致，仅内容旋转
    
    # 计算匹配结果（a和b尺寸相同，匹配画面无拉伸）
    m1 = mySift(a, b)    # a与b匹配（尺寸相同）
    m2 = mySift(a, c)    # a与逆时针旋转后的c匹配（尺寸相同）
    m3 = mySift(b, c)    # b与逆时针旋转后的c匹配（尺寸相同，SIFT抗旋转）
    
    # 显示结果（窗口标题标注旋转方式）
    cv2.imshow("a-b匹配（尺寸相同）", m1) 
    cv2.imshow("a-c匹配（尺寸相同，c逆时针旋转90度）", m2) 
    cv2.imshow("b-c匹配（尺寸相同，同图逆时针旋转）", m3) 
    
    cv2.waitKey(0) 
    cv2.destroyAllWindows()