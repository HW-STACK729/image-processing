import cv2
import numpy as np

def mySift(a, b):
    # 转为灰度图
    a_gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    b_gray = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    
    # SIFT特征提取
    sift = cv2.SIFT_create()
    kpa, desa = sift.detectAndCompute(a_gray, None)
    kpb, desb = sift.detectAndCompute(b_gray, None)
    
    # 暴力匹配：每个特征点只返回1个最佳匹配（使用match()）
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)  # crossCheck=True可过滤单向匹配
    matches = bf.match(desa, desb)  # 返回每个特征点的最佳匹配（仅1个）
    
    # 按距离排序（可选，距离越小匹配质量越高）
    matches = sorted(matches, key=lambda x: x.distance)
    
    # 绘制匹配结果（使用drawMatches而非drawMatchesKnn）
    result = cv2.drawMatches(a, kpa, b, kpb, matches[:100], None,  # 取前100个最佳匹配
                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return result

if __name__ == "__main__":
    a = cv2.imread("1.png")
    b = cv2.imread("1.png")
    
    if a is None or b is None:
        raise FileNotFoundError("请确保1.png和2.png存在且路径正确")
    
    # 统一尺寸
    target_size = (min(a.shape[1], b.shape[1]), min(a.shape[0], b.shape[0]))
    a = cv2.resize(a, target_size)
    b = cv2.resize(b, target_size)
    
    m1 = mySift(a, b)
    cv2.imshow("每个特征点1个最佳匹配", m1)
    cv2.waitKey(0)
    cv2.destroyAllWindows()