import cv2
import numpy as np

def rotate_keep_size(img, angle):
    """旋转图像并保持原始尺寸（用黑色填充空白区域）"""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)  # 中心旋转，不缩放
    rotated = cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )
    return rotated

def mySift_3matches(a, b):
    # 转为灰度图
    a_gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    b_gray = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    
    # SIFT特征提取
    sift = cv2.SIFT_create()
    kpa, desa = sift.detectAndCompute(a_gray, None)
    kpb, desb = sift.detectAndCompute(b_gray, None)
    
    # 暴力匹配：获取匹配并筛选出3个最佳匹配
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)  # 双向验证提升可靠性
    matches = bf.match(desa, desb)  # 所有匹配点
    
    # 处理无匹配点的情况
    if len(matches) < 3:
        # 若匹配点不足3个，全部显示
        selected_matches = matches
    else:
        # 按距离排序（距离越小越优），取前3个
        matches_sorted = sorted(matches, key=lambda x: x.distance)
        selected_matches = matches_sorted[:3]
    
    # 绘制3个最佳匹配点
    result = cv2.drawMatches(
        a, kpa, b, kpb,
        selected_matches,  # 传入选中的3个匹配
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        matchColor=(0, 255, 0)  # 匹配线用绿色标记
    )
    
    # 在图像上标注匹配点数量
    cv2.putText(
        result, f"匹配点数量: {len(selected_matches)}",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
    )
    return result

if __name__ == "__main__":
    # 读取图像
    a = cv2.imread("1.png")
    b = cv2.imread("2.png")
    
    # 检查图像是否读取成功
    if a is None or b is None:
        raise FileNotFoundError("请确保1.png和2.png存在且路径正确")
    
    # 统一尺寸
    target_size = (b.shape[1], b.shape[0])
    a = cv2.resize(a, target_size)
    
    # 旋转b得到c（保持尺寸一致）
    c = rotate_keep_size(b, angle=90)
    
    # 计算3个最佳匹配点的结果
    m1 = mySift_3matches(a, b)    # a与b的3个最佳匹配
    m2 = mySift_3matches(a, c)    # a与旋转后的c的3个最佳匹配
    m3 = mySift_3matches(b, c)    # b与旋转后的c的3个最佳匹配
    
    # 显示结果
    cv2.imshow("a-b匹配（3个最佳特征点）", m1)
    cv2.imshow("a-c匹配（3个最佳特征点）", m2)
    cv2.imshow("b-c匹配（3个最佳特征点）", m3)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()