import cv2
import numpy as np

def rotate_keep_size(img, angle):
    """
    旋转图像并保持原始尺寸（用黑色填充空白区域）
    :param img: 输入图像
    :param angle: 旋转角度（度，正数为逆时针，负数为顺时针）
    :return: 旋转后尺寸与原图一致的图像
    """
    h, w = img.shape[:2]  # 获取原图尺寸（高, 宽）
    # 计算旋转矩阵（以图像中心为旋转点）
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)  # 1.0表示不缩放
    # 执行旋转，保持输出尺寸与原图一致，空白区域填充黑色
    rotated = cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )
    return rotated

def mySift(a, b, match_name):
    # 转为灰度图提升效率
    a_gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    b_gray = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    
    sift = cv2.SIFT_create()
    kpa, desa = sift.detectAndCompute(a_gray, None)
    kpb, desb = sift.detectAndCompute(b_gray, None)
    
    # 暴力匹配（k=2取前2个匹配，用于距离比筛选）
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(desa, desb, k=2)
    # 筛选优质匹配（经典0.7距离比阈值，平衡精度和数量）
    good = [[m] for m, n in matches if m.distance < 0.7 * n.distance]
    good_count = len(good)  # 统计优质匹配点数量
    
    # 绘制匹配结果（不显示未匹配特征点，画面更简洁）
    result = cv2.drawMatchesKnn(
        a, kpa, b, kpb, good, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        matchColor=(0, 255, 0)  # 匹配线用绿色标记，醒目清晰
    )
    
    # 标注匹配信息（红色文字，避免与绿色匹配线冲突）
    cv2.putText(
        result, f"{match_name} | 优质匹配点: {good_count}",
        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3
    )
    return result

if __name__ == "__main__":
    # 读取图像
    a = cv2.imread("1.png")
    b = cv2.imread("2.png")
    
    # 检查图像是否读取成功
    if a is None or b is None:
        raise FileNotFoundError("请确保1.png和2.png存在且路径正确")
    
    # 统一a和b的尺寸（以b的尺寸为基准）
    target_size = (b.shape[1], b.shape[0])
    a = cv2.resize(a, target_size)
    print(f"a尺寸: {a.shape[1]}x{a.shape[0]}, b尺寸: {b.shape[1]}x{b.shape[0]}")
    
    # 核心修改：逆时针旋转90度（angle=90，正数对应逆时针）
    c = rotate_keep_size(b, angle=90)
    print(f"c尺寸: {c.shape[1]}x{c.shape[0]}")  # 与b尺寸一致，仅内容逆时针旋转90度
    
    # 计算匹配结果
    m1 = mySift(a, b, "a-b匹配（尺寸一致）")
    m2 = mySift(a, c, "a-c匹配（c逆时针旋转90度）")
    m3 = mySift(b, c, "b-c匹配（同图逆时针旋转90度）")
    
    # 显示结果
    cv2.imshow("a-b匹配", m1)
    cv2.imshow("a-c匹配", m2)
    cv2.imshow("b-c匹配", m3)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()