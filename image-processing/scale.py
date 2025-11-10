import cv2 
import time 
import numpy as np

# 非极大值抑制（NMS）：合并重叠检测框，使结果更清晰
def non_max_suppression(rects, overlapThresh=0.3):
    if len(rects) == 0:
        return []
    boxes = np.array(rects, dtype="float")
    pick = []
    # 提取框的坐标（x1, y1为左上角，x2, y2为右下角）
    x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,0]+boxes[:,2], boxes[:,1]+boxes[:,3]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)  # 计算每个框的面积
    idxs = np.argsort(y2)  # 按右下角y坐标排序

    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)
        # 计算与其他框的重叠区域
        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        overlap = (w * h) / area[idxs[:last]]  # 重叠比例
        # 删除重叠度过高的框
        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlapThresh)[0])))
    return boxes[pick].astype("int")  # 返回筛选后的框

def detect(image, scale):
    imagex = image.copy()  # 复制图像，避免多次绘制冲突
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())  # 加载预训练模型

    time_start = time.time()
    # 检测行人，固定其他参数，仅调整scale
    (rects, weights) = hog.detectMultiScale(
        imagex,
        winStride=(8, 8),  # 固定窗口步长（常用值）
        padding=(32, 32),  # 固定边缘填充
        scale=scale        # 本次测试的核心参数：缩放因子
    )
    time_end = time.time()

    # 应用非极大值抑制，减少重叠框
    rects = non_max_suppression(rects)

    # 绘制检测框
    for (x, y, w, h) in rects:
        cv2.rectangle(imagex, (x, y), (x + w, y + h), (0, 0, 255), 2)
    
    # 打印耗时信息
    print(f"scale: {scale}, 耗时: {time_end - time_start:.4f}秒")
    
    # 显示结果（窗口名称为缩放因子）
    cv2.imshow(f"scale={scale}", imagex)

# 主程序
if __name__ == "__main__":
    image = cv2.imread("9.png")  # 读取图像
    if image is None:
        print("无法读取图像，请检查路径！")
    else:
        # 测试不同的scale值（从小到大）
        scales = [1.02, 1.05, 1.1, 1.2, 1.5]
        for s in scales:
            detect(image, s)
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()