import cv2 
import time 
import numpy as np

# 非极大值抑制（NMS）：合并重叠检测框，优化显示效果
def non_max_suppression(rects, overlapThresh=0.3):
    if len(rects) == 0:
        return []
    boxes = np.array(rects, dtype="float")
    pick = []
    x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,0]+boxes[:,2], boxes[:,1]+boxes[:,3]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(y2)
    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)
        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        overlap = (w * h) / area[idxs[:last]]
        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlapThresh)[0])))
    return boxes[pick].astype("int")

def detect(image, padding):
    imagex = image.copy()  # 复制图像，避免多次绘制冲突
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())  # 加载预训练模型

    time_start = time.time()
    # 检测行人，固定其他参数，仅调整padding
    (rects, weights) = hog.detectMultiScale(
        imagex,
        winStride=(8, 8),  # 固定窗口步长（常用值）
        padding=padding,   # 本次测试的核心参数：边缘填充
        scale=1.05         # 固定缩放因子（平衡精度和速度）
    )
    time_end = time.time()

    # 应用非极大值抑制，减少重叠框
    rects = non_max_suppression(rects)

    # 绘制检测框
    for (x, y, w, h) in rects:
        cv2.rectangle(imagex, (x, y), (x + w, y + h), (0, 0, 255), 2)
    
    # 打印耗时信息
    print(f"padding: {padding}, 耗时: {time_end - time_start:.4f}秒")
    
    # 显示结果（窗口名称为填充值）
    cv2.imshow(f"padding={padding}", imagex)

# 主程序
if __name__ == "__main__":
    image = cv2.imread("9.png")  # 读取图像
    if image is None:
        print("无法读取图像，请检查路径！")
    else:
        # 测试不同的padding值（从小到大）
        paddings = [(0, 0), (16, 16), (32, 32), (64, 64)]
        for pad in paddings:
            detect(image, pad)
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()