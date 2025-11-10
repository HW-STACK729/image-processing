import cv2 
import time 
import numpy as np

# 非极大值抑制（NMS）：合并重叠框，优化显示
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

def detect(image, hit_threshold):
    imagex = image.copy()  # 复制图像，避免冲突
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())  # 加载预训练模型

    time_start = time.time()
    # 检测行人，固定其他参数，仅调整hitThreshold
    (rects, weights) = hog.detectMultiScale(
        imagex,
        winStride=(8, 8),    # 固定窗口步长
        padding=(32, 32),    # 固定边缘填充
        scale=1.05,          # 固定缩放因子
        hitThreshold=hit_threshold  # 核心参数：SVM决策阈值
    )
    time_end = time.time()

    # 应用NMS合并重叠框
    rects = non_max_suppression(rects)

    # 绘制检测框
    for (x, y, w, h) in rects:
        cv2.rectangle(imagex, (x, y), (x + w, y + h), (0, 0, 255), 2)
    
    # 打印信息：阈值、耗时、检测到的目标数量
    print(f"hitThreshold: {hit_threshold}, 耗时: {time_end - time_start:.4f}秒, 检测数量: {len(rects)}")
    
    # 显示结果
    cv2.imshow(f"hitThreshold={hit_threshold}", imagex)

# 主程序
if __name__ == "__main__":
    image = cv2.imread("9.png")  # 读取图像
    if image is None:
        print("无法读取图像，请检查路径！")
    else:
        # 测试不同的hitThreshold值（从低到高，默认值为0）
        hit_thresholds = [-1.0, -0.5, 0, 0.5, 1.0]
        for ht in hit_thresholds:
            detect(image, ht)
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()