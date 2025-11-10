import cv2
import numpy as np

def detect_shapes_and_colors(frame):
    # 转换到HSV色彩空间，便于颜色过滤
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # 定义颜色范围（HSV）
    # 绿色背景（用于排除）
    lower_green = np.array([40, 40, 40])
    upper_green = np.array([70, 255, 255])
    
    # 红色（考虑HSV中红色的两个范围）
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])
    
    # 蓝色
    lower_blue = np.array([100, 120, 70])
    upper_blue = np.array([130, 255, 255])
    
    # 白色（高亮度低饱和度）
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 30, 255])
    
    # 创建掩码
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    mask_white = cv2.inRange(hsv, lower_white, upper_white)
    
    # 排除绿色背景
    mask_all = mask_red | mask_blue | mask_white
    mask_all = cv2.bitwise_and(mask_all, cv2.bitwise_not(mask_green))
    
    # 对掩码进行形态学操作，去除噪声
    kernel = np.ones((5, 5), np.uint8)
    mask_clean = cv2.morphologyEx(mask_all, cv2.MORPH_CLOSE, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN, kernel)
    
    # 寻找轮廓
    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 处理每个轮廓
    for contour in contours:
        # 过滤小轮廓（去除噪声）
        area = cv2.contourArea(contour)
        if area < 500:  # 可根据实际情况调整
            continue
        
        # 获取轮廓的近似多边形
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        vertices = len(approx)
        
        # 获取轮廓的边界框
        x, y, w, h = cv2.boundingRect(approx)
        center = (x + w // 2, y + h // 2)
        
        # 确定形状
        shape = ""
        if vertices == 4:
            # 检查是否为正方形（宽高比接近1）
            aspect_ratio = float(w) / h
            if 0.9 <= aspect_ratio <= 1.1:
                shape = "Square"
            else:
                shape = "Rectangle"
        elif vertices >= 8:  # 圆形有更多的近似顶点
            # 检查是否为圆形（宽高比接近1且面积与外接圆面积比接近1）
            aspect_ratio = float(w) / h
            radius = w // 2
            circle_area = np.pi * radius * radius
            area_ratio = area / circle_area if circle_area > 0 else 0
            
            if 0.9 <= aspect_ratio <= 1.1 and 0.7 <= area_ratio <= 1.1:
                shape = "Circle"
        
        # 确定颜色
        color = ""
        # 在轮廓中心取点判断颜色
        center_pixel = hsv[center[1], center[0]]
        
        if (lower_red1[0] <= center_pixel[0] <= upper_red1[0] or 
            lower_red2[0] <= center_pixel[0] <= upper_red2[0]) and shape == "Square":
            color = "red"
        elif (lower_blue[0] <= center_pixel[0] <= upper_blue[0]) and shape == "Rectangle":
            color = "blue"
        elif (lower_white[0] <= center_pixel[0] <= upper_white[0]) and shape == "Circle":
            color = "white"
        
        # 如果形状和颜色都匹配，绘制标记
        if color and shape:
            # 绘制轮廓
            cv2.drawContours(frame, [approx], -1, (0, 255, 0), 2)
            # 绘制名称 - 使用更通用的字体（支持中文）
            text = f"{color}{shape}"
            # 选择支持中文的字体（尝试多种字体确保兼容性）
            try:
                # Windows系统常用中文字体
                cv2.putText(frame, text, (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            except:
                # 备选字体
                cv2.putText(frame, text, (x, y - 10), 
                           cv2.FONT_HERSHEY_COMPLEX_SMALL, 0.6, (0, 255, 0), 2)
    
    return frame

def main():
    # 视频文件路径（请替换为你的视频文件路径）
    video_path = "2.mp4"  # 可替换为其他视频格式如.avi, .mov等
    
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return
    
    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"视频信息: {width}x{height}, {fps:.1f} FPS")
    print("按 'q' 键退出播放，按 'p' 键暂停/继续")
    
    paused = False
    while True:
        if not paused:
            # 读取一帧图像
            ret, frame = cap.read()
            if not ret:
                print("视频播放完毕")
                break
            
            # 处理图像，识别形状和颜色
            result = detect_shapes_and_colors(frame)
            
            # 显示结果
            cv2.imshow("形状颜色识别", result)
        
        # 键盘控制
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):  # 退出
            break
        elif key == ord('p'):  # 暂停/继续
            paused = not paused
    
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()