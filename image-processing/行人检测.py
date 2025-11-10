import cv2 
import time 
def detect(image,winStride):
 imagex=image.copy() # 函数内部复制一个副本，让每个函数运行在不同的图像上 
 hog = cv2.HOGDescriptor() # 初始化 HOG 描述符
 # 设置 SVM 为一个预先训练好的行人检测器
 hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector()) 
 # 调用函数 detectMultiScale，检测行人对应的矩形框
 time_start = time.time() # 记录开始时间
 # 获取行人对应的矩形框及对应的权重值
 (rects, weights) = hog.detectMultiScale(imagex,winStride=winStride) 
 time_end = time.time() # 记录结束时间
 # 绘制每一个矩形框
 for (x, y, w, h) in rects: 
   cv2.rectangle(imagex, (x, y), (x + w, y + h), (0, 0, 255), 2) 
 print("size:",winStride,",time:",time_end-time_start) 
 name=str(winStride[0]) + "," + str(winStride[0]) 
 cv2.imshow(name, imagex) # 显示原始效果
 # cv2.imwrite( str(time.time())+".bmp" ,imagex) # 保存
image = cv2.imread("9.png") 
detect(image,(3,3)) 
detect(image,(12,12)) 
detect(image,(24,24)) 
cv2.waitKey(0) 
cv2.destroyAllWindows()