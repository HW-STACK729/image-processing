import numpy as np 
import cv2 
# 【Step 1：预处理】读入文件，色彩空间转换
img = cv2.imread('5.png') 
# 灰度转换：BGR 色彩空间→灰度色彩空间
gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY) 
# 【Step 2：拆分数字】
# 将原始图像拆分成独立的数字，每个数字大小为 20 像素×20 像素，共计 5000 个
cells = [np.hsplit(row,100) for row in np.vsplit(gray,50)] 
# 装进 array，形状(50,100,20,20)，50 行，100 列，每个图像为 20 像素×20 像素大小
x = np.array(cells) 
# 【Step 3：拆分数据集】
# 将数据集划分为训练数据和测试数据，各占一半
train = x[:,:50] 
test = x[:,50:100] 
# 【Step 4：塑形】
# 数据调整，将每个数字的尺寸由 20 像素×20 像素调整为 1 像素×400 像素（一行 400 个像素点）
train =train.reshape(-1,400).astype(np.float32) # Size = (2500,400) 
test = test.reshape(-1,400).astype(np.float32) # Size = (2500,400) 
print(train.shape) 
# 【Step 5：贴标签】
# 分别为训练数据、测试数据分配标签（图像对应的实际值）
k = np.arange(10) 
train_labels = np.repeat(k,250)[:,np.newaxis] 
test_labels = np.repeat(k,250)[:,np.newaxis] 
# 【Step 6：KNN】
# 核心程序：模型初始化、训练模型、使用模型
knn = cv2.ml.KNearest_create() 
knn.train(train, cv2.ml.ROW_SAMPLE, train_labels) 
ret,result,neighbours,dist = knn.findNearest(test,k=5) 
# 【Step 7：验证】
# 通过测试数据校验准确率
matches = result==test_labels 
correct = np.count_nonzero(matches) 
accuracy = correct*100.0/result.size 
print( "当前使用 KNN 识别手写数字的准确率为：",accuracy )