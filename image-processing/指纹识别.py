import numpy as np 
import cv2 
#==========读取、显示指纹图像========== 
fp= cv2.imread("1.png") 
cv2.imshow("fingerprint",fp) 
#==========SIFT========== 
sift = cv2.SIFT_create() #需要安装 OpenCV 贡献包“opencv-contrib-python”
kp, des = sift.detectAndCompute(fp, None) 
#==========绘制关键点========== 
cv2.drawKeypoints(fp,kp,fp) 
#==========显示关键点信息、描述符========== 
print("关键点个数：",len(kp)) #显示 kp 的长度
print("前五个关键点：",kp[:5]) #显示前 5 条数据
print("第一个关键点的坐标：",kp[0].pt) 
print("第一个关键点的区域：",kp[0].size) 
print("第一个关键点的角度：",kp[0].angle) 
print("第一个关键点的响应：",kp[0].response) 
print("第一个关键点的层数：",kp[0].octave) 
print("第一个关键点的类 id:",kp[0].class_id) 
print("描述符形状：",np.shape(des)) #显示 des 的形状
print("第一个描述符：",des[0]) #显示 des[0]的值
#==========可视化关键点========== 
cv2.imshow("points",fp) 
cv2.waitKey() 
cv2.destroyAllWindows()