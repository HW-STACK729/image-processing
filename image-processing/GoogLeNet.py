import numpy as np 
import cv2 

# =======读取原始图像======= 
image = cv2.imread("1.png") 
# 检查图像是否读取成功
if image is None:
    print("错误：无法读取图像文件 'tower.jpg'，请检查文件路径是否正确")
    exit()

# =======调用模型======= 
config = 'model/bvlc_googlenet.prototxt' 
model = 'model/bvlc_googlenet.caffemodel' 
try:
    net = cv2.dnn.readNetFromCaffe(config, model) 
except:
    print("错误：无法加载模型文件，请检查 'model' 目录下的 prototxt 和 caffemodel 文件是否存在")
    exit()

# 预处理图像为模型输入格式
blob = cv2.dnn.blobFromImage(image, 1, (224, 224), (104, 117, 123)) 
net.setInput(blob) 
prob = net.forward() 

# =======读取分类信息======= 
try:
    classes = open('model/label.txt', 'rt').read().strip().split("\n") 
except FileNotFoundError:
    print("错误：无法找到标签文件 'model/label.txt'")
    exit()

# =======确定分类所在行======= 
rowIndex = np.argsort(prob[0])[::-1][0] 

# =======绘制输出结果======= 
# 修复字符串换行导致的语法错误（将结果字符串写在同一行）
result = "result: {}, {:.0f}%".format(classes[rowIndex], prob[0][rowIndex] * 100)
cv2.putText(image, result, (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

# ====显示原始输入图像==== 
cv2.imshow("result", image) 
cv2.waitKey(0)  # 补充参数0，确保等待用户按键后关闭窗口
cv2.destroyAllWindows()