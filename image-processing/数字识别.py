import glob 
import cv2 
# ==============准备数据============== 
# 读取待识别图像
o=cv2.imread("5.png",0) 
# images 用于存储模板
images = []
for i in range(10):
 images.extend(glob.glob('image/'+str(i)+'/*.*')) 
# ==============构造计算匹配值函数============== 
def getMatchValue(template,image):
 # 读取模板图像
 templateImage=cv2.imread(template) 
 # 模板图像色彩空间转换，BGR→灰度
 templateImage = cv2.cvtColor(templateImage, cv2.COLOR_BGR2GRAY) 
 # 模板图像阈值处理，灰度→二值
 ret, templateImage = cv2.threshold(templateImage, 0, 255, cv2.THRESH_OTSU) 
 # 获取待识别图像的尺寸
 height, width = image.shape 
 # 将模板图像调整为待识别图像尺寸
 templateImage = cv2.resize(templateImage, (width, height)) 
 # 计算模板图像、待识别图像的模板匹配值
 result = cv2.matchTemplate(image, templateImage, cv2.TM_CCOEFF) 
 # 将计算结果返回
 return result[0][0] 
# ==============计算最佳匹配值及模板序号============== 
# 列表 matchValue 用于存储所有匹配值
matchValue = [] 
# 从 images 中逐个提取模板，并计算其与待识别图像 o 的匹配值
for xi in images:
 d = getMatchValue(xi,o) 
 matchValue.append(d) 
# print(distance) # 测试语句：查看各个匹配值
# 获取最佳匹配值
if matchValue:  # 检查列表是否非空
    bestValue = max(matchValue)
else:
    # 处理空列表的情况（例如设置默认值或报错提示）
    bestValue = 0  # 或其他合理的默认值
    print("警告:matchValue为空,未找到匹配数据")
# 获取最佳匹配值对应模板编号
i = matchValue.index(bestValue) 
# print(i) # 测试语句：查看匹配的模板编号
# ==============计算识别结果============== 
# 计算识别结果
number=int(i/10) 
# ==============显示识别结果============== 
print("识别结果：数字",number)
print("matchValue内容:", matchValue)  # 确认是否为空