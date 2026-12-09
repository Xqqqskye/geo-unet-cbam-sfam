# 将原本就是png的标签文件  由背景为0 目标为255  转为背景为0，目标为1
import cv2
import os

def convert_labels(input_folder, output_folder):
    # 检查输出文件夹是否存在，如果不存在则创建
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 遍历输入文件夹中的所有图像文件
    for filename in os.listdir(input_folder):
        if filename.endswith(".png") or filename.endswith(".jpg"):
            # 读取图像
            image_path = os.path.join(input_folder, filename)
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            # 将像素值为255的目标部分设置为1
            image[image == 255] = 1

            # 保存转换后的图像
            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, image)

            print(f"Converted {filename}")

# 设置输入和输出文件夹路径
input_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/datasets/4"
output_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/VOCdevkit/VOC2007/SegmentationClass"

# 调用函数进行转换
convert_labels(input_folder, output_folder)





# 将标签图tif格式转为png，并将背景为0目标为255转为背景为0目标为1
import os
from PIL import Image

# def convert_labels(input_folder, output_folder):
#     # 确保输出文件夹存在
#     if not os.path.exists(output_folder):
#         os.makedirs(output_folder)
#
#     # 遍历输入文件夹中的所有tif图像
#     for filename in os.listdir(input_folder):
#         if filename.endswith(".tif"):
#             tif_path = os.path.join(input_folder, filename)
#             png_path = os.path.join(output_folder, filename[:-4] + ".png")  # 用与tif文件相同的文件名，只改变扩展名
#
#             # 打开标签图像
#             tif_image = Image.open(tif_path)
#
#             # 将标签图像转换为png格式
#             tif_image.save(png_path)
#
#             # 打开转换后的png图像
#             png_image = Image.open(png_path)
#
#             # 将目标值转换为1，背景为0
#             png_data = png_image.load()
#             width, height = png_image.size
#             for y in range(height):
#                 for x in range(width):
#                     pixel_value = png_data[x, y]
#                     if pixel_value != 0:
#                         png_data[x, y] = 1
#
#             # 保存修改后的png图像
#             png_image.save(png_path)
#
#     print("转换完成！")
#
# # 示例用法
# convert_labels("E:/1_qjx_file/UNet_Demo/UNet_Demo/datasets/2", "E:/1_qjx_file/UNet_Demo/UNet_Demo/VOCdevkit/VOC2007/SegmentationClass")
#


