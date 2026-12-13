# 将jpg格式转为png格式
# import os
# from PIL import Image
#
# def convert_jpg_to_png(folder_path):
#     jpg_files = [f for f in os.listdir(folder_path) if f.endswith('.jpg')]
#
#     for jpg_file in jpg_files:
#         jpg_path = os.path.join(folder_path, jpg_file)
#         png_file = os.path.splitext(jpg_file)[0] + '.png'
#         png_path = os.path.join(folder_path, png_file)
#
#         # 打开jpg图片
#         image = Image.open(jpg_path)
#
#         # 转换为png格式并保存
#         image.save(png_path, 'PNG')
#         print(f"完成转换 {jpg_file} to {png_file}")
#
# # 指定要转换的图片文件夹路径
# folder_path = "F:/2023/UNet_Demo/UNet_Demo/img"
# convert_jpg_to_png(folder_path)



# # 将png转为jpg
# from PIL import Image
# import os
# # 指定输入和输出文件夹路径
# input_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/datasets/3"  # 输入文件夹路径，包含.png图像
# output_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/VOCdevkit/VOC2007/JPEGImages"  # 输出文件夹路径，用于保存转换后的.jpg图像
#
# # 获取输入文件夹中所有的.png文件
# png_files = [f for f in os.listdir(input_folder) if f.endswith(".png")]
#
# # 遍历每个.png文件并进行转换
# for png_file in png_files:
#     # 构建输入文件的完整路径
#     input_path = os.path.join(input_folder, png_file)
#
#     # 打开.png图像
#     image = Image.open(input_path)
#
#     # 构建输出文件的完整路径
#     output_file = png_file.replace(".png", ".jpg")
#     output_path = os.path.join(output_folder, output_file)
#
#     # 转换图像格式并保存为.jpg文件
#     image.convert("RGB").save(output_path, "JPEG")
#
#     # 关闭图像文件
#     image.close()
#
# print("转换完成！")


# 将tif格式转为png格式
# from PIL import Image
# import os
#
# # 指定输入和输出文件夹路径
# input_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/datasets/1"  # 输入文件夹路径，包含.tif图像
# output_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/datasets/3"  # 输出文件夹路径，用于保存转换后的.png图像
#
# # 获取输入文件夹中所有的.tif文件
# tif_files = [f for f in os.listdir(input_folder) if f.endswith(".tif")]
#
# # 遍历每个.tif文件并进行转换
# for tif_file in tif_files:
#     # 构建输入文件的完整路径
#     input_path = os.path.join(input_folder, tif_file)
#
#     # 打开.tif图像
#     image = Image.open(input_path)
#
#     # 构建输出文件的完整路径
#     output_file = tif_file.replace(".tif", ".png")
#     output_path = os.path.join(output_folder, output_file)
#
#     # 转换图像格式并保存为.jpg文件
#     image.convert("RGB").save(output_path, "png")
#
#     # 关闭图像文件
#     image.close()
#
# print("转换完成！")

# 也是将带坐标位置的 tif转为png
from PIL import Image
import os

# 指定输入和输出文件夹路径
input_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/img/img_in_2"  # 输入文件夹路径，包含.tif图像
output_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/img/img_in"  # 输出文件夹路径，用于保存转换后的.png图像

# 获取输入文件夹中所有的.tif文件
tif_files = [f for f in os.listdir(input_folder) if f.endswith(".tif")]

# 遍历每个.tif文件并进行转换
for tif_file in tif_files:
    # 构建输入文件的完整路径
    input_path = os.path.join(input_folder, tif_file)

    # 打开.tif图像
    image = Image.open(input_path)

    # 构建输出文件的完整路径
    output_file = tif_file.replace(".tif", ".png")
    output_path = os.path.join(output_folder, output_file)

    # 转换图像格式并保存为.jpg文件
    image.convert("RGB").save(output_path, "png")

    # 关闭图像文件
    image.close()

print("转换完成！")






# 将标签类图像（二值类图像），由tif格式转为png格式
# from PIL import Image
# import os
#
# # 指定输入和输出文件夹路径
# input_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/datasets/2"  # 输入文件夹路径，包含.tif标签文件
# output_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/VOCdevkit/VOC2007/SegmentationClass"  # 输出文件夹路径，用于保存转换后的.png标签文件
#
# # 获取输入文件夹中所有的.tif文件
# tif_files = [f for f in os.listdir(input_folder) if f.endswith(".tif")]
#
# # 遍历每个.tif文件并进行转换
# for tif_file in tif_files:
#     # 构建输入文件的完整路径
#     input_path = os.path.join(input_folder, tif_file)
#
#     # 打开.tif标签文件
#     image = Image.open(input_path)
#
#     # 确保图像模式为"1"，即二值图像
#     if image.mode != "1":
#         image = image.convert("1")
#
#     # 构建输出文件的完整路径
#     output_file = tif_file.replace(".tif", ".png")
#     output_path = os.path.join(output_folder, output_file)
#
#     # 保存图像为.png文件
#     image.save(output_path, "PNG")
#
#     # 关闭图像文件
#     image.close()
#
# print("转换完成！")

