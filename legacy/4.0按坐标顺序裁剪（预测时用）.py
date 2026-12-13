from osgeo import gdal
import numpy as np
from PIL import Image

def crop_image(input_file, output_folder, crop_size, overlap):
    # 打开遥感图像
    dataset = gdal.Open(input_file, gdal.GA_ReadOnly)

    # 获取图像宽度和高度
    width = dataset.RasterXSize
    height = dataset.RasterYSize

    # 计算裁剪后的图像数量
    num_images_x = width // (crop_size - overlap)
    num_images_y = height // (crop_size - overlap)

    # 进行裁剪和保存
    for i in range(num_images_x):
        for j in range(num_images_y):
            # 计算当前图像的起始坐标
            x_offset = i * (crop_size - overlap)
            y_offset = j * (crop_size - overlap)

            # 读取图像数据
            band = dataset.GetRasterBand(1)
            image_data = band.ReadAsArray(x_offset, y_offset, crop_size, crop_size)

            # 创建图像对象
            image = Image.fromarray(image_data)

            # 保存为PNG格式
            image.save(f"{output_folder}/image_{i}_{j}.png")

    # 关闭数据集
    dataset = None

# 示例用法
input_file = "E:/1_qjx_file/UNet_Demo/UNet_Demo/datasets/shandong.tif"  # 输入遥感图像路径
output_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/img/img_in2"  # 输出文件夹路径
crop_size = 512  # 裁剪后的图像大小
overlap = 64  # 重叠区域大小

crop_image(input_file, output_folder, crop_size, overlap)
