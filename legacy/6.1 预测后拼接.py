import os
import numpy as np
from PIL import Image
from osgeo import gdal, gdal_array

def merge_images(input_folder, output_file, crop_size, overlap):
    # 获取所有预测结果图像的文件名
    image_files = os.listdir(input_folder)
    image_files.sort()

    # 计算图像数量和大图像尺寸
    num_images_x = int(np.sqrt(len(image_files)))
    num_images_y = int(len(image_files) / num_images_x)
    width = (crop_size - overlap) * num_images_x + overlap
    height = (crop_size - overlap) * num_images_y + overlap

    # 创建空白的大图像
    merged_image = np.zeros((height, width, 3), dtype=np.uint8)

    # 将预测结果图像按照位置拼接回大图像
    for i in range(num_images_x):
        for j in range(num_images_y):
            # 读取预测结果图像
            image_path = os.path.join(input_folder, f"pred_image_{i}_{j}.png")
            image = Image.open(image_path)

            # 将图像转换为NumPy数组
            image_array = np.array(image)

            # 计算当前图像的起始坐标
            x_offset = i * (crop_size - overlap)
            y_offset = j * (crop_size - overlap)

            # 将预测结果图像放入大图像对应位置
            merged_image[y_offset:y_offset+crop_size, x_offset:x_offset+crop_size, :] = image_array

    # 修改大图像颜色
    # 例如，将预测结果标记的颜色从红色改为蓝色
    merged_image[merged_image[:, :, 0] > 0] = [0, 0, 255]

    # 保存拼接后的大图像为TIFF格式
    driver = gdal.GetDriverByName("GTiff")
    output_dataset = driver.Create(output_file, width, height, 3, gdal.GDT_Byte)
    for i in range(3):
        output_band = output_dataset.GetRasterBand(i+1)
        output_band.WriteArray(merged_image[:,:,i])

    # 关闭数据集
    output_dataset = None

# 示例用法
input_folder = "E:/1_qjx_file/UNet_Demo/UNet_Demo/img/img_out"  # 预测结果图像所在文件夹路径
output_file = "E:/1_qjx_file/UNet_Demo/UNet_Demo/img/shandong_image.tif"  # 拼接后的大图像保存路径
crop_size = 512  # 裁剪后的图像大小
overlap = 64  # 重叠区域大小

merge_images(input_folder, output_file, crop_size, overlap)


