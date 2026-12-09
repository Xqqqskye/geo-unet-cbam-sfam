import os

from PIL import Image
from tqdm import tqdm

from unet import Unet
from utils.utils_metrics import compute_mIoU, show_results

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score


# 计算混淆矩阵
def compute_confusion_matrix(gt_dir, pred_dir, image_ids, num_classes):
    y_true = []
    y_pred = []

    for image_id in image_ids:
        gt_path = os.path.join(gt_dir, image_id + ".png")
        pred_path = os.path.join(pred_dir, image_id + ".png")

        gt_image = Image.open(gt_path)
        pred_image = Image.open(pred_path)

        gt_label = np.array(gt_image)
        pred_label = np.array(pred_image)

        y_true.extend(gt_label.flatten())
        y_pred.extend(pred_label.flatten())

    conf_mat = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    return conf_mat

# 计算F1-score
def compute_f1_score(conf_mat):
    num_classes = len(conf_mat)
    f1_scores = []
    for i in range(num_classes):
        tp = conf_mat[i, i]
        fp = np.sum(conf_mat[:, i]) - tp
        fn = np.sum(conf_mat[i, :]) - tp
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
        f1_scores.append(f1)
    return f1_scores




'''
进行指标评估需要注意以下几点：
1、该文件生成的图为灰度图，因为值比较小，按照JPG形式的图看是没有显示效果的，所以看到近似全黑的图是正常的。
2、该文件计算的是验证集的miou，当前该库将测试集当作验证集使用，不单独划分测试集
3、仅有按照VOC格式数据训练的模型可以利用这个文件进行miou的计算。
'''
if __name__ == "__main__":
    #---------------------------------------------------------------------------#
    #   miou_mode用于指定该文件运行时计算的内容
    #   miou_mode为0代表整个miou计算流程，包括获得预测结果、计算miou。
    #   miou_mode为1代表仅仅获得预测结果。
    #   miou_mode为2代表仅仅计算miou。
    #---------------------------------------------------------------------------#
    miou_mode       = 0
    #------------------------------#
    #   分类个数+1、如2+1
    #------------------------------#
    num_classes     = 2
    #--------------------------------------------#
    #   区分的种类，和json_to_dataset里面的一样
    #--------------------------------------------#
    name_classes    = ["background", "building"]
    # name_classes    = ["_background_","cat","dog"]
    #-------------------------------------------------------#
    #   指向VOC数据集所在的文件夹
    #   默认指向根目录下的VOC数据集
    #-------------------------------------------------------#
    VOCdevkit_path  = 'VOCdevkit'

    image_ids       = open(os.path.join(VOCdevkit_path, "VOC2007/ImageSets/Segmentation/val.txt"),'r').read().splitlines() 
    gt_dir          = os.path.join(VOCdevkit_path, "VOC2007/SegmentationClass/")
    miou_out_path   = "miou_out"
    pred_dir        = os.path.join(miou_out_path, 'detection-results')

    if miou_mode == 0 or miou_mode == 1:
        if not os.path.exists(pred_dir):
            os.makedirs(pred_dir)
            
        print("Load model.")
        unet = Unet()
        print("Load model done.")

        print("Get predict result.")
        for image_id in tqdm(image_ids):
            image_path  = os.path.join(VOCdevkit_path, "VOC2007/JPEGImages/"+image_id+".jpg")
            image       = Image.open(image_path)
            image       = unet.get_miou_png(image)
            image.save(os.path.join(pred_dir, image_id + ".png"))
        print("Get predict result done.")

    if miou_mode == 0 or miou_mode == 2:
        print("Get miou.")
        hist, IoUs, PA_Recall, Precision = compute_mIoU(gt_dir, pred_dir, image_ids, num_classes, name_classes)  # 执行计算mIoU的函数
        print("Get miou done.")
        show_results(miou_out_path, hist, IoUs, PA_Recall, Precision, name_classes)

        print("Get confusion matrix.")
        conf_mat = compute_confusion_matrix(gt_dir, pred_dir, image_ids, num_classes)
        print("Confusion matrix:")
        print(conf_mat)

        print("Get F1-score.")
        f1_scores = compute_f1_score(conf_mat)
        print("F1-scores:", f1_scores)



def compute_kappa(gt_dir, pred_dir, image_ids):
    gt_labels = []
    pred_labels = []


    for image_id in image_ids:
        gt_path = os.path.join(gt_dir, image_id + ".png")
        pred_path = os.path.join(pred_dir, image_id + ".png")

        gt_image = Image.open(gt_path)
        pred_image = Image.open(pred_path)

        gt_label = np.array(gt_image)
        pred_label = np.array(pred_image)

        gt_labels.extend(gt_label.flatten())
        pred_labels.extend(pred_label.flatten())

    kappa = cohen_kappa_score(gt_labels, pred_labels)
    return kappa

if miou_mode == 0 or miou_mode == 2:
    print("Get kappa.")
    kappa = compute_kappa(gt_dir, pred_dir, image_ids)
    print("Kappa:", kappa)
