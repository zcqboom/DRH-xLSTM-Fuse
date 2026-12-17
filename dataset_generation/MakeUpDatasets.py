import os
import sys

import cv2
import argparse
import numpy as np
from tqdm import tqdm
from PIL import Image, ImageChops

def Resize(input):
    width, height = 256, 256
    img = input.resize((width, height), Image.Resampling.LANCZOS)
    return img

def mask1(input):
    img = input.convert('RGB')
    for x in range(img.width):
        for y in range(img.height):
            data = img.getpixel((x, y))
            if data[0] + data[1] + data[2] != 0:
                img.putpixel((x, y), (255, 255, 255))
    return img

def mask2(input):
    img = input.convert('RGB')
    for x in range(img.width):
        for y in range(img.height):
            data = img.getpixel((x, y))
            if data[0] + data[1] + data[2] == 0:
                img.putpixel((x, y), (255, 255, 255))
            else:
                img.putpixel((x, y), (0, 0, 0))
    return img

def GaussianBlur(input):
    five_level_blur = []
    out1 = Image.fromarray(cv2.GaussianBlur(np.array(input), (7, 7), 2))
    out2 = Image.fromarray(cv2.GaussianBlur(np.array(out1), (7, 7), 2))
    out3 = Image.fromarray(cv2.GaussianBlur(np.array(out2), (7, 7), 2))
    out4 = Image.fromarray(cv2.GaussianBlur(np.array(out3), (7, 7), 2))
    out5 = Image.fromarray(cv2.GaussianBlur(np.array(out4), (7, 7), 2))
    five_level_blur.append(out1)
    #five_level_blur.append(out2)
    five_level_blur.append(out3)
    #five_level_blur.append(out4)
    five_level_blur.append(out5)
    return five_level_blur

def Generate(input_path1, input_path2, mode='train'):  # mode=0 train mode=1 test
    result_root1 = os.path.join(os.getcwd(), 'MFFdatasets', mode, 'sourceA\\')  # 5个模糊度5张
    result_root2 = os.path.join(os.getcwd(), 'MFFdatasets', mode, 'sourceB\\')  # 5个模糊度5张
    result_root3 = os.path.join(os.getcwd(), 'MFFdatasets', mode, 'decisionmap\\')  # 决策图保存1张
    result_root4 = os.path.join(os.getcwd(), 'MFFdatasets', mode, 'groundtruth\\')  # 真实图保存1张
    # Synthesized_imgA保存路径
    save_rootA_1 = result_root1 + input_path1[-15:-4]
    # Synthesized_imgB保存路径
    save_rootB_1 = result_root2 + input_path1[-15:-4]
    # 蒙版保存路径
    save_rootC_1 = result_root3 + input_path1[-15:-4]
    # 原图保存路径
    save_rootD_1 = result_root4 + input_path1[-15:-4]
    Original_img = Image.open(input_path1)
    Original_img = Resize(Original_img)
    Ground_img = Image.open(input_path2)
    Ground_img = Resize(Ground_img)
    five_level_blur_list = GaussianBlur(Original_img)
    Mask1_img = mask1(Ground_img)
    Mask2_img = mask2(Ground_img)

    for Blurred_img in five_level_blur_list:
        Part_image_positive_1 = ImageChops.multiply(Original_img, Mask1_img)
        Part_image_positive_2 = ImageChops.multiply(Blurred_img, Mask2_img)
        Part_image_negative_1 = ImageChops.multiply(Blurred_img, Mask1_img)
        Part_image_negative_2 = ImageChops.multiply(Original_img, Mask2_img)
        Synthesized_imgA = ImageChops.add(Part_image_positive_1,Part_image_positive_2)
        Synthesized_imgB = ImageChops.add(Part_image_negative_1,Part_image_negative_2)
        Synthesized_imgA.save(save_rootA_1 + '_' + str(five_level_blur_list.index(Blurred_img)) + '.jpg')
        Synthesized_imgB.save(save_rootB_1 + '_' + str(five_level_blur_list.index(Blurred_img)) + '.jpg')
        Mask1_img.save(save_rootC_1 + '_' + str(five_level_blur_list.index(Blurred_img)) + '.png')
        Original_img.save(save_rootD_1 + '_' + str(five_level_blur_list.index(Blurred_img)) + '.jpg')

def DirCheck():
    if os.path.exists('MFFdatasets') is False:
        os.makedirs('MFFdatasets')

    if os.path.exists('MFFdatasets/train') is False:
        os.makedirs('MFFdatasets/train')
    if os.path.exists('MFFdatasets/train/sourceA') is False:
        os.makedirs('MFFdatasets/train/sourceA')
    if os.path.exists('MFFdatasets/train/sourceB') is False:
        os.makedirs('MFFdatasets/train/sourceB')
    if os.path.exists('MFFdatasets/train/decisionmap') is False:
        os.makedirs('MFFdatasets/train/decisionmap')
    if os.path.exists('MFFdatasets/train/groundtruth') is False:
        os.makedirs('MFFdatasets/train/groundtruth')

    if os.path.exists('MFFdatasets/validate') is False:
        os.makedirs('MFFdatasets/validate')
    if os.path.exists('MFFdatasets/validate/sourceA') is False:
        os.makedirs('MFFdatasets/validate/sourceA')
    if os.path.exists('MFFdatasets/validate/sourceB') is False:
        os.makedirs('MFFdatasets/validate/sourceB')
    if os.path.exists('MFFdatasets/validate/decisionmap') is False:
        os.makedirs('MFFdatasets/validate/decisionmap')
    if os.path.exists('MFFdatasets/validate/groundtruth') is False:
        os.makedirs('MFFdatasets/validate/groundtruth')


def main(conifg):
    data_root = 'VOCdevkit/VOC2012'
    DirCheck()
    Ground_list_name = [i for i in os.listdir(os.path.join(data_root, 'SegmentationObject')) if i.endswith('png')]
    Ground_list = [os.path.join(data_root, 'SegmentationObject', i) for i in Ground_list_name]
    Original_list = [os.path.join(data_root, 'JPEGImages', i.split('.')[0] + '.jpg') for i in Ground_list_name]

    for i in tqdm(range(int(config.sp), int(config.ep)), file=sys.stdout):
        if i <= int(len(Ground_list) * 0.9):  # 0.9就是 (训练：测试)=(9：1)
            Generate(Original_list[i], Ground_list[i], 'train')
            # print('finish no.', i + 1, 'for train Datasets')
        else:
            Generate(Original_list[i], Ground_list[i], 'validate')
            # print('finish no.', i + 1, 'for test Datasets')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sp', type=str, default='0')
    parser.add_argument('--ep', type=str, default='0')
    config = parser.parse_args()
    main(config)
