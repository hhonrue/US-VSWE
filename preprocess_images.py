"""
医疗图像白框裁剪预处理脚本
使用OpenCV检测并裁剪图像中的白色框区域
可用于外部验证和不同器官泛化性验证的数据预处理
"""

import cv2
import numpy as np
import os
import glob
from pathlib import Path


def crop_white_boxes(image_path, output_dir, threshold=210):
    """
    检测并裁剪图像中的白色框区域
    
    Args:
        image_path: 输入图像路径
        output_dir: 输出目录
        threshold: 二值化阈值（默认210，用于检测白色框）
    
    Returns:
        int: 成功裁剪的区域数量
    """
    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法读取图像: {image_path}")
        return 0
    
    # 转换为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 二值化处理，提取白色部分
    _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    
    # 查找轮廓
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取原始文件名（不含扩展名）
    base_name = Path(image_path).stem
    
    cropped_count = 0
    
    # 遍历所有轮廓
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 1000:  # 过滤小区域
            continue
            
        x, y, w, h = cv2.boundingRect(cnt)
        cropped = img[y:y+h, x:x+w]
        
        # 保存裁剪后的图像
        output_filename = f"{base_name}.jpg"
        output_path = os.path.join(output_dir, output_filename)
        
        if cv2.imwrite(output_path, cropped):
            cropped_count += 1
            print(f"已保存: {output_path} (尺寸: {w}x{h})")
        else:
            print(f"保存失败: {output_path}")
    
    return cropped_count


def process_folder(input_folder, output_folder, threshold=210):
    """
    处理文件夹中的所有图像，所有裁剪图像统一存到输出文件夹
    
    Args:
        input_folder: 输入文件夹路径
        output_folder: 输出文件夹路径
        threshold: 二值化阈值（默认210）
    
    Returns:
        tuple: (成功处理的图像数量, 总共裁剪出的区域数量)
    """
    print(f"\n处理文件夹: {input_folder}")
    print(f"输出文件夹: {output_folder}")
    
    # 支持的图像格式
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    
    # 获取所有图像文件
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_folder, ext)))
        image_files.extend(glob.glob(os.path.join(input_folder, ext.upper())))
    
    if not image_files:
        print(f"在 {input_folder} 中未找到图像文件")
        return 0, 0
    
    print(f"找到 {len(image_files)} 个图像文件")
    
    os.makedirs(output_folder, exist_ok=True)  # 确保输出目录存在
    
    total_processed = 0
    total_cropped = 0
    
    for image_path in image_files:
        print(f"\n处理: {os.path.basename(image_path)}")
        cropped_num = crop_white_boxes(image_path, output_folder, threshold)
        if cropped_num > 0:
            total_processed += 1
            total_cropped += cropped_num
    
    print(f"\n处理完成!")
    print(f"成功处理: {total_processed} 个图像")
    print(f"总共裁剪出: {total_cropped} 个区域")
    
    return total_processed, total_cropped


def preprocess_external_validation_data(base_dir, output_base, threshold=210):
    """
    预处理外部验证数据集
    
    Args:
        base_dir: 原始数据目录，应包含"弹性"和"灰阶"子文件夹
        output_base: 输出目录
        threshold: 二值化阈值
    """
    print("开始处理外部验证医疗图像白框裁剪...")
    print("=" * 50)
    
    # 处理弹性图像
    elastic_input = os.path.join(base_dir, "弹性")
    elastic_output = os.path.join(output_base, "弹性_裁剪")
    
    # 处理灰阶图像
    grayscale_input = os.path.join(base_dir, "灰阶")
    grayscale_output = os.path.join(output_base, "灰阶_裁剪")
    
    # 处理弹性图像
    if os.path.exists(elastic_input):
        process_folder(elastic_input, elastic_output, threshold)
    else:
        print(f"弹性图像文件夹不存在: {elastic_input}")
    
    # 处理灰阶图像
    if os.path.exists(grayscale_input):
        process_folder(grayscale_input, grayscale_output, threshold)
    else:
        print(f"灰阶图像文件夹不存在: {grayscale_input}")
    
    print("\n" + "=" * 50)
    print("所有处理完成!")


def preprocess_organ_validation_data(organ_data_dict, output_base, threshold=210):
    """
    预处理不同器官泛化性验证数据集
    
    Args:
        organ_data_dict: 器官数据字典，格式为 {organ_name: {'gray': path, 'elastic': path}}
        output_base: 输出基础目录
        threshold: 二值化阈值
    """
    print("开始处理不同器官泛化性验证医疗图像白框裁剪...")
    print("=" * 50)
    
    for organ_name, paths in organ_data_dict.items():
        print(f"\n处理器官: {organ_name}")
        
        # 处理灰阶图像
        if 'gray' in paths and os.path.exists(paths['gray']):
            gray_output = os.path.join(output_base, organ_name, "灰阶_裁剪")
            process_folder(paths['gray'], gray_output, threshold)
        else:
            print(f"  灰阶图像路径不存在: {paths.get('gray', 'N/A')}")
        
        # 处理弹性图像
        if 'elastic' in paths and os.path.exists(paths['elastic']):
            elastic_output = os.path.join(output_base, organ_name, "弹性_裁剪")
            process_folder(paths['elastic'], elastic_output, threshold)
        else:
            print(f"  弹性图像路径不存在: {paths.get('elastic', 'N/A')}")
    
    print("\n" + "=" * 50)
    print("所有处理完成!")


if __name__ == "__main__":
    # 示例：测试预处理功能
    print("=" * 50)
    print("医疗图像白框裁剪预处理脚本测试")
    print("=" * 50)
    
    # 测试路径（可根据实际情况修改）
    test_base_dir = "/root/autodl-tmp/医疗图像/datasets"
    test_output_base = "/root/autodl-tmp/医疗图像/cropped_images"
    
    # 检查测试路径是否存在
    if os.path.exists(test_base_dir):
        print(f"\n测试预处理功能...")
        preprocess_external_validation_data(test_base_dir, test_output_base, threshold=210)
    else:
        print(f"\n测试路径不存在: {test_base_dir}")
        print("请修改脚本中的路径或直接调用函数进行预处理")

