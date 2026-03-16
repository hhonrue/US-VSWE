# 导入必要的库
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from utils import YoungModulusPredictionDatasetFromCSV
from utils import YoungModulusLightning
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from utils import Pix2PixLightning
from torch.utils.data import ConcatDataset
# 设置随机种子以确保可重复性
pl.seed_everything(42)
from utils import MedicalImageDataset

def train_organ_model(organ_name, csv_path, pretrained_path=None, max_epochs=300, batch_size=32, 
                      learning_rate=2e-4, num_workers=4):
    """
    训练单个器官的模型
    
    Args:
        organ_name: 器官名称（如'肝', '胰腺'等）
        csv_path: CSV文件路径
        pretrained_path: 预训练模型路径
        max_epochs: 最大训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        num_workers: DataLoader工作进程数
    """
    print("=" * 80)
    print(f"开始训练 {organ_name} 模型")
    print("=" * 80)
    
    # 创建训练和验证数据集
    train_dataset = MedicalImageDataset(
        csv_path=csv_path,
        img_size=(256, 256),
        augment=True,
        multi_scale_training=False,
        split='train'
    )
    
    val_dataset = MedicalImageDataset(
        csv_path=csv_path,
        img_size=(256, 256),
        augment=False,  # 验证时不使用增强
        multi_scale_training=False,  # 验证时使用固定尺寸
        split='test'
    )
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")

    
    if len(train_dataset) == 0:
        print(f"⚠️ 警告: {organ_name} 训练集为空，跳过训练")
        return None
    
    if len(val_dataset) == 0:
        print(f"⚠️ 警告: {organ_name} 验证集为空，使用训练集的20%作为验证集")
        val_size = max(1, int(len(train_dataset) * 0.2))
        train_size = len(train_dataset) - val_size
        train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
        
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    if pretrained_path is None:
        pretrained_path = '/root/autodl-tmp/医疗图像/pretrained_models/map2sat_随机初始化.pth'
    
    model = Pix2PixLightning(
        learning_rate=learning_rate,
        pretrained_path=pretrained_path
    )
    
    # 创建回调函数
    checkpoint_callback = ModelCheckpoint(
        dirpath=f'./model_checkpoints/{organ_name}_pix2pix',
        filename=f'{organ_name}-{{epoch:02d}}-{{val_loss:.4f}}',
        monitor='val_loss',
        mode='min',
        save_top_k=20,
        save_last=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=20,
        mode='min',
        verbose=True
    )
    

    
    # 创建训练器
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        callbacks=[checkpoint_callback, early_stop_callback],
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        precision=16 if torch.cuda.is_available() else 32,
        gradient_clip_val=1.0,
    )
    
    # 开始训练
    print(f"\n开始训练 {organ_name} 模型...")
    trainer.fit(model, train_loader, val_loader)
    
    print(f"\n✅ {organ_name} 模型训练完成!")
    print(f"最佳模型保存在: {checkpoint_callback.best_model_path}")
    
    return model, checkpoint_callback.best_model_path


import os

def keep_only_specific_ckpt(folder_path, keep_filename):
    """
    在指定目录下，只保留 keep_filename 对应的 ckpt 文件，删除其它 ckpt 文件。
    
    :param folder_path: 字符串，目录路径
    :param keep_filename: 字符串，需要保留的 ckpt 文件名称
    """
    # 列出目录下所有文件
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        # 检查是否是 .ckpt 文件
        if filename != keep_filename:
            # 删除其它 .ckpt 文件
            os.remove(file_path)
            print(f"已删除: {filename}")

    print(f"保留文件: {keep_filename}")


# # 使用示例
# folder = "/root/autodl-tmp/医疗图像/model_checkpoints/颌下腺_pix2pix"
# keep = "颌下腺-epoch=287-val_loss=0.0223.ckpt"

# keep_only_specific_ckpt(folder, keep)


def train_organ_youngs_modulus(organ_name, csv_path, pix2pix_checkpoint_path, 
                                max_epochs=200, batch_size=16, learning_rate=0.001, 
                                num_workers=4):
    """
    Train Young's modulus prediction model for a specific organ.

    Args:
        organ_name (str): Name of the organ (e.g., 'Liver', 'Pancreas').
        csv_path (str): Path to the CSV file containing the dataset.
        pix2pix_checkpoint_path (str): Path to the best pix2pix model checkpoint for this organ.
        max_epochs (int): Maximum number of training epochs.
        batch_size (int): Batch size for training and validation.
        learning_rate (float): Learning rate for the optimizer.
        num_workers (int): Number of workers for the DataLoader.

    Returns:
        ym_model: Trained Young's modulus prediction model.
        best_model_path: Path to the saved best model checkpoint.
    """
    print("=" * 80)
    print(f"Starting training for {organ_name} Young's modulus prediction model")
    print("=" * 80)


    # Create training and validation datasets
    train_dataset = YoungModulusPredictionDatasetFromCSV(
        csv_path=csv_path,
        img_size=(256, 256),
        split='train'
    )

    val_dataset = YoungModulusPredictionDatasetFromCSV(
        csv_path=csv_path,
        img_size=(256, 256),
        split='test'
    )

    print(f"Training set size: {len(train_dataset)}")
    print(f"Validation set size: {len(val_dataset)}")
    if len(train_dataset) == 0:
        print(f"⚠️ Warning: {organ_name} training set is empty, skipping training.")
        return None, None

    if len(val_dataset) == 0:
        print(f"⚠️ Warning: {organ_name} validation set is empty, using 20% of training set as validation.")
        val_size = max(1, int(len(train_dataset) * 0.2))
        train_size = len(train_dataset) - val_size
        from torch.utils.data import random_split
        train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
        
    # Create DataLoader for training and validation sets
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    # Create model (using the organ-specific pix2pix model as pre-trained)
    task_weights = {'emean': 1.0, 'emin': 1.0, 'emax': 1.0}

    ym_model = YoungModulusLightning(
        learning_rate=learning_rate,
        pretrained_path=pix2pix_checkpoint_path,
        task_weights=task_weights
    )

    print(f"Model parameters: {sum(p.numel() for p in ym_model.parameters()):,}")

    # Create callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=f'model_checkpoints/youngs_modulus_{organ_name}',
        filename=f'ym-{organ_name}-{{epoch:02d}}-{{val_loss:.4f}}',
        save_top_k=15,
        monitor='val_loss',
        mode='min'
    )

    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=20,
        mode='min'
    )

    # Create the trainer
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        callbacks=[checkpoint_callback, early_stop_callback],
        accelerator='auto',
        devices=1,
        gradient_clip_val=1.0
    )

    # Start training
    print("\nStarting training...")
    trainer.fit(ym_model, train_loader, val_loader)

    print(f"\n✅ {organ_name} Young's modulus prediction model training completed!")
    print(f"   Best model saved to: {checkpoint_callback.best_model_path}")

    return ym_model, checkpoint_callback.best_model_path



