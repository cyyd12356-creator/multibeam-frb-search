import os
import sys
import json
import pickle
import random
import torch
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix as sk_confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import random
from torch.nn.parallel import DataParallel
import os
import json
from grey_my_dataset_array_2GPU_ddp import MyDataset
import torch.nn.functional as F
import torch.distributed as dist
import multiprocessing
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import autocast, GradScaler


def is_main_process():
    # 获取当前进程的信息
    current_process = multiprocessing.current_process()
  
    # 获取主进程的ID
    main_process_id = os.getpid()
  
    # 判断当前进程是否为主进程
    if current_process.pid == main_process_id:
        return True
    else:
        return False

def reduce_value(value, average=True):
    world_size = 2
    

    with torch.no_grad():
        dist.all_reduce(value)
        if average:
            value /= world_size

        return value


def read_mix_data(val_rate:float ):
    """
    ========
    注意挂载位置
    ========
    """
    print("我要加载数据啦！")
    
    file_path="/data/Storage1/yaoc/A_1_1_1_5-4/beam7_224_dataset/SNR7_DM1000_3dimdataset/all_data_random/20000_19600_train"
    #file_path="/DATA/yaoc/A_A_Abeam1_model_beam7/dataset567/SNR_7_3dim_dataset/beam7_3dim_test/train"
    
    train_samples, val_samples, train_label, val_label = MyDataset.load_data_with_augmentation1(file_path,seed =42, sample_size = 19600, test_ratio = 0.2) 
   
    """
    file_path1="/home/yaoc/AAAAAAAAAAAAAAAAAAAA/grey_classify_float32_class/new_shfs_567_dataset/beam1_dataset"
    file_path2="/home/yaoc/AAAAAAAAAAAAAAAAAAAA/grey_classify_float32_class/real_data/storage1/20121102_clip"
    file_path3="/home/yaoc/AAAAAAAAAAAAAAAAAAAA/grey_classify_float32_class/real_data/storage1/20180301_clip"
    file_path4="/home/yaoc/AAAAAAAAAAAAAAAAAAAA/grey_classify_float32_class/real_data/storage1/20201124_clip"
    file_path5="/home/yaoc/AAAAAAAAAAAAAAAAAAAA/grey_classify_float32_class/real_data/storage1/neg_clip"
    
    data,label = MyDataset.load_data_with_augmentation2(file_path1,file_path2,file_path3,file_path4,file_path5) 
    """
    print("我的数据加载完啦！")
  
    
    
    
    #print("{} array were found in the dataset.".format(sum(every_class_num)))
    print("{} array for training.".format(len(train_samples)))
    print("{} array for validation.".format(len(val_samples)))
    assert len(train_samples) > 0, "number of training array must greater than 0."
    assert len(val_samples) > 0, "number of validation array must greater than 0."  
    
      
    #手动增加一个维度   
    #train_samples = np.expand_dims(train_samples, axis=0)
    #train_samples = np.repeat(train_samples, 3, axis=1)
    
   #val_samples = np.expand_dims(val_samples, axis=0)
    #val_samples = np.repeat(val_samples, 3, axis=1)
    
    #train_samples = torch.from_numpy(train_samples)
    
    #val_samples = torch.from_numpy(val_samples)        
            
    train_samples = torch.from_numpy(train_samples.astype(np.float32))
    val_samples = torch.from_numpy(val_samples.astype(np.float32) )
    
    return train_samples,val_samples,val_label,train_label
     
    

def train_one_epoch(model, optimizer, data_loader, device, epoch):
    model.train()
    loss_function = torch.nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler()

    mean_loss = torch.zeros(1).to(device)
    optimizer.zero_grad()
    previous_loss = None
    consecutive_nan_batches = 0

    if is_main_process():
        data_loader = tqdm(data_loader, file=sys.stdout)

    # 统计指标初始化
    total_correct = 0
    total_samples = 0
    all_preds = []
    all_labels = []

    for step, data in enumerate(data_loader):
        array, labels = data
        array = array.to(dtype=torch.float, device=device)
        labels = labels.to(dtype=torch.long, device=device)

        with torch.autocast(device_type="cuda"):
            pred = model(array)

            if torch.isnan(pred).any():
                print("NaNs detected in model output at step", step)
                consecutive_nan_batches += 1
                if consecutive_nan_batches > 3:
                    print("Too many consecutive NaN batches. Exiting early.")
                    break
                continue

            loss = loss_function(pred, labels)

        # 如果 loss 异常处理
        if not torch.isfinite(loss):
            print(f'WARNING: non-finite loss encountered at step {step}, skipping this batch.')
            if previous_loss is not None:
                loss = previous_loss
            else:
                loss = torch.rand(1).to(device)
            consecutive_nan_batches += 1
            if consecutive_nan_batches > 3:
                print("Too many consecutive NaN losses. Resetting optimizer and reducing learning rate.")
                for param_group in optimizer.param_groups:
                    param_group['lr'] *= 0.1
                optimizer.zero_grad()
                consecutive_nan_batches = 0
                continue
        else:
            previous_loss = loss
            consecutive_nan_batches = 0

        # 反向传播
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        # 同步 loss
        loss = reduce_value(loss, average=True)
        mean_loss = (mean_loss * step + loss.detach()) / (step + 1)

        # 统计训练准确率和其他指标
        preds = torch.argmax(pred, dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

        if is_main_process():
            data_loader.desc = "[epoch {}] mean loss {}".format(epoch, round(mean_loss.item(), 3))

    if device != torch.device("cpu"):
        torch.cuda.synchronize(device)

    if mean_loss.item() == 0:
        mean_loss = torch.rand(1).to(device)

    # 计算 precision, recall, f1
    train_acc = total_correct / total_samples
    train_precision = precision_score(all_labels, all_preds, average='binary', zero_division=0)
    train_recall = recall_score(all_labels, all_preds, average='binary', zero_division=0)
    train_f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0)
    print(f"Train Accuracy: {train_acc:.4f}, Precision: {train_precision:.4f}, Recall: {train_recall:.4f}, F1 Score: {train_f1:.4f}")
    return mean_loss.item(), train_acc, train_precision, train_recall, train_f1




@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()

    all_preds = []
    all_labels = []
    
    
    if is_main_process():
        data_loader = tqdm(data_loader, desc="Evaluating")

    for step, data in enumerate(data_loader):
        images, labels = data
        images = images.to(device)
        labels = labels.to(device)
        

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        


        
                
                
    # 转为 numpy 数组
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # 计算指标
    accuracy = (all_preds == all_labels).sum() / len(all_labels)
    precision = precision_score(all_labels, all_preds, average='binary', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='binary', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0)
    conf_matrix = sk_confusion_matrix(all_labels, all_preds, labels=[0, 1])
    print(f"Validation - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}")
    if device != torch.device("cpu"):
        torch.cuda.synchronize(device)

    return torch.tensor(conf_matrix), accuracy, precision, recall, f1