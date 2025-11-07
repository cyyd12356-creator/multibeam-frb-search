import os
import json
import torch
#from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from glob import glob
import numpy as np
import pylab
from torch.utils.tensorboard import SummaryWriter
import seaborn as sns
from sklearn.metrics import confusion_matrix
import re
import torch.nn as nn
import time
from efficientnet_pytorch import EfficientNet
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
import torch
import random
import torch.nn.functional as F

start = time.time()
# ------------------ 函数定义 ------------------
def remove_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict

def categorize(filename):
    fname = filename.lower()
    if "only" in fname:
        return "only_frb"
    elif "satellite" in fname:
        return "satellite_RFI"
    elif "narrowband" in fname:
        return "narrowband_RFI"
    # elif "birdies" in fname:
    #     return "birdies_RFI"
    elif "p2p" in fname:
        return "p2p_RFI"
    else:
        return "impulsive_RFI"

# ------------------ 模型定义 ------------------
class CustomEfficientNet(nn.Module):
    def __init__(self):
        super(CustomEfficientNet, self).__init__()

        self.beam_fusion = nn.Conv2d(in_channels=7, out_channels=1, kernel_size=1)
        self.base_model = EfficientNet.from_pretrained('efficientnet-b7')

        old_conv = self.base_model._conv_stem
        new_conv = nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(2, 2), bias=False)
        with torch.no_grad():
            new_conv.weight = nn.Parameter(old_conv.weight.mean(dim=1, keepdim=True))
        self.base_model._conv_stem = new_conv

        in_features = self.base_model._fc.in_features
        self.base_model._fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
        )

        self.extra_mlp = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        x = self.beam_fusion(x)
        x = self.base_model(x)
        x = self.extra_mlp(x)
        return x

    def load_weights(self, weight_path, device):
        state_dict = torch.load(weight_path, map_location=device)
        state_dict = remove_module_prefix(state_dict)
        self.load_state_dict(state_dict)

# ------------------ Dataset 定义 ------------------
class NpyDataset(Dataset):
    def __init__(self, npy_dir):
        self.filepaths = []
        self.labels = []
        for filename in os.listdir(npy_dir):
            if filename.endswith('.npy'):
                filepath = os.path.join(npy_dir, filename)
                label = 0 if 'null' in filename.lower() else 1
                self.filepaths.append(filepath)
                self.labels.append(label)

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        data = np.load(self.filepaths[idx]).astype(np.float32)  # (224,224,7)
        data = torch.from_numpy(data).permute(2, 0, 1)  # -> (7, 224, 224)
        label = self.labels[idx]
        return data.float(), label, os.path.basename(self.filepaths[idx])

# ------------------ 测试设置 ------------------
start = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 修改为你自己的路径
weight_path = "/DATA/yaoc/train_code/A_A_A_A_A_A_A_A_A_beam7_3dim/19600_SNR_DM1000_weights/nopredict_beam7_B7_74_trainacc_0.9989_valacc_0.8811_notransform.pth"
test_file_path = "/DATA/yaoc/data/beam7_224_dataset/SNR7_DM1000_3dimdataset/all_data_random/test"
json_path = '/DATA/yaoc/train_code/A_A_A_A_A_A_A_A_A_beam7_3dim/class_indices.json'

# 加载类索引
with open(json_path, "r") as f:
    class_indict = json.load(f)
print("类别索引:", class_indict)

# 模型加载
model = CustomEfficientNet().to(device)
model.load_weights(weight_path, device)
model.eval()
# 固定随机种子
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# 加载测试数据
dataset = NpyDataset(test_file_path)
# 计算每个类别的权重（类别越少，权重越大）
# class_counts = np.bincount(dataset.labels)   # [num_null, num_frb]
# class_weights = 1. / class_counts
# sample_weights = [class_weights[label] for label in dataset.labels]

# # 构造采样器
# sampler = WeightedRandomSampler(
#     weights=sample_weights,
#     num_samples=len(dataset),  # 一轮迭代采样的数量
#     replacement=True           # 允许重复采样，保证平衡
# )
# #dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4)
# dataloader = DataLoader(dataset, batch_size=16, sampler=sampler, num_workers=4)
# 找出 frb(null=0, frb=1) 的索引




frb_indices = [i for i, lbl in enumerate(dataset.labels) if lbl == 1]
null_indices = [i for i, lbl in enumerate(dataset.labels) if lbl == 0]

# 从 null 里随机抽取与 frb 一样多的样本
np.random.seed(42)  # 保证复现
null_indices_sampled = np.random.choice(null_indices, size=len(frb_indices)+119, replace=False)
print(len(frb_indices))
# 合并索引，形成新的平衡数据集
balanced_indices = np.concatenate([frb_indices, null_indices_sampled])

from torch.utils.data import Subset
balanced_dataset = Subset(dataset, balanced_indices)

# DataLoader（不用 WeightedRandomSampler 了）
dataloader = DataLoader(balanced_dataset, batch_size=16, shuffle=True, num_workers=4)
# dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4)
# ------------------ 推理与统计 ------------------
tp, tn, fp, fn = 0, 0, 0, 0
incorrect_samples = []
all_preds, all_labels = [], []

# label=1统计
correct_label1 = 0
total_label1 = 0

# 按类别统计
category_stats = {
    "only_frb": {"correct": 0, "total": 0},
    "satellite_RFI": {"correct": 0, "total": 0},
    "narrowband_RFI": {"correct": 0, "total": 0},
    # "birdies_RFI": {"correct": 0, "total": 0},
    "impulsive_RFI": {"correct": 0, "total": 0},
    "p2p_RFI": {"correct": 0, "total": 0}
}

category_precision_stats = {
    "only_frb": {"correct": 0, "pred_total": 0},
    "satellite_RFI": {"correct": 0, "pred_total": 0},
    "narrowband_RFI": {"correct": 0, "pred_total": 0},
    # "birdies_RFI": {"correct": 0, "pred_total": 0},
    "impulsive_RFI": {"correct": 0, "pred_total": 0},
    "p2p_RFI": {"correct": 0, "pred_total": 0},
}

with torch.no_grad():
    for batch_data, batch_labels, batch_filenames in tqdm(dataloader):
        batch_data = batch_data.to(device)
        outputs = model(batch_data)
        preds = torch.argmax(F.softmax(outputs, dim=1), dim=1).cpu()
        batch_labels = batch_labels.cpu()

        all_preds.extend(preds.numpy())
        all_labels.extend(batch_labels.numpy())

        for i in range(len(preds)):
            pred = preds[i].item()
            label = batch_labels[i].item()
            fname = batch_filenames[i]
            category = categorize(fname)

            # Recall: 正确预测 / 全部正样本
            if label == 1:
                total_label1 += 1
                if pred == 1:
                    correct_label1 += 1
                    category_stats[category]["correct"] += 1
                category_stats[category]["total"] += 1

            # Precision: 正确预测 / 所有预测为正
            if pred == 1:
                category_precision_stats[category]["pred_total"] += 1
                if label == 1:
                    category_precision_stats[category]["correct"] += 1

            # 错误样本记录
            if pred != label:
                incorrect_samples.append((fname, pred, label))

        del batch_data, outputs
        torch.cuda.empty_cache()

# ------------------ 结果分析 ------------------
cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
label1_recall = correct_label1 / total_label1 if total_label1 > 0 else 0

# ------------------ 保存结果 ------------------
# with open("error_beam7_RFI.txt", "w") as f:
#     for fname, pred, label in incorrect_samples:
#         f.write(f"{fname}\tPredicted: {pred}\tTrue: {label}\n")

# with open("category_recall_stats.txt", "w") as f:
#     f.write(f"Overall label=1 recall (FRB类): {label1_recall:.4f} ({correct_label1}/{total_label1})\n\n")
#     for category, stats in category_stats.items():
#         total = stats["total"]
#         correct = stats["correct"]
#         rate = correct / total if total > 0 else 0
#         f.write(f"{category:20s} => Recall: {rate:.4f} ({correct}/{total})\n")

# 打印结果
print("\n=== Overall Evaluation ===")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1_score:.4f}")
print(f"Label=1 Recall (FRB类): {label1_recall:.4f} ({correct_label1}/{total_label1})")

print("\n FRB类各类型文件预测效率（召回率 Recall 和 准确率 Precision）:")
# with open("category_recall_stats.txt", "w") as f:
#     f.write(f"Overall FRB Recall (label=1): {label1_recall:.4f} ({correct_label1}/{total_label1})\n\n")
#     f.write(f"{'Category':20s} {'Recall':>10s} {'(correct/total)':>20s}    {'Precision':>10s} {'(correct/pred)':>20s}\n")

#     for category in category_stats:
#         rec_total = category_stats[category]["total"]
#         rec_correct = category_stats[category]["correct"]
#         recall = rec_correct / rec_total if rec_total > 0 else 0

#         pred_total = category_precision_stats[category]["pred_total"]
#         pred_correct = category_precision_stats[category]["correct"]
#         precision = pred_correct / pred_total if pred_total > 0 else 0

#         print(f"{category:20s} Recall: {recall:.4f} ({rec_correct}/{rec_total})    "
#               f"Precision: {precision:.4f} ({pred_correct}/{pred_total})")

#         f.write(f"{category:20s} {recall:10.4f} ({rec_correct:4d}/{rec_total:4d})    "
#                 f"{precision:10.4f} ({pred_correct:4d}/{pred_total:4d})\n")
# 混淆矩阵可视化
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted Negative', 'Predicted Positive'], 
            yticklabels=['Actual Negative', 'Actual Positive'],
            annot_kws={"size":12},
            cbar=False)
#plt.xlabel('Predicted Label')
#plt.ylabel('True Label')
#plt.title('Confusion Matrix')
#plt.savefig("beam7_10-11confusion_matrix1.pdf", format='pdf', bbox_inches="tight")
plt.close()

# 打印耗时
print(f"\nTotal Time: {time.time() - start:.2f} seconds")