import os
import math
import argparse
import torch
from torch.utils.data import DataLoader
import torch.optim as optim
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import os
import torch
import glob
from torch.utils.tensorboard import SummaryWriter

from torchvision import transforms
import torch.optim.lr_scheduler as lr_scheduler
import torch.distributed as dist
#from model import efficientnet_b0 as create_model
from grey_my_dataset_array_2GPU_ddp import MyDataset
from grey_array_data_utils_2GPU_ddp import read_mix_data, train_one_epoch, evaluate
from torch import multiprocessing as mp
from torch.utils.data import BatchSampler
import tempfile
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import autocast, GradScaler
import os
from efficientnet_pytorch import EfficientNet
from collections import deque
import os

# 提前停止参数
early_stopping_patience = 10  # 允许多少个 epoch 没有提升
best_acc = 0.0  # 记录最高 accuracy
epochs_no_improve = 0  # 计数多少个 epoch 没有提升


#os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def init_distributed_mode(args):
    # 如果是多机多卡的机器，WORLD_SIZE代表使用的机器数，RANK对应第几台机器
    # 如果是单机多卡的机器，WORLD_SIZE代表有几块GPU，RANK和LOCAL_RANK代表第几块GPU

    #def init_distributed_mode(args):
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
        
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.gpu = args.rank % torch.cuda.device_count()
        
    else:
        print('Not using distributed mode')
        args.distributed = False
        return

    args.distributed = True

    device=torch.cuda.set_device(args.gpu)

    #args.dist_backend = 'nccl'  # 通信后端，nvidia GPU推荐使用NCCL
    args.dist_backend = 'gloo'  # 通信后端，nvidia GPU推荐使用NCCL
    #args.dist_backend = 'gloo'  # 通信后端，nvidia GPU推荐使用NCCL
    dist.init_process_group(backend=args.dist_backend, init_method='env://')
    #dist.barrier()
    dist.barrier()

def gather_metrics(tensor):
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= dist.get_world_size()
    


def main(args):
    
    global best_acc, epochs_no_improve  # 声明全局变量

    #dist.init_process_group(backend='gloo')
    #首先判断有没有可用的GPU
    if torch.cuda.is_available() is False:
        raise EnvironmentError("not find GPU device for training.")

    
    init_distributed_mode(args=args)
    #dist.init_process_group(backend='gloo')
    
    rank = args.rank
    
    device = torch.device(args.device)
    args.lr *= args.world_size   #学习率要根据并行GPU的数量倍增

    # 在第一个进程中打印信息，并实例化tensorboard
    if args.rank == 0:  
        print(args)
        print('Start Tensorboard with "tensorboard --logdir=runs", view at http://localhost:6006/')
        tb_writer = SummaryWriter()
        if os.path.exists("/DATA/yaoc/yaoc_all_cp_data/A_A_A_A_A_A_A_A_A_6-1_3dim/19600_SNR_DM1000_weights") is False:
            os.makedirs("/DATA/yaoc/yaoc_all_cp_data/A_A_A_A_A_A_A_A_A_6-1_3dim/19600_SNR_DM1000_weights")
        

    train_samples,val_samples,val_label,train_label=read_mix_data(0.2)

  
    
    data_transform = {
        "train":transforms.Compose([
                                   #transforms.ToPILImage,
                                   #transforms.Resize((256, 256)),
                                    #transforms.RandomCrop((224, 224)),
                                   #transforms.RandomRotation(degrees=15),
                                   #transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor(),
                                   #transforms.Normalize([0.485], [0.229])
                                   ]),
            
                               
        
        "val": transforms.Compose([#transforms.ToPILImage,
                                   #transforms.Resize((256, 256)),
                                    #transforms.RandomCrop((224, 224)),
                                   transforms.ToTensor(),
                                   #transforms.Normalize([0.485], [0.229])
                                    ])
        }
    
    
    
    train_dataset = MyDataset(train_samples,train_label,transform=data_transform["train"])
    print(train_dataset)
    val_dataset = MyDataset(val_samples,val_label,transform=data_transform["val"])
    print(val_dataset)
    

    batch_size=32
    
    
    #给每个rank对应的进程分配训练的样本索引  
    train_sampler = DistributedSampler(train_dataset)
    val_sampler = DistributedSampler(val_dataset)
    # 将样本索引每batch_size个元素组成一个list
    train_batch_sampler = BatchSampler(train_sampler, batch_size, drop_last=True)

    train_loader = DataLoader(train_dataset,
                                               # batch_size=4,
                                                batch_sampler=train_batch_sampler,
                                                #shuffle=False,
                                                pin_memory=True,
                                                #num_workers=2,
                                                collate_fn=train_dataset.collate_fn)
                                                
                                                
    val_loader = DataLoader(val_dataset,
                                                #batch_size=4,
                                                sampler=val_sampler,
                                                #shuffle=False,
                                                pin_memory=True,
                                               # num_workers=2,
                                                collate_fn=val_dataset.collate_fn
                                                )                                               

    print(np.shape(train_samples))   
    
    
    class ExtendedEfficientNet(nn.Module):
        def __init__(self):
            super(ExtendedEfficientNet, self).__init__()
            
            # 新增：将7个波束通道融合成1通道（也可以改成3通道）
            self.beam_fusion = nn.Conv2d(in_channels=7, out_channels=1, kernel_size=1)

            # 加载预训练 EfficientNet-B0
            self.base_model = EfficientNet.from_pretrained('efficientnet-b7')

            # 修改 EfficientNet 的输入层，从3通道 -> 1通道
            old_conv = self.base_model._conv_stem
            new_conv = nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(2, 2), bias=False)
            with torch.no_grad():
                new_conv.weight = nn.Parameter(old_conv.weight.mean(dim=1, keepdim=True))  # 均值初始化
            self.base_model._conv_stem = new_conv

            # 修改 EfficientNet 的输出层 _fc
            in_features = self.base_model._fc.in_features
            self.base_model._fc = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(0.5),
            )

            # 额外的 MLP 层（分类）
            self.extra_mlp = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(256, 2)
            )

        def forward(self, x):
            # x: (B, 1, 224, 224, 7)
            x = x.squeeze(1)            # -> (B, 224, 224, 7)
            x = x.permute(0, 3, 1, 2)   # -> (B, 7, 224, 224)

            x = self.beam_fusion(x)     # -> (B, 1, 224, 224)

            x = self.base_model(x)      # EfficientNet
            x = self.extra_mlp(x)       # 分类
            return x


    

    # 实例化模型
    model = ExtendedEfficientNet().to(device)

  
    
    ###在训练是多进程时，保存的模型权重会包含module的标记，要删掉这部分
    def remove_module_prefix(state_dict):
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        return new_state_dict

 
    
        # 只训练额外的 MLP 层（可选）
    for param in model.base_model.parameters():
        param.requires_grad = True
        
    for param in model.base_model._fc.parameters():
        param.requires_grad = True
        
    #for param in model.extra_mlp.parameters():
      #  param.requires_grad = True
       
        
        
    #模型并行
    #model = nn.DataParallel(model.cuda(), device_ids=[0,1], output_device=[0])





    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).to(device)
    
    #转为DDP模型
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
    
    
    pg = [p for p in model.parameters()]
    optimizer = optim.SGD(pg, lr=args.lr, momentum=0.9, weight_decay=1E-4)
    #optimizer = optim.Adam(pg, lr=args.lr, weight_decay=1E-4)
    # Scheduler https://arxiv.org/pdf/1812.01187.pdf
    lf = lambda x: ((1 + math.cos(x * math.pi / args.epochs)) / 2) * (1 - args.lrf) + args.lrf  # cosine
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    
                    # 初始化最优 loss 和早停计数器
    best_loss = 1
    epochs_no_improve = 0
    early_stopping_patience = 10  # 设定早停 patience，比如 10 个 epoch

    
   # best_acc =0.0
   # beat_rank = torch.tensor(0, device=device) 
    for epoch in range(args.epochs):
        # train
        train_sampler.set_epoch(epoch) 
        train_mean_loss, train_acc, train_precision, train_recall, train_f1_score = train_one_epoch(
            model=model.to(device),
            optimizer=optimizer,
            data_loader=train_loader,
            device=device,
            epoch=epoch
            )

        scheduler.step()

        
        print("接下来要进行验证了   ")
        
        
        
        
        
        conf_matrix, val_acc, val_precision, val_recall, val_f1 = evaluate(model, val_loader, device)

        if rank == 0:
            
            tb_writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)

            tb_writer.add_scalar("train/loss", train_mean_loss, epoch)
            tb_writer.add_scalar("train/accuracy", train_acc, epoch)
            tb_writer.add_scalar("train/precision", train_precision, epoch)
            tb_writer.add_scalar("train/recall", train_recall, epoch)
            tb_writer.add_scalar("train/f1_score", train_f1_score, epoch)
            
            
            tb_writer.add_scalar("val/accuracy", val_acc, epoch)
            tb_writer.add_scalar("val/precision", val_precision, epoch)
            tb_writer.add_scalar("val/recall", val_recall, epoch)
            tb_writer.add_scalar("val/f1_score", val_f1, epoch)

            
           
            # 在外部提前定义保存最近5个模型的路径队列


            # 最近模型保存目录
            recent_model_dir = "/DATA/yaoc/yaoc_all_cp_data/A_A_A_A_A_A_A_A_A_6-1_3dim/19600_SNR_DM1000_weights"
            os.makedirs(recent_model_dir, exist_ok=True)  # 确保路径存在

            # 保存本轮模型
            recent_model_path = os.path.join(recent_model_dir, f"nopredict_beam7_B7_{epoch}_trainacc_{round(train_acc,4)}_valacc_{round(val_acc, 4)}_notransform.pth")
            torch.save(model.state_dict(), recent_model_path)
            
           
            # 提前停止判断逻辑（可选保留）
            if train_mean_loss < best_loss:
                best_loss = train_mean_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                print(f"No improvement in val loss for {epochs_no_improve} epochs")

            if epochs_no_improve >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch}. Best validation loss: {round(best_loss, 6)} accuracy {round(val_acc, 6)}")
                break

    # 销毁进程组
    dist.destroy_process_group()
    
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=500)
    #parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--lrf', type=float, default=0.001)

    parser.add_argument('--syncBN', type=bool, default=True)
    
    #parser.add_argument('--data-path', type=str,
                       # default="/DATA/yaoc/A_A_Abeam1_model_beam7/dataset567/A_train_test")

    
    parser.add_argument('--weights', type=str, default='/DATA/yaoc/A_A_Abeam1_model_beam7/efficientnetb0.pth',help='initial weights path')
    parser.add_argument('--freeze-layers', type=bool, default=False)
    # 不要改该参数，系统会自动分配
    parser.add_argument('--device', default='cuda', help='device id (i.e. 0 or 0,1 or cpu)')
    # 开启的进程数(注意不是线程),不用设置该参数，会根据nproc_per_node自动设置
    parser.add_argument('--world-size', default=2, type=int,
                     help='number of distributed processes')
    
    parser.add_argument('--dist-url', default='env://', help='url used to set up distributed training')
    opt = parser.parse_args()

    main(opt)
    
