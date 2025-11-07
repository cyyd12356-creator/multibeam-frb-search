import torch
from torch.utils.data import Dataset

import numpy as np
import os
from glob import glob
import json
import time
from PIL import Image
import random
from scipy.interpolate import interp2d
from sklearn.model_selection import train_test_split

from collections import defaultdict

from concurrent.futures import ProcessPoolExecutor
from typing import Tuple





class MyDataset(Dataset):
    def __init__(self, data,label,transform=None) -> None:
        # path = "/home/yaoc/successful_model/data_set"
        self.data, self.label = data,label
        self.transform = transform
        #if self.transform:
            #self.data = self.transform(self.data)
        

        
    def __len__(self):
        return len(self.data)
    
 

    def load_selected_from_file(args):
        fn, indices = args
        arr = np.load(fn)
        if arr.shape == (224, 224, 7):
            arr = arr[np.newaxis, ...]
        return arr[indices]

    def load_data_with_augmentation1(
            dir_path1: str,
            seed: int = 42,
            sample_size: int = 20000,
            test_ratio: float = 0.2
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

        cache_name = f"SNR13_data_seed{seed}_size{sample_size}.npz"
        if os.path.exists(cache_name):
            print(f"检测到缓存文件 {cache_name}，正在加载...")
            npzfile = np.load(cache_name)
            X_train = npzfile['X_train']
            X_val = npzfile['X_val']
            y_train = npzfile['y_train']
            y_val = npzfile['y_val']
            print(f"缓存加载完成，训练样本数：{len(X_train)}，验证样本数：{len(X_val)}")
            return X_train, X_val, y_train, y_val

        np.random.seed(seed)
        start = time.time()
        class_names = sorted(os.listdir(dir_path1))

        all_data = []
        all_label = []
        label_dict = {}

        for label_idx, class_name in enumerate(class_names):
            class_path = os.path.join(dir_path1, class_name)
            fns = sorted(glob(f"{class_path}/*.npy"))
            sample_pool = []

            for fn in fns:
                arr = np.load(fn, mmap_mode='r')
                print(f"加载文件 {fn}，形状：{arr.shape}")
                if arr.shape == (224, 224, 7):
                    arr = arr[np.newaxis, ...]  # 转为 (1, 224, 224, 7)
                sample_pool.extend([(fn, i) for i in range(arr.shape[0])])

            if len(sample_pool) < sample_size:
                raise ValueError(f"[{class_name}] 样本不足 {sample_size} 个（实际 {len(sample_pool)}）")

            selected_tuples = np.random.choice(len(sample_pool), sample_size, replace=False)
            selected_tuples = [sample_pool[i] for i in selected_tuples]

            file_to_indices = defaultdict(list)
            for fn, idx in selected_tuples:
                file_to_indices[fn].append(idx)

            # ✅ 使用多进程加载数据
            with ProcessPoolExecutor() as executor:
                selected_data = list(executor.map(MyDataset.load_selected_from_file, file_to_indices.items()))

            np_data = np.concatenate(selected_data, axis=0).astype(np.float32)
            assert np_data.shape[0] == sample_size, f"[{class_name}] 实际加载 {np_data.shape[0]} 不等于期望 {sample_size}"

            # 标签
            if class_name == 'frb':
                np_label = np.ones(sample_size)
                label_dict[class_name] = 1
            elif class_name == 'null':
                np_label = np.zeros(sample_size)
                label_dict[class_name] = 0
            else:
                raise ValueError(f"未知类别：{class_name}（仅支持 frb / null）")

            all_data.append(np_data)
            all_label.append(np_label)
            print(f"[{class_name}] 加载完毕，样本数：{np_data.shape[0]}")

        # 合并所有类别数据
        np_all_data = np.concatenate(all_data, axis=0)
        np_all_label = np.concatenate(all_label, axis=0)
        print(f"全部加载完成，总样本数：{np_all_data.shape[0]}")

        # 划分训练/验证集
        X_train, X_val, y_train, y_val = train_test_split(
            np_all_data, np_all_label,
            test_size=test_ratio,
            random_state=seed,
            shuffle=True,
            stratify=np_all_label
        )

        # 缓存保存
        np.savez_compressed(cache_name, X_train=X_train, X_val=X_val, y_train=y_train, y_val=y_val)
        print(f"缓存已保存为 {cache_name}")

        # 保存类别映射
        class_indices = dict((str(v), k) for k, v in label_dict.items())
        with open('class_indices.json', 'w') as f:
            json.dump(class_indices, f, indent=4)

        print(f"训练样本数：{len(X_train)}，验证样本数：{len(X_val)}")
        print(f"总耗时：{time.time() - start:.2f} 秒")

        return X_train, X_val, y_train, y_val

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    def load_data_with_augmentation12(dir_path1: str, seed: int = 42, sample_size: int = 70000, test_ratio: float = 0.2):
        cache_name = f"cached_data_seed{seed}_size{sample_size}.npz"
        if os.path.exists(cache_name):
            print(f"检测到缓存文件 {cache_name}，正在加载...")
            npzfile = np.load(cache_name)
            X_train = npzfile['X_train']
            X_val = npzfile['X_val']
            y_train = npzfile['y_train']
            y_val = npzfile['y_val']
            print(f"缓存加载完成，训练样本数：{len(X_train)}，验证样本数：{len(X_val)}")
            return X_train, X_val, y_train, y_val

        np.random.seed(seed)
        start = time.time()
        class_names = sorted(os.listdir(dir_path1))

        all_data = []
        all_label = []
        label_dict = {}

        for label_idx, class_name in enumerate(class_names):
            class_path = os.path.join(dir_path1, class_name)
            fns = sorted(glob(f"{class_path}/*.npy"))
            sample_pool = []

            for fn in fns:
                arr = np.load(fn, mmap_mode='r')
                if arr.shape == (224, 224, 7):
                    arr = arr[np.newaxis, ...]  # 统一为 (N, 224, 224, 7)
                sample_pool.extend([(fn, i) for i in range(arr.shape[0])])

            if len(sample_pool) < sample_size:
                raise ValueError(f"[{class_name}] 样本不足 {sample_size} 个（实际 {len(sample_pool)}）")

            # 随机选取 sample_size 个样本（不重复）
            selected_tuples = np.random.choice(len(sample_pool), sample_size, replace=False)
            selected_tuples = [sample_pool[i] for i in selected_tuples]

            file_to_indices = defaultdict(list)
            for fn, idx in selected_tuples:
                file_to_indices[fn].append(idx)

            selected_data = []
            for fn, indices in file_to_indices.items():
                arr = np.load(fn)
                if arr.shape == (224, 224, 7):
                    arr = arr[np.newaxis, ...]
                selected = arr[indices]
                selected_data.append(selected)

            np_data = np.concatenate(selected_data, axis=0).astype(np.float32)
            assert np_data.shape[0] == sample_size, f"[{class_name}] 实际加载 {np_data.shape[0]} 不等于期望 {sample_size}"

            # 标签
            if class_name == 'frb':
                np_label = np.ones(sample_size)
                label_dict[class_name] = 1
            elif class_name == 'null':
                np_label = np.zeros(sample_size)
                label_dict[class_name] = 0
            else:
                raise ValueError(f"未知类别：{class_name}（仅支持 frb / null）")

            all_data.append(np_data)
            all_label.append(np_label)
            print(f"[{class_name}] 加载完毕，样本数：{np_data.shape[0]}")

        # 合并所有类别数据
        np_all_data = np.concatenate(all_data, axis=0)
        np_all_label = np.concatenate(all_label, axis=0)

        print(f"全部加载完成，总样本数：{np_all_data.shape[0]}")

        # 划分训练/验证集
        X_train, X_val, y_train, y_val = train_test_split(
            np_all_data, np_all_label,
            test_size=test_ratio,
            random_state=seed,
            shuffle=True,
            stratify=np_all_label
        )

        # 缓存保存
        np.savez_compressed(cache_name, X_train=X_train, X_val=X_val, y_train=y_train, y_val=y_val)
        print(f"缓存已保存为 {cache_name}")

        # 保存类别映射
        class_indices = dict((str(v), k) for k, v in label_dict.items())
        with open('class_indices.json', 'w') as f:
            json.dump(class_indices, f, indent=4)

        print(f"训练样本数：{len(X_train)}，验证样本数：{len(X_val)}")
        print(f"总耗时：{time.time() - start:.2f} 秒")

        return X_train, X_val, y_train, y_val




            
            
            
            
            
            
            
            
            
        
        
        
        
        
        
        
        
        
        
    def load_data_with_augmentation121(dir_path1: str, seed: int = 42, sample_size: int = 140000, test_ratio: float = 0.2):
        np.random.seed(seed)
        start = time.time()
        cn1 = sorted(os.listdir(dir_path1))

        all_data = []
        all_label = []
        label_dict = {}

        for i, c in enumerate(cn1):
            data = []
            c_path = os.path.join(dir_path1, c)
            fns = sorted(glob(f"{c_path}/*.npy"))

            for fn in fns:
                dataset = np.load(fn, allow_pickle=True)

                if dataset.shape == (224, 224,7):
                    dataset = np.expand_dims(dataset, axis=0)

                if dataset.shape[0] > sample_size:
                    indices = np.random.choice(dataset.shape[0], sample_size, replace=False)
                    dataset = dataset[indices]
                print(np.shape(dataset))
                data.append(dataset)

            if len(data) == 0:
                continue

            np_data = np.concatenate(data)
            np_data = np_data.astype(np.float32)

            if c == 'frb':
                np_label = np.ones(np_data.shape[0])
                label_dict[c] = 1
            elif c == 'null':
                np_label = np.zeros(np_data.shape[0])
                label_dict[c] = 0
            else:
                raise ValueError(f"{c} should be frb or null!")

            all_data.append(np_data)
            all_label.append(np_label)

        if len(all_data) == 0:
            raise ValueError("未加载到任何数据，请检查数据路径和文件。")

        np_all_data = np.concatenate(all_data)
        np_all_label = np.concatenate(all_label)
        print(f"数据加载完成，样本总数：{len(np_all_data)}")
        print(f"数据形状：{np_all_data.shape}, 标签形状：{np_all_label.shape}")
        # 划分训练集和测试集（打乱+随机）
        X_train, X_val, y_train, y_val = train_test_split(
            np_all_data, np_all_label, 
            test_size=test_ratio, 
            random_state=seed, 
            shuffle=True, 
            stratify=np_all_label  # 保证类别分布一致
        )

        # 保存类别字典为 JSON 文件
        class_indices = dict((str(v), k) for k, v in label_dict.items())
        with open('class_indices.json', 'w') as json_file:
            json.dump(class_indices, json_file, indent=4)

        end = time.time()
        print(f"数据处理耗时：{end - start:.2f} 秒")

        return X_train, X_val, y_train, y_val


    """    
   # @staticmethod
    def load_data_with_augmentation1(dir_path1: str , seed: int = 42):
        
        
        np.random.seed(seed)
        start = time.time()
        cn1= os.listdir(dir_path1)
        
        all_data = []
        all_label = []
        label_dict = {}
        
        sample_size = 149000
        
       #target_shape = (4096,64 )
        
        for i, c in enumerate(cn1):
            data = []
            c_path = os.path.join(dir_path1, c)  # /home/yaoc/successful_model/data_set/frb
            fns = glob(f"{c_path}/*.npy")
            
            for fn in fns:
                dataset = np.load(fn, allow_pickle=True)
                
                if dataset.shape == (224, 224):
                    dataset = np.expand_dims(dataset, axis=0)
                
                if dataset.shape[0] > sample_size:
                    indices = np.random.choice(dataset.shape[0], sample_size, replace=False)
                    dataset = dataset[indices]
                print(np.shape(dataset))
                
                
                
                
                print(np.shape(dataset))
                # 数据增强：对每个样本进行裁剪和填充
                #dataset = np.array([MyDataset.clip_and_fill(sample) for sample in dataset])
                
                data.append(dataset)
                
            if len(data) == 0:  # 如果没有数据则跳过
                continue 
            
            np_data = np.concatenate(data)
            
            #shape=np_data.shape
            #dataset= np.unpackbits(np_data)
            
            #np_data = dataset.reshape(shape[0],shape[1],shape[2]*8)
            #print(np.shape(np_data))
            #dataset= np.array([MyDataset.clip_and_fill(sample) for sample in np_data])
            dataset= np.array( np_data)
            
            print(np.shape(dataset))
            np_data = dataset.astype(np.float32)
            
            if c == 'frb':
                np_label = np.ones(np_data.shape[0])
                label_dict[c] = 1
            elif c == 'null':
                np_label = np.zeros(np_data.shape[0])
                label_dict[c] = 0
            else:
                raise ValueError(f"{c} should be frb or null!")
            
            all_data.append(np_data)
            all_label.append(np_label)
        
        if len(all_data) == 0:  # 检查是否有数据加载
            raise ValueError("未加载到任何数据，请检查数据路径和文件。")
        
        
        np_all_data = np.concatenate(all_data)
        np_all_label = np.concatenate(all_label)


        
    
        indices = list(range(len(np_all_data)))
        np.random.shuffle(indices)
        
        
        
        sample_size = 149000
        # 取随机10个样本
        chosen_indices = np.random.choice(indices, size=sample_size, replace=False)
    
    
        # 将字典存储为 JSON 文件
        class_indices = dict((str(v), k) for k, v in label_dict.items())
        json_str = json.dumps(class_indices, indent=4)

        with open('class_indices.json', 'w') as json_file:
            json_file.write(json_str)
            
        end = time.time()
        
        print(f"the spend time is {end-start}")
        
        #return np_all_data[indices],np_all_label[indices]
        return np_all_data[chosen_indices],np_all_label[chosen_indices]
    """






    """

    @staticmethod
    def load_data_with_augmentation1(dir_path1: str, seed: int = 42, sample_size: int = 20000):
        np.random.seed(seed)
        start = time.time()
        cn1 = os.listdir(dir_path1)

        all_data = []
        all_label = []
        label_dict = {}

        # 每个类别需要采样的数量（这里假设均匀抽样）
        per_class_sample = sample_size // 2  # 只有 frb 和 null 两类

        for c in cn1:
            c_path = os.path.join(dir_path1, c)
            fns = glob(f"{c_path}/*.npy")
            np.random.shuffle(fns)

            collected_data = []
            total_collected = 0

            for fn in fns:
                dataset = np.load(fn, allow_pickle=True)

                # 如果是 (224, 224)，加通道维
                if dataset.shape == (224, 224):
                    dataset = np.expand_dims(dataset, axis=0)

                # 随机选择其中一部分样本
                remaining = per_class_sample - total_collected
                if dataset.shape[0] > remaining:
                    indices = np.random.choice(dataset.shape[0], remaining, replace=False)
                    dataset = dataset[indices]
                # 否则全部加进去

                collected_data.append(dataset)
                total_collected += dataset.shape[0]

                if total_collected >= per_class_sample:
                    break

            if total_collected == 0:
                continue

            np_data = np.concatenate(collected_data)
            np_data = np_data.astype(np.float32)

            if c == 'frb':
                np_label = np.ones(np_data.shape[0])
                label_dict[c] = 1
            elif c == 'null':
                np_label = np.zeros(np_data.shape[0])
                label_dict[c] = 0
            else:
                raise ValueError(f"{c} should be frb or null!")

            all_data.append(np_data)
            all_label.append(np_label)

        if len(all_data) == 0:
            raise ValueError("未加载到任何数据，请检查数据路径和文件。")

        np_all_data = np.concatenate(all_data)
        np_all_label = np.concatenate(all_label)

        # 保存类别索引字典
        class_indices = dict((str(v), k) for k, v in label_dict.items())
        with open('class_indices.json', 'w') as json_file:
            json.dump(class_indices, json_file, indent=4)

        end = time.time()
        print(f"the spend time is {end-start:.2f}s")

        return np_all_data, np_all_label




    """


























        
    def load_data_with_augmentation2(dir_path1: str,dir_path2: str,dir_path3: str,dir_path4: str,dir_path5: str):
        start = time.time()
        
        cn1= os.listdir(dir_path1)
        cn2= os.listdir(dir_path2)
        cn3= os.listdir(dir_path3)
        cn4= os.listdir(dir_path4)
        cn5= os.listdir(dir_path5)
        all_data = []
        all_label = []
        label_dict = {}
        
        sample_size = 10000
        
        target_shape = (4096,64 )
        
        for i, c in enumerate(cn1):
            data = []
            c_path = os.path.join(dir_path1, c)  # /home/yaoc/successful_model/data_set/frb
            fns = glob(f"{c_path}/*.npy")
            
            for fn in fns:
                dataset = np.load(fn, allow_pickle=True)
                
                if dataset.shape[0] > sample_size:
                    indices = np.random.choice(dataset.shape[0], sample_size, replace=False)
                    dataset = dataset[indices]
                print(np.shape(dataset))
                # 数据增强：对每个样本进行裁剪和填充
                dataset = np.array([MyDataset.clip_and_fill(sample) for sample in dataset])
                data.append(dataset)
            
            if len(data) == 0:  # 如果没有数据则跳过
                continue 
            
            np_data = np.concatenate(data)
            
            
            if c == 'frb':
                np_label = np.ones(np_data.shape[0])
                label_dict[c] = 1
            elif c == 'null':
                np_label = np.zeros(np_data.shape[0])
                label_dict[c] = 0
            else:
                raise ValueError(f"{c} should be frb or null!")
            
            all_data.append(np_data)
            all_label.append(np_label)
        
        if len(all_data) == 0:  # 检查是否有数据加载
            raise ValueError("未加载到任何数据，请检查数据路径和文件。")
        
        
        
        
        #第二个目录
        for i, c in enumerate(cn2):
            data = []
            c_path2 = os.path.join(dir_path2, c)  # /home/yaoc/successful_model/data_set/frb
            fns = glob(f"{c_path2}/*.npy")
            
            for fn in fns:
                dataset = np.load(fn, allow_pickle=True)
                dataset= np.expand_dims(dataset, axis=0)
                if dataset.shape[0] > sample_size:
                    indices = np.random.choice(dataset.shape[0], sample_size, replace=False)
                    dataset = dataset[indices]
                    
                print(np.shape(dataset))
                # 数据增强：对每个样本进行裁剪和填充
                dataset = np.array([MyDataset.clip_and_fill(sample, target_shape) for sample in dataset])
                dataset = np.array([MyDataset.real_clip_and_fill(sample, target_shape) for sample in dataset])
                data.append(dataset)
            
            if len(data) == 0:  # 如果没有数据则跳过
                continue 
            
            np_data = np.concatenate(data)
            
            np_label = np.ones(np_data.shape[0])
            label_dict[c] = 1
            
            all_data.append(np_data)
            all_label.append(np_label)
        
        if len(all_data) == 0:  # 检查是否有数据加载
            raise ValueError("未加载到任何数据，请检查数据路径和文件。")
        
        
        
        #第三个目录
        for i, c in enumerate(cn3):
            data = []
            c_path3 = os.path.join(dir_path3, c)  # /home/yaoc/successful_model/data_set/frb
            fns = glob(f"{c_path3}/*.npy")
            
            for fn in fns:
                dataset = np.load(fn, allow_pickle=True)
                dataset= np.expand_dims(dataset, axis=0)
                if dataset.shape[0] > sample_size:
                    indices = np.random.choice(dataset.shape[0], sample_size, replace=False)
                    dataset = dataset[indices]
                    
                print(np.shape(dataset))
                # 数据增强：对每个样本进行裁剪和填充
                dataset = np.array([MyDataset.clip_and_fill(sample, target_shape) for sample in dataset])
                dataset = np.array([MyDataset.real_clip_and_fill(sample, target_shape) for sample in dataset])
                data.append(dataset)
            
            if len(data) == 0:  # 如果没有数据则跳过
                continue 
            
            np_data = np.concatenate(data)
            
            np_label = np.ones(np_data.shape[0])
            label_dict[c] = 1
            
            all_data.append(np_data)
            all_label.append(np_label)
        
        if len(all_data) == 0:  # 检查是否有数据加载
            raise ValueError("未加载到任何数据，请检查数据路径和文件。")
        
        
        
        #第四个目录
        for i, c in enumerate(cn4):
            data = []
            c_path4 = os.path.join(dir_path4, c)  # /home/yaoc/successful_model/data_set/frb
            fns = glob(f"{c_path4}/*.npy")
            
            for fn in fns:
                dataset = np.load(fn, allow_pickle=True)
                dataset= np.expand_dims(dataset, axis=0)
                if dataset.shape[0] > sample_size:
                    indices = np.random.choice(dataset.shape[0], sample_size, replace=False)
                    dataset = dataset[indices]
                    
                print(np.shape(dataset))
                # 数据增强：对每个样本进行裁剪和填充
                dataset = np.array([MyDataset.clip_and_fill(sample, target_shape) for sample in dataset])
                dataset = np.array([MyDataset.real_clip_and_fill(sample, target_shape) for sample in dataset])
                data.append(dataset)
            
            if len(data) == 0:  # 如果没有数据则跳过
                continue 
            
            np_data = np.concatenate(data)
            
            
            np_label = np.ones(np_data.shape[0])
            label_dict[c] = 1
            
            
            all_data.append(np_data)
            all_label.append(np_label)
        
        
        
        
        
        #第五个目录
        for i, c in enumerate(cn5):
            data = []
            c_path5 = os.path.join(dir_path5, c)  # /home/yaoc/successful_model/data_set/frb
            fns = glob(f"{c_path5}/*.npy")
            
            for fn in fns:
                dataset = np.load(fn, allow_pickle=True)
                dataset= np.expand_dims(dataset, axis=0)
                if dataset.shape[0] > sample_size:
                    indices = np.random.choice(dataset.shape[0], sample_size, replace=False)
                    dataset = dataset[indices]
                    
                print(np.shape(dataset))
                # 数据增强：对每个样本进行裁剪和填充
                dataset = np.array([MyDataset.clip_and_fill(sample, target_shape) for sample in dataset])
                dataset = np.array([MyDataset.real_clip_and_fill(sample, target_shape) for sample in dataset])
                data.append(dataset)
            
            if len(data) == 0:  # 如果没有数据则跳过
                continue 
            
            np_data = np.concatenate(data)
            
            
            np_label = np.zeros(np_data.shape[0])
            label_dict[c] = 0
            
            
            all_data.append(np_data)
            all_label.append(np_label)
        
        if len(all_data) == 0:  # 检查是否有数据加载
            raise ValueError("未加载到任何数据，请检查数据路径和文件。")
        
        
        #shape=all_data.shape
        #bit1_data=np.unpackbits(all_data)
        #data = bit1_data.reshape(shape[0],shape[1],shape[2]*8)  

        
        np_all_data = np.concatenate(all_data)
        np_all_label = np.concatenate(all_label)
        
        indices = list(range(len(np_all_data)))
        np.random.shuffle(indices)
        
        sample_size = 10000
        chosen_indices = np.random.choice(indices, size=sample_size, replace=False)
        
        # 将字典存储为 JSON 文件
        class_indices = dict((str(v), k) for k, v in label_dict.items())
        json_str = json.dumps(class_indices, indent=4)

        with open('class_indices.json', 'w') as json_file:
            json_file.write(json_str)
        
        end = time.time()
        
        print(f"the spend time is {end-start}")
        
        return np_all_data[chosen_indices], np_all_label[chosen_indices]


    
    def __getitem__(self, key):
        return self.data[key], self.label[key]
    
    
    @staticmethod
    def collate_fn(batch):
        
        
        
        data = [item[0] for item in batch]
        labels = [item[1] for item in batch]

        # 检查data是否已经是Tensor类型
        if isinstance(data[0], torch.Tensor):
            data = torch.stack(data, dim=0)
        else:
            # 将data元素转换为Tensor类型
            data = [torch.as_tensor(item, dtype=torch.float32) for item in data]
            data = torch.stack(data, dim=0)

        labels = torch.tensor(labels, dtype=torch.float32)
        
        return data, labels

        