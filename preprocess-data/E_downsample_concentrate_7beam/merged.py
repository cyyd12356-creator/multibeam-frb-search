import os
import glob
import numpy as np
from collections import defaultdict
import re
from multiprocessing import Pool, cpu_count


def find_groups(input_dir):
    """扫描目录，按去掉 Mxx 的文件名分组"""
    npy_files = sorted(glob.glob(os.path.join(input_dir, "*.npy")))
    groups = defaultdict(list)
    for f in npy_files:
        base = os.path.basename(f)
        key = re.sub(r"M\d{2}", "M", base)   # 去掉 Mxx
        groups[key].append(f)
    return groups


def process_group_frb(args):
    """处理一个分组：排序、合并、保存"""
    key, files, output_dir = args

    if len(files) != 7:
        print(f"⚠️ 跳过 {key}，因为匹配到 {len(files)} 个文件，不是7个")
        return None

    # 按 Mxx 数字排序
    files = sorted(files, key=lambda x: int(re.search(r"M(\d{2})", os.path.basename(x)).group(1)))

    arrays = []
    beam_order = []
    for f in files:
        arr = np.load(f)   # (1,224,224)
        arrays.append(arr)
        beam_order.append(os.path.basename(f))

    merged = np.concatenate(arrays, axis=0)  # (7,224,224)

    # 输出文件名
    output_file = os.path.join(output_dir, key.replace("_frb.npy", "_7beam_frb.npy"))
    np.save(output_file, merged)

    # 保存 beam 顺序
    order_file = output_file.replace(".npy", "_beam_order.txt")
    with open(order_file, "w") as f:
        f.write("\n".join(beam_order))

    print(f"✅ 合并完成: {output_file}, shape={merged.shape}")
    return output_file


def process_group_null(args):
    """处理一个分组：排序、合并、保存"""
    key, files, output_dir = args

    if len(files) != 7:
        print(f"⚠️ 跳过 {key}，因为匹配到 {len(files)} 个文件，不是7个")
        return None

    # 按 Mxx 数字排序
    files = sorted(files, key=lambda x: int(re.search(r"M(\d{2})", os.path.basename(x)).group(1)))

    arrays = []
    beam_order = []
    for f in files:
        arr = np.load(f)   # (1,224,224)
        arrays.append(arr)
        beam_order.append(os.path.basename(f))

    merged = np.concatenate(arrays, axis=0)  # (7,224,224)

    # 输出文件名
    output_file = os.path.join(output_dir, key.replace("_null.npy", "_7beam_null.npy"))
    np.save(output_file, merged)

    # 保存 beam 顺序
    order_file = output_file.replace(".npy", "_beam_order.txt")
    with open(order_file, "w") as f:
        f.write("\n".join(beam_order))

    print(f"✅ 合并完成: {output_file}, shape={merged.shape}")
    return output_file


def merge_beam_files_multiprocess_frb(input_dir, output_dir, n_process=None):
    os.makedirs(output_dir, exist_ok=True)

    # 发现所有分组
    groups = find_groups(input_dir)
    print(f"共找到 {len(groups)} 个分组")

    # 参数准备
    tasks = [(key, files, output_dir) for key, files in groups.items()]

    # 启动多进程
    n_process = n_process or cpu_count()
    with Pool(processes=n_process) as pool:
        results = pool.map(process_group_frb, tasks)

    print("🎉 全部分组合并完成！")
    return results

def merge_beam_files_multiprocess_null(input_dir, output_dir, n_process=None):
    os.makedirs(output_dir, exist_ok=True)

    # 发现所有分组
    groups = find_groups(input_dir)
    print(f"共找到 {len(groups)} 个分组")

    # 参数准备
    tasks = [(key, files, output_dir) for key, files in groups.items()]

    # 启动多进程
    n_process = n_process or cpu_count()
    with Pool(processes=n_process) as pool:
        results = pool.map(process_group_null, tasks)

    print("🎉 全部分组合并完成！")
    return results


# ========== 调用示例 ==========
input_dir1 = "/DATA/yaoc/birdies/clip_dataset/DM1000_SNR7_frb"

output_dir = "/DATA/yaoc/birdies/A_multibeam"

input_dir6 = "/DATA/yaoc/birdies/A_multibeam"

merge_beam_files_multiprocess_frb(input_dir1, output_dir, n_process=14)  

merge_beam_files_multiprocess_null(input_dir6, output_dir, n_process=14)  
