from A_clip_function import clip_subint_frb_null
import threading
import os
from os import path

rfi_list = ["p2p_RFI", "satellites_RFI", "birdies_RFI", "implusive_RFI", "narrowband_RFI"]

def process_data(burst, team, beam,rfi, input_npydir, subint_dir, out_dir, semaphore):
    """ 处理单个 FRB 事件 """
    with semaphore:  # 线程进入时占用一个名额，退出时自动释放
        clip = clip_subint_frb_null()
        clip.npy_subint_clip_frb_and_null(input_npydir, subint_dir, out_dir, burst, team,beam, rfi)

# 限制最大并发线程数为 32
max_concurrent_threads = 32
semaphore = threading.Semaphore(max_concurrent_threads)

threads = []
for team in range(7, 8):  # team5 - team8
    for burst in range(7, 8):  # frb01 - frb07
        for beam in range(1,8):
            subint_dir = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-25/team{team}/subint_params/burst{burst:02d}_subint.params"
            out_dir = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-25/team{team}/frb_null"

            for rfi in rfi_list:
                input_npydir = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-25/team{team}/beam7/team{team}_frb{burst:02d}_{rfi}_beam{beam:02d}.npy"
                
                if not os.path.exists(input_npydir):
                    print(f"Warning: 文件 {input_npydir} 不存在，跳过")
                    continue  # 如果文件不存在，则跳过

                thread = threading.Thread(target=process_data, args=(burst, team, beam,rfi, input_npydir, subint_dir, out_dir, semaphore))
                threads.append(thread)
                thread.start()

# 等待所有线程完成
for thread in threads:
    thread.join()

print("所有数据处理完成！")
