from A_sf_npy_class import  sf_npy
import os
import concurrent.futures



sf_npy_data=sf_npy()
for k in range(9,13):
    input_dir = f"/DATA/yaoc/fast_other_data/team{k}/sf"
    output_dir = f"/DATA/yaoc/fast_other_data/team{k}/npy"

    def process_file(i, j):
       
        input_filename1 = f"frb{j:02d}_only_frb_beam{i:02d}.sf"
        output_filename1 = f"other_team{k}_frb{j:02d}_only_frb_beam{i:02d}.npy"
        
        # 确保输入文件存在，避免报错
        input_path1 = os.path.join(input_dir, input_filename1)
        if not os.path.exists(input_path1):
            print(f"Warning: {input_path1} not found, skipping...")
            return
        
        
        print(f"Processing {input_filename1} -> {output_filename1}")
        
        sf_npy_data.read_single_sf_save_1bit_npy(input_dir, output_dir, input_filename1, output_filename1)
        
    # 设定最大线程数
    max_workers = 64 # 根据 CPU 核心数调整，例如 8 核 CPU 可设 8 线程

    # 使用多线程
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for i in range(1, 20):
            for j in range(1, 20):
                futures.append(executor.submit(process_file, i, j))
        
        # 等待所有任务完成
        concurrent.futures.wait(futures)

    print("所有文件处理完成！")




#把所有的.sf文件进行去数据转为1bit npy文件     /frb_test_satellites_RFI_beam19.sf
""" 
input_dir = "/data/Storage1/yaoc/A_same_distribution_dataset/test_dataset"
output_dir = "/data/Storage1/yaoc/A_same_distribution_dataset/test_dataset/npy"

for filename in os.listdir(input_dir):
    if filename.endswith('.sf'):
        input_filename = filename
        output_filename = os.path.splitext(filename)[0] + ".npy"
        #保存npy, 先不unpackbits
       # sf_npy_data.read_single_sf_save_1bit_npy(input_dir, output_dir, input_filename, output_filename)
        sf_npy_data.read_single_sf_save_npy(input_dir, output_dir, input_filename, output_filename)
        
        
        
"""
#单进程运行
"""
rfi1 = "birdies"
rfi2 = "p2p"
rfi3 = "narrowband"
rfi4 = "satellites"
rfi5 = "implusive"
for i in range(1,20):
    for j in range(1,20):
        
        input_dir = "/data/Storage1/yaoc/A_1-7-19_50frb_200tlen_same_distribution_simulate_data/params"
        output_dir = "/data/Storage1/yaoc/A_1-7-19_50frb_200tlen_same_distribution_simulate_data/sf-npy"

        input_filename1 = f"frb{j:02d}_{rfi1}_RFI_beam{i:02d}.sf"
        output_filename1 = f"frb{j:02d}_{rfi1}_RFI_beam{i:02d}.npy"
        
        input_filename2 = f"frb{j:02d}_{rfi2}_RFI_beam{i:02d}.sf"
        output_filename2 = f"frb{j:02d}_{rfi2}_RFI_beam{i:02d}.npy"
        
        input_filename3 = f"frb{j:02d}_{rfi3}_RFI_beam{i:02d}.sf"
        output_filename3 = f"frb{j:02d}_{rfi3}_RFI_beam{i:02d}.npy"
        
        input_filename4 = f"frb{j:02d}_{rfi4}_RFI_beam{i:02d}.sf"
        output_filename4 = f"frb{j:02d}_{rfi4}_RFI_beam{i:02d}.npy"
        
        input_filename5 = f"frb{j:02d}_{rfi5}_RFI_beam{i:02d}.sf"
        output_filename5 = f"frb{j:02d}_{rfi5}_RFI_beam{i:02d}.npy"
        
        sf_npy_data.read_single_sf_save_npy(input_dir, output_dir, input_filename1, output_filename1)
        sf_npy_data.read_single_sf_save_npy(input_dir, output_dir, input_filename2, output_filename2)
        sf_npy_data.read_single_sf_save_npy(input_dir, output_dir, input_filename3, output_filename3)
        sf_npy_data.read_single_sf_save_npy(input_dir, output_dir, input_filename4, output_filename4)
        sf_npy_data.read_single_sf_save_npy(input_dir, output_dir, input_filename5, output_filename5)
 
for i in range(1,20):
    for j in range(1,20):
        
        input_dir = "/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team1/sf"
        output_dir = "/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team1/npy"
       # output_dir1 = "/data/Storage1/yaoc/A_567_dataset_only_frb_no_RFI_7-91/bit1-npy"

        input_filename1 = f"frb{j:02d}_only_frb_beam{i:02d}.sf"
        output_filename1 = f"frb{j:02d}_only_frb_beam{i:02d}.npy"
       # input_filename2 = f"frb{j:02d}_only_frb_beam{i:02d}.sf"
       # output_filename2 = f"frb{j:02d}_only_frb_1bit_beam{i:02d}.npy"
        
        #sf_npy_data.read_single_sf_save_npy(input_dir, output_dir, input_filename1, output_filename1)
        sf_npy_data.read_single_sf_save_1bit_npy(input_dir, output_dir, input_filename1, output_filename1)
        
"""         
        
        
#多线程运行  
"""    
import concurrent.futures
import os

rfi1 = "birdies"
rfi2 = "p2p"
rfi3 = "narrowband"
rfi4 = "satellites"
rfi5 = "implusive"

sf_npy_data=sf_npy()
for k in range(5,9):
    input_dir = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-25/team{k}/sf"
    output_dir = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-25/team{k}/npy"

    def process_file(i, j):
       
        input_filename1 = f"frb{j:02d}_{rfi1}_RFI_beam{i:02d}.sf"
        output_filename1 = f"team{k}_frb{j:02d}_{rfi1}_RFI_beam{i:02d}.npy"
        input_filename2 = f"frb{j:02d}_{rfi2}_RFI_beam{i:02d}.sf"
        output_filename2 = f"team{k}_frb{j:02d}_{rfi2}_RFI_beam{i:02d}.npy"
        input_filename3 = f"frb{j:02d}_{rfi3}_RFI_beam{i:02d}.sf"
        output_filename3 = f"team{k}_frb{j:02d}_{rfi3}_RFI_beam{i:02d}.npy"
        input_filename4 = f"frb{j:02d}_{rfi4}_RFI_beam{i:02d}.sf"
        output_filename4 = f"team{k}_frb{j:02d}_{rfi4}_RFI_beam{i:02d}.npy"
        input_filename5 = f"frb{j:02d}_{rfi5}_RFI_beam{i:02d}.sf"
        output_filename5 = f"team{k}_frb{j:02d}_{rfi5}_RFI_beam{i:02d}.npy"
        # 确保输入文件存在，避免报错
        input_path1 = os.path.join(input_dir, input_filename1)
        if not os.path.exists(input_path1):
            print(f"Warning: {input_path1} not found, skipping...")
            return
        input_path2 = os.path.join(input_dir, input_filename2)
        if not os.path.exists(input_path2):
            print(f"Warning: {input_path2} not found, skipping...")
            return
        input_path3 = os.path.join(input_dir, input_filename3)
        if not os.path.exists(input_path3):
            print(f"Warning: {input_path3} not found, skipping...")
            return
        input_path4 = os.path.join(input_dir, input_filename4)
        if not os.path.exists(input_path4):
            print(f"Warning: {input_path4} not found, skipping...")
            return
        input_path5 = os.path.join(input_dir, input_filename5)
        if not os.path.exists(input_path5):
            print(f"Warning: {input_path5} not found, skipping...")
            return
        
        print(f"Processing {input_filename1} -> {output_filename1}")
        print(f"Processing {input_filename2} -> {output_filename2}")
        print(f"Processing {input_filename3} -> {output_filename3}")
        print(f"Processing {input_filename4} -> {output_filename4}")
        print(f"Processing {input_filename5} -> {output_filename5}")
        sf_npy_data.read_single_sf_save_1bit_npy(input_dir, output_dir, input_filename1, output_filename1)
        sf_npy_data.read_single_sf_save_1bit_npy(input_dir, output_dir, input_filename2, output_filename2)
        sf_npy_data.read_single_sf_save_1bit_npy(input_dir, output_dir, input_filename3, output_filename3)
        sf_npy_data.read_single_sf_save_1bit_npy(input_dir, output_dir, input_filename4, output_filename4)
        sf_npy_data.read_single_sf_save_1bit_npy(input_dir, output_dir, input_filename5, output_filename5)

    # 设定最大线程数
    max_workers = 64 # 根据 CPU 核心数调整，例如 8 核 CPU 可设 8 线程

    # 使用多线程
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for i in range(1, 20):
            for j in range(1, 20):
                futures.append(executor.submit(process_file, i, j))
        
        # 等待所有任务完成
        concurrent.futures.wait(futures)

    print("所有文件处理完成！")
"""
