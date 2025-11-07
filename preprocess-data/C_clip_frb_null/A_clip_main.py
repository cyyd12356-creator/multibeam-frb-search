from A_clip_function import clip_subint_frb_null

import os
import concurrent.futures


        

# 线程池的最大线程数
MAX_THREADS = 64  # 可根据 CPU 资源调整

def process_file( input_npydir, subint_dir, out_dir, burst, team,beam, rfi):
   
    if os.path.exists(input_npydir):  # 确保文件存在
        clip = clip_subint_frb_null()
        clip.npy_subint_clip_frb_and_null(input_npydir, subint_dir, out_dir, burst,team, beam, rfi)
        print(f"已经完成: {input_npydir} -> {out_dir}")

    else:
        print(f"File not found: {input_npydir}")

def main():
    
    rfi = "only_frb"
    # 线程池
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
        futures = []
        
        # 处理 team1 - team4（只有 only_frb）
        for x in range(9, 13):
            
            
            
            for i in range(1, 20):
                
                burst= i
                beam = i
                team =x
                input_npydir1 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{x}/npy/team{x}_frb{i:02d}_only_frb_beam{i:02d}.npy"
                subint_dir = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{x}/subint_params/burst{i:02d}_subint.params"
                out_dir1 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{x}/beam1"
                
                # 提交任务到线程池
                futures.append(executor.submit(process_file,  input_npydir1, subint_dir, out_dir1, burst,team, beam, rfi))
            
            for i in range(1, 8):
                for j in range(1, 8):
                    burst = i
                    beam = j
                    input_npydir2= f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{x}/npy/team{x}_frb{i:02d}_only_frb_beam{j:02d}.npy"
                    subint_dir2 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{x}/subint_params/burst{i:02d}_subint.params"
                    out_dir2= f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{x}/beam7"
                    
                    futures.append(executor.submit(process_file,  input_npydir2, subint_dir2, out_dir2, burst, team, beam, rfi))
            
        # 等待所有任务完成
        concurrent.futures.wait(futures)

    print("所有任务已完成！")

if __name__ == "__main__":
    main()



    
"""
rfi1 ="p2p_RFI"
rfi2 = "satellites_RFI"
rfi3 = "birdies_RFI"
rfi4 = "implusive_RFI"
rfi5 = "narrowband_RFI"


for i in range(1,20) :
    for j in range(1,20) :
        burst = i
        beam = j
        
        input_npydir1 = f"/data/Storage1/yaoc/A_1_AAAA_AAA_new_test_data/npy/frb{i:02d}_{rfi1}_beam{j:02d}.npy"
        input_npydir2 = f"/data/Storage1/yaoc/A_1_AAAA_AAA_new_test_data/npy/frb{i:02d}_{rfi2}_beam{j:02d}.npy"
        input_npydir3 = f"/data/Storage1/yaoc/A_1_AAAA_AAA_new_test_data/npy/frb{i:02d}_{rfi3}_beam{j:02d}.npy"
        input_npydir4 = f"/data/Storage1/yaoc/A_1_AAAA_AAA_new_test_data/npy/frb{i:02d}_{rfi4}_beam{j:02d}.npy"
        input_npydir5 = f"/data/Storage1/yaoc/A_1_AAAA_AAA_new_test_data/npy/frb{i:02d}_{rfi5}_beam{j:02d}.npy"
        
        subint_dir   = f"/data/Storage1/yaoc/A_1_AAAA_AAA_new_test_data/subint_params/burst{i:02d}_subint.params"
        out_dir      = f"/data/Storage1/yaoc/A_1_AAAA_AAA_new_test_data/npy_frb_null"

        

       


        clip=clip_subint_frb_null()


        clip.npy_subint_clip_frb_and_null(input_npydir1,subint_dir,out_dir,burst,beam,rfi1)
        clip.npy_subint_clip_frb_and_null(input_npydir2,subint_dir,out_dir,burst,beam,rfi2)
        clip.npy_subint_clip_frb_and_null(input_npydir3,subint_dir,out_dir,burst,beam,rfi3)
        clip.npy_subint_clip_frb_and_null(input_npydir4,subint_dir,out_dir,burst,beam,rfi4)
        clip.npy_subint_clip_frb_and_null(input_npydir5,subint_dir,out_dir,burst,beam,rfi5)
        
        
"""
"""
for x in range(1,5):
    rfi1 ="only_frb"
    #rfi2 ="only_frb_8bit"
    
    
    for i in range(1,20) :
        #for j in range(1,20) :
        burst = i
        beam = i
        input_npydir1 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/beam1_npy/frb{i:02d}_only_frb_beam{i:02d}.npy"
        #input_npydir2 = f"/data/Storage1/yaoc/A_567_dataset_only_frb_no_RFI_7-91/npy/frb{i:02d}_only_frb_beam{j:02d}.npy"
        subint_dir   = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/subint_params/burst{i:02d}_subint.params"
        out_dir1      = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/Adataset/beam1_dataset"
        #out_dir2      = f"/data/Storage1/yaoc/A_567_dataset_only_frb_no_RFI_7-91/npy_frb_null_8bit"
        clip=clip_subint_frb_null()
        clip.npy_subint_clip_frb_and_null(input_npydir1,subint_dir,out_dir1,burst,beam,rfi1)
        #clip.npy_subint_clip_frb_and_null(input_npydir2,subint_dir,out_dir2,burst,beam,rfi2)
            
            
    for i in range(1,8) :
        for j in range(1,8) :
            burst = i
            beam = j
            input_npydir1 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/beam7_npy/frb{i:02d}_only_frb_beam{j:02d}.npy"
            #input_npydir2 = f"/data/Storage1/yaoc/A_567_dataset_only_frb_no_RFI_7-91/npy/frb{i:02d}_only_frb_beam{j:02d}.npy"
            subint_dir   = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/subint_params/burst{i:02d}_subint.params"
            out_dir1      = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/Adataset/beam7_dataset"
            #out_dir2      = f"/data/Storage1/yaoc/A_567_dataset_only_frb_no_RFI_7-91/npy_frb_null_8bit"
            clip=clip_subint_frb_null()
            clip.npy_subint_clip_frb_and_null(input_npydir1,subint_dir,out_dir1,burst,beam,rfi1)
            #clip.npy_subint_clip_frb_and_null(input_npydir2,subint_dir,out_dir2,burst,beam,rfi2)
    
    
for x in range(5,9):
    rfi_list = ["narrowband_RFI", "implusive_RFI", "birdies_RFI", "satellites_RFI", "p2p_RFI"]  # rfi1 - rfi5

    
    for i in range(1,20) :
        for rfi in rfi_list:
        #for j in range(1,20) :
            burst = i
            beam = i
            input_npydir1 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/beam1_npy/frb{i:02d}_{rfi}_beam{i:02d}.npy"
            #input_npydir2 = f"/data/Storage1/yaoc/A_567_dataset_only_frb_no_RFI_7-91/npy/frb{i:02d}_only_frb_beam{j:02d}.npy"
            subint_dir   = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/subint_params/burst{i:02d}_subint.params"
            out_dir1      = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/Adataset/beam1_dataset"
            #out_dir2      = f"/data/Storage1/yaoc/A_567_dataset_only_frb_no_RFI_7-91/npy_frb_null_8bit"
            clip=clip_subint_frb_null()
            clip.npy_subint_clip_frb_and_null(input_npydir1,subint_dir,out_dir1,burst,beam,rfi1)
            #clip.npy_subint_clip_frb_and_null(input_npydir2,subint_dir,out_dir2,burst,beam,rfi2)
                
            
    for i in range(1,8) :
        for j in range(1,8) :
            for rfi in rfi_list:
                burst = i
                beam = j
                input_npydir1 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/beam7_npy/frb{i:02d}_{rfi}_beam{j:02d}.npy"
                #input_npydir2 = f"/data/Storage1/yaoc/A_567_dataset_only_frb_no_RFI_7-91/npy/frb{i:02d}_only_frb_beam{j:02d}.npy"
                subint_dir   = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/subint_params/burst{i:02d}_subint.params"
                out_dir1      = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/Adataset/beam7_dataset"
                #out_dir2      = f"/data/Storage1/yaoc/A_567_dataset_only_frb_no_RFI_7-91/npy_frb_null_8bit"
                clip=clip_subint_frb_null()
                clip.npy_subint_clip_frb_and_null(input_npydir1,subint_dir,out_dir1,burst,beam,rfi1)
                #clip.npy_subint_clip_frb_and_null(input_npydir2,subint_dir,out_dir2,burst,beam,rfi2)

"""
"""
        # 处理 team5 - team8（有 RFI 干扰）
        rfi_list = ["narrowband_RFI", "implusive_RFI", "birdies_RFI", "satellites_RFI", "p2p_RFI"]

        for x in range(5, 9):
            for i in range(1, 20):
                for rfi in rfi_list:
                    burst, beam = i, i
                    input_npydir1 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/beam1_npy/frb{i:02d}_{rfi}_beam{i:02d}.npy"
                    subint_dir = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/subint_params/burst{i:02d}_subint.params"
                    out_dir1 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/Adataset/beam1_dataset"
                    
                    futures.append(executor.submit(process_file,  input_npydir1, subint_dir, out_dir1, burst, beam, rfi))

            for i in range(1, 8):
                for j in range(1, 8):
                    for rfi in rfi_list:
                        burst, beam = i, j
                        input_npydir1 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/beam7_npy/frb{i:02d}_{rfi}_beam{j:02d}.npy"
                        subint_dir = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/subint_params/burst{i:02d}_subint.params"
                        out_dir1 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_3-18/team{x}/Adataset/beam7_dataset"
                        
                        futures.append(executor.submit(process_file,  input_npydir1, subint_dir, out_dir1, burst, beam, rfi))
        """
        
        

                
"""             
                
rfi = "only_frb"        
for k in range(9,13):       
    for i in range(1,20) :
        for j in range(1,20) :
            
            burst = i
            beam = j
            team =k
            input_npydir1 = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{k}/npy/team{k}_frb{i:02d}_only_frb_beam{j:02d}.npy"
            
            
            subint_dir   = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{k}/subint_params/burst{i:02d}_subint.params"
            out_dir      = f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{k}/beam1"

            

        


            clip=clip_subint_frb_null()


            clip.npy_subint_clip_frb_and_null(input_npydir1,subint_dir,out_dir,burst,team,beam,rfi)
"""            