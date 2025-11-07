from os import path
import numpy as np


class clip_subint_frb_null():
    def __init__(self) -> None:
        pass
    
    
    def npy_subint_clip_frb_and_null(self,input_npydir,subint_dir,out_dir,burst:int,team:int,beam,rfi):
        
        '''
            ----------------
            
            根据开始、结束子积分文件\n
            将爆发与非爆发的子积分分开存储成npy文件\n
            
            ----------------
        '''

        
        # 1. 读取文本文件中的索引信息
        with open(subint_dir, 'r') as f:
            indices_to_keep = [int(line.strip()) for line in f ]
        #print(indices_to_keep)    
        
        #2.加载npy文件
        data = np.load(input_npydir)
        print(np.shape(data))
        
        # 3. 根据索引切片数据
        
        frb_data = data[indices_to_keep,:,:]

        print(np.shape(frb_data))
        #print(np.shape(frb_data))

        # 4. 生成新的frb .npy 文件
        #frb01_narrowband_RFI1-19
        
        frb_file_name=f"team{team}_frb{burst:02d}_{rfi}_beam{beam:02d}.npy"
        #frb_file_name=f"{rfi}_burst{frb_params}_in_beam{beam}.npy"
        np.save(path.join(out_dir, frb_file_name),frb_data)
        

        # 5. 生成剩余部分的null .npy 文件
        all_indices       = np.arange(len(data))
        remaining_indices = np.setdiff1d(all_indices, indices_to_keep)
        null_data         = data[remaining_indices,:,:]
        print(np.shape(null_data))
        
        null_file_name=f"team{team}_frb{burst:02d}_{rfi}_beam{beam:02d}_but_null.npy"
        np.save(path.join(out_dir, null_file_name),null_data)
        
        
   