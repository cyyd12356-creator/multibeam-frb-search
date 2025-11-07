import os
import re
import math
import numpy as np
from os import path

class caculate_subint():
    def __init__(self) -> None:
        pass

    def read_burst_param_calculate_subint(self,read_burst_params_filepath,only_subint_path,outtsubint_file_path):
        
        '''
            ----------------
            
            read_filepath读取爆发的参数文件,根据色散时间延迟公式,计算高低频的到达时间\n
            outfile_path在原有基础上增加开始、结束时间,开始、结束子积分\n
            返回了子积分列表\n
            ----------------
        '''
        
        subint_list = [] 
        subint_list_unique_array = []
        # 读取文件内容
        with open(read_burst_params_filepath, 'r') as input_file,open(only_subint_path, 'w') as file , open(outtsubint_file_path, 'w+') as outtsubint_file_path:  
            
            lines = input_file.readlines()  # 读取文件的所有行
            extracted_lines = lines[5:] 
            
            for line in extracted_lines:
                
                columns = line.strip().split()
                
                """
                if len(columns) >= 2 and columns[-3] != '0.000':
                    time.append(columns[1])
                    dm.append(columns[6])
                """ 
                
                v1000 = 1.0009765625
                v1400 = 1.250
                v1500 = 1.500
                # 进行运算
                t_1400_data  = float(columns[1])
                dm_data      = float(columns[6])
                
                t_start_data = t_1400_data - (4.148808/1000)*dm_data* ((v1400**-2)  - (v1500**-2) )
                t_end_data   = t_1400_data + (4.148808/1000)*dm_data* ((v1000**-2)  - (v1400**-2) )
                
                #subint_start = math.floor(t_start_data/0.262144)
                subint_start = math.floor(t_start_data/0.805306368)
                subint_end   = math.floor(t_end_data/0.805306368) 
                # 将开始和结束子积分之间的子积分存为列表
                
                
                
                for subint in range(subint_start, subint_end + 1):
                    subint_list.append(subint)
                    
                    
                    
                    
                outtsubint_file_path.write(f"{line.strip()} {t_start_data:.10f} {t_end_data:.10f} {subint_start} {subint_end}\n")

                #将开始和结束子积分存为列表，并先转为集合再转为列表去掉重复值
                #if len(columns) >= 2:
                   # merged_columns = [subint_start, subint_end] 
                    #subint_list.extend(merged_columns)    
                subint_list_unique_array = np.array(list(set(subint_list)))
                
            
                    
        # 打开文件并写入数据
        #with open(only_subint_path, 'w') as file:
            for item in subint_list_unique_array:
                file.write(str(item) + "\n" )
                
        #输出带有开始、结束子积分的参数文件                
       #with open(outtsubint_file_path, 'w+') as outtsubint_file_path:
           
            
        
        #return only_subint_path
        
        
        
