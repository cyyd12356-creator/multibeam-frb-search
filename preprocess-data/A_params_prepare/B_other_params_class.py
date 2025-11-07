import numpy 
import subprocess
import os
import re
from os import path

class add_head_param():        
    def __init__(self) -> None:
        pass
    
    def add_params_head_info(self,burst_filepath,outputfile,beam:int):
        
        '''
        ----------------
        给生成的爆发参数文件加入头信息,表示位于哪一个波束\n
        ----------------
        '''
        #outputfile="add_head_burst.params"
        #burst_output_filepath=path.join(burst_filepath,outputfile)
        raj_list = [0,0.1001819,0.05026548,-0.04991642,-0.1001819,-0.05026548,0.04991642,0.20071286,0.15027285,0.10035643,0.00031416,-0.0996583,-0.15009832,-0.20071286,-0.15062191,-0.1007055,-0.0003159,0.10000737,0.15027285]  
        decj_list=[0,0.00014155,-0.08674286,-0.0869174,-0.00022166,0.08674286,0.0869174,0.00020246,-0.08656833,-0.17331119,-0.17348573,-0.17383479,-0.08709193,-0.0005236,0.0863938,0.17331119,0.17348573,0.17366026,0.0869174]
        
        #for beam in range(len(raj_list)):
        raj_value = raj_list[beam-1]
        decj_value=decj_list[beam-1]
        
        # 需要插入的文本内容
        insert_text = f'''#fast_b{beam}.params
name: frb in beam{beam}
useAngle: 1
raj: {raj_value}
decj: {decj_value}
'''
        
        
        
        # 读取写入爆发参数文件内容，增加波束位置信息
        with open(burst_filepath, 'r') as file:
            file_content = file.read()




        
        # 在文件开头插入文本内容
        modified_content = insert_text + file_content
        
        #删除每一行开头的空格，使得文本靠左写入
        
        modified_content = modified_content.lstrip()
        
            
            
        with open(outputfile,"w") as output:
        
            
            output.write(modified_content)
    
    
    
class create_other_param():
    def __init__(self) -> None:
        pass    
    
    
    
        
        
        
        
        
            
    def create_sys_params(self,sys_filepath,tlen:int,beam:int):
        
        '''
        ----------------
        生成望远镜系统参数,主要是表明爆发位于哪一个波束以及系统采样总时长\n
        ----------------
        '''
        
        system_params = f'''# sys{beam}.params
name: fast system
f1: 1500
f2: 1000
nchan: 512
t0: 0
t1: {tlen}
tsamp: 64e-6
diameter: 300
gain: 15
tsys: 25
nbits: 1
Observer: yaoc
imjd: 52114
smjd: 69685
stt_offs: 0
'''

        with open(sys_filepath, 'w') as file:
            # 在文件中写入内容,删除每行开头的空格
            system_params = system_params.lstrip()
            file.write(system_params)
            
            
    def create_p2p_params_freq(self,p2p_file_path,p2pfreq1,p2pfreq2,p2pfreq3):
        
        '''
        ----------------
        生成RFI参数,主要是p2p_params以及p2pfreq参数\n  
        建议每次生成之前先更改函数里的参数\n
        ----------------
        '''
        
        p2p_params = f'''    
            # point2point.params
farsidelobe: p2p.freq1 1 2
farsidelobe: p2p.freq1 1 2.3
farsidelobe: p2p.freq1 1 1.8

farsidelobe: p2p.freq2 1 25
farsidelobe: p2p.freq2 1 22
farsidelobe: p2p.freq2  1 27

farsidelobe: p2p.freq3 1 15
farsidelobe: p2p.freq3 1 14
farsidelobe: p2p.freq3 1 13
'''

        p2pfreq1_params=f'''1450 0.5 10
        '''
        p2pfreq2_params=f'''1235 0.5 20
        '''
        p2pfreq3_params=f'''1320 0.5 30
        '''
        
        
        with open(p2p_file_path, 'w') as file:
            # 在文件中写入内容,删除每行开头的空格
            p2p_params = p2p_params.lstrip()
            file.write(p2p_params)
            
        with open(p2pfreq1, 'w') as file:
            # 在文件中写入内容,删除每行开头的空格
            p2pfreq1_params = p2pfreq1_params.lstrip()
            file.write(p2pfreq1_params)
        with open(p2pfreq2, 'w') as file:
            # 在文件中写入内容,删除每行开头的空格
            p2pfreq2_params = p2pfreq2_params.lstrip()
            file.write(p2pfreq2_params)
            
        with open(p2pfreq3, 'w') as file:
            # 在文件中写入内容,删除每行开头的空格
            p2pfreq3_params = p2pfreq3_params.lstrip()
            file.write(p2pfreq3_params)
            

        
        
        
        
        