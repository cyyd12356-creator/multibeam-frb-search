import numpy as np
import pandas as pd
import math

class caculate_SN():
    def __init__(self):
        pass  
    
    
            
    def caculate_S_nv_rms(self,T_sys, G_dpfu, N_p, Delta_nu, tau):
        
        S_nu_rms = T_sys / (G_dpfu * math.sqrt(N_p * Delta_nu * tau))
        return S_nu_rms


    def caculate_SNR_params(self,filepath, SNR_filepath):
        
        
        # 输入参数
        T_sys = 23  # T_sys的值
        G_dpfu = 10  # G_dpfu的值
        N_p = 2     # N_p的值
        #Delta_nu = 400e6 # Δν的值   M赫兹   000000 
        Delta_nu = 499.0234375e6 # Δν的值   M赫兹   000000 
        sys_sample_time = 196.6e-6
        S_rms_list = []
        S_N_rate   = []
        
        with open(filepath) as burst_params_file:
            lines = burst_params_file.readlines()
            FRB_flux=[]
            t=[]
            width = []
            for line in lines:
                
                line_data= line.strip().split(" ")
                
                burst_flux = line_data[3]
                arrival_t = line_data[1]
                burst_width=line_data[5]
                FRB_flux.append(burst_flux)
                t.append(arrival_t)
                width.append(burst_width)
        
        
        
        for width_str in width:
            pulsar_width = float(width_str)
            tau = max(sys_sample_time, pulsar_width)
            
        #tau = 196.6e-6  # τ的值   秒

        # 计算S_nu_rms
            S_rms = self.caculate_S_nv_rms(T_sys, G_dpfu, N_p, Delta_nu, tau)
            S_rms_list.append(S_rms)
            #print(S_rms)
            
        for flux_str in FRB_flux:
            flux = float(flux_str)
            s_noise_rate = flux / S_rms
            S_N_rate.append(s_noise_rate)
            #print(s_noise_rate)
        with open(filepath, 'r') as original_file:
            original_content = original_file.readlines()

        # 写入文件，将内容复制到新文件并添加两个列表作为最后两列
        with open(SNR_filepath, 'w') as new_file:
            for line in original_content:
                new_file.write(line.strip() + '\t' + str(S_rms_list.pop(0)) + '\t' + str(S_N_rate.pop(0)) + '\n')
                