import numpy as np
#import argparse
import os
from os import path
import random
from scipy.interpolate import interp1d



class simulate_powerlaw_disrtibution_parameter:
    def __init__(self ) :
        """
        freq0,tlen ,nfrb , alpha,smin ,smax ,s0 ,n0 ,dm_mu ,dm_sig ,w_mu , w_sig , dmind
        self.freq0=freq0
        self.tlen=tlenß
        self.nfrb=nfrb
        self.smin=smin
        self.smax=smax
        self.s0=s0
        self.n0=n0
        self.dm_mu=dm_mu
        self.dm_sig=dm_sig
        self.w_mu=w_mu
        self.w_sig=w_sig
        
        self.dmind=dmind
        self.alpha=alpha
       """ 
        
        
        
        
        
        
    #采样   随机采样 
    def Sampling1D(self,x, y, x1, x2, n):
        nt = 0
        
        res = np.array([])
        while (nt<n):
            fuc = interp1d(x, y / np.max(y))
            vx = np.random.uniform(x1, x2, n-nt)
            vy = np.random.uniform(0, 1, n-nt)
            res = np.append(res, vx[vy <= fuc(vx)])
            nt = len(res)
        return res
        
    
    #定义logNlogs函数
    
    def logNlogS(self,alpha, logS, logS0, logN0):
        logN = logN0 + alpha * (logS - logS0)
        return logN

        """
        初始流量S0 是指某个特定射电源的初始观测流量，它可以用来估计该源的整体亮度。

        初始数量N0 则是在给定天区范围内，预期存在的射电脉冲星的数量。
        这个参数通常与观测的感兴趣区域有关，
        可以帮助估计在该区域内观测到射电脉冲星的数量期望值。
        
        """ 

    def simu_flux(self,Smin, Smax, alpha, S0, N0, nfrb):
        logSmin, logSmax = np.log10(Smin), np.log10(Smax)
        logS0, logN0 = np.log10(S0), np.log10(N0)
        vlogS = np.arange(logSmin-0.1, logSmax+0.1, 0.01)
        vlik = self.logNlogS(alpha, vlogS, logS0, logN0)
        logS_sel = self.Sampling1D(vlogS, vlik, logSmin, logSmax, nfrb)
        flux = np.power(10, logS_sel)
        return flux


    def simu_toa(self,tlen, nfrb,sample_time):
        
        interval = float(tlen) / nfrb
        t0 = interval / 2.
        tmid = np.linspace(t0, tlen - t0, nfrb)
        unct = np.random.uniform(-t0 / 2, t0 / 2, nfrb)
        toa = tmid + unct
        last_time = tlen-sample_time
        #toa = np.random.choice(toa, size=nfrb, replace=False)  # 随机选择不重复的值
        
        for i in range(0,len(toa)-1):  
        #if toa[i+1]-toa[i]<0.270:
            #toa[i+1]=toa[i]+0.270
            a=toa[i+1]-toa[i]
            a=np.around(a,decimals=3)
            if a < sample_time and toa[i+1]< last_time:
                toa[i+1]=toa[i+1]+sample_time
        # 对toa数组进行排序
        toa = np.sort(toa)        
        return toa

    """
    def simu_dm(self,dm_mu, dm_sigma, nfrb):
        dm_samp = np.random.normal(dm_mu, dm_sigma, nfrb)
        return dm_samp
    """    

    def simu_dm(self, dm_min, dm_max, nfrb):
        dm_samp = np.random.uniform(dm_min, dm_max, nfrb)
        return dm_samp

    #def simu_width(self,w_mu, w_sigma, nfrb):
       # logw = np.random.normal(w_mu, w_sigma, nfrb)
      #  w = np.power(10, logw)
        
       # return w*1e-3    #这是秒



    def simu_width(self,w_mu, w_sigma, nfrb, min_val, max_val):
        logw = np.random.normal(w_mu, w_sigma, nfrb)
        w = np.power(10, logw)
        
        # 将数据限制在指定范围内
        w = np.clip(w, min_val, max_val)
        return w
    
    
    
    def create_file(self,filepath,filename,freq0,tlen,nfrb,alpha,s0,smin,smax,dm_min, dm_max,w_mu,w_sig,n0,dmind,protype,sample_time):
        
        """
        
        filepath="/data"
        filename="burst.params"
        freq0=1400
        tlen=600
        nfrb=100

        alpha=-1.8
        s0=0.001
        smin=0.01
        smax=10
        dm_mu=400
        dm_sig=15
        w_mu=0.13
        w_sig=0.33
        n0 = 10
        dmind = -2
        protype = 2
        
        
        """    
        

        
        toa = self.simu_toa(tlen, nfrb,sample_time)
        flux = self.simu_flux(smin, smax, alpha, s0, n0, nfrb)
        
        width = self.simu_width(w_mu, w_sig, nfrb, 0.001, 0.02)
        #w_data = self.simu_width(w_mu, w_sig, nfrb, 0.001, 0.02)
        dm = self.simu_dm(dm_min, dm_max, nfrb)
            
        file=path.join(filepath,filename)
        
        if os.path.exists(file):
                os.remove(file)
                print("%s has been removed successfully" %file)
                
        else:
            print("No such a file")
            
        f = open(file, "a")
        
        indices = list(range(nfrb))                
        #   打乱顺序显示
        # random.shuffle(indices)
        #nburst_value = nburst  # 保存初始值

        for i in indices:
            
            #print("dmburst: %.2f %f %.1f %.1f %.3f %.1f %s " % (toa[i], freq_value[i], flux[i], dmind, width[i], dm[i], profile_value), file=f)
            print("dmburst: %.5f %d %.5f %d %.5f %.5f %d  " % (toa[i], freq0, flux[i], dmind, width[i], dm[i], protype), file=f)
            
                
        f.close()
        print("%s has been regenerated successfully" %file) 
        
#调用时就可以用类.函数        
        

    


#if __name__ == '__main__':
    
       
    #要按照这个顺序给参数
    #self,filepath,filename,freq0,tlen,nfrb,alpha,s0,smin,smax,dm_mu,dm_sig,w_mu,w_sig,n0,dmind,protype
    
    
    #simulate_powerlaw_disrtibution_parameter.create_file()   
        
    """
    freq0=1400
    tlen=600
    nfrb=100

    alpha=-1.8
    s0=0.001
    smin=0.01
    smax=10
    dm_mu=400
    dm_sig=15
    w_mu=0.13
    n0 = 10
    dmind = -2
    protype = 2
    w_sig=0.33
    """    
        
        

    
        
        
            
    #这是脚本形式的另一套代码 python step1_make_burst_log.py -freq0 1400 -tlen 100 -nfrb 150 -alpha -1.8 -s0 0.001 -smin 0.01 -smax 10 -dmmu 400 -dmsig 15 -wmu 0.13 -wsig 0.33  -out beam1_log.params






