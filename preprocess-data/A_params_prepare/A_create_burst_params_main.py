from A_make_burst_log_class import simulate_powerlaw_disrtibution_parameter



#步骤1:生成模拟爆发参数

#导入类，然后实例化对象，用对象.函数(方法)
simulate_burst_params=simulate_powerlaw_disrtibution_parameter()

    #函数的参数要给，通过plot一下范围确定
    # self,filepath,filename,freq0,tlen,nfrb,alpha,s0,smin,smax,dm_mu,dm_sig,w_mu,w_sig,n0,dmind,protype

# 预期存在的射电脉冲星的数量 
for i in range(1,20):
    filepath="/data/Storage1/yaoc/A_1_1_1_5-4/team19/params"

    filename=f"burst{i:02d}.params"
    freq0   = 1250
    tlen    = 400
    nfrb    = 100
    sample_time = 0.805306368   # 196.608微秒，对应每一个子积分的时间
    alpha   = 0.1
    s0      = 5
    n0      = 20
    dmind   = -2
    protype = 2
    #0.00183流量肉眼看不到，0.00247肉眼能看见



    smin    = 0.0045
    smax    = 0.058

    #dm_mu   = 500
    #dm_sig  = 200
    dm_min  = 110
    dm_max  = 2000
    w_mu    = -2.5
    w_sig   = 0.3




    simulate_burst_params.create_file(filepath,filename,freq0,tlen,nfrb,alpha,s0,smin,smax,dm_min,dm_max,w_mu,w_sig,n0,dmind,protype,sample_time)

