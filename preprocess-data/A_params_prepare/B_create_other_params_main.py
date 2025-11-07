
from B_other_params_class import add_head_param,create_other_param

from os import path
for beam in range (1,20):
    
    filepath="/data/Storage1/yaoc/A_1_1_1_5-4/team19/params"
    burstname=f"burst{beam:02d}.params"
    output_name=f"add_head_burst{beam:02d}.params"

    #sys_name="sys.params"
    #p2p_name="point2point.params"
    #freq1="p2p.freq1"
    #freq2="p2p.freq2"
    #freq3="p2p.freq3"


    outputfile=path.join(filepath,output_name)
    burst_path=path.join(filepath,burstname)

    add_head=add_head_param()

    add_head.add_params_head_info(burst_path,outputfile,beam)

#sys_path=path.join(filepath,sys_name)

#sys_params=create_other_param()

#sys_params.create_sys_params(sys_path,100,1)


#p2p_params=path.join(filepath,p2p_name)
#freq1_path=path.join(filepath,freq1)
#freq2_path=path.join(filepath,freq2)
#freq3_path=path.join(filepath,freq3)


#p2p=create_other_param()

#p2p.create_p2p_params_freq(p2p_params,freq1_path,freq2_path,freq3_path)