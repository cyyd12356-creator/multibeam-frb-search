from B_caculate_subint import caculate_subint

subint_value = caculate_subint()
for j in range(9,13):
    for i in range(1,20):        
        burst_params_path      =    f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{j}/params/add_head_burst{i:02d}.params"
        subint_path            =    f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{j}/subint_params/burst{i:02d}_subint.params"
        param_subint_path      =    f"/data/Storage1/yaoc/A_1_1_1_1_1_1_AAA_4-10/team{j}/subint_params/burst{i:02d}_subint_param.params"

        subint_value.read_burst_param_calculate_subint(burst_params_path,subint_path,param_subint_path)