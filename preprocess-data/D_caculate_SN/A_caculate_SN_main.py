from A_caculate_SN import caculate_SN



for i in range(1,20):
    
    
    filepath        =  f"/data/Storage1/yaoc/A_1_AAAA_AAA_new_test_data/subint_params/burst{i:02d}_subint_param.params"
    SNR_params_path =  f"/data/Storage1/yaoc/A_1_AAAA_AAA_new_test_data/SNR_params/burst{i:02d}_SNR_param.params"



    caculate = caculate_SN()
    caculate.caculate_SNR_params(filepath,SNR_params_path)