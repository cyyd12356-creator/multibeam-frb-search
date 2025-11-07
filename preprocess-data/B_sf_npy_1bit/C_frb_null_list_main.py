
from C_create_list_base_subint import create_nullorfrb_list

for i in range(1,20):
   # /data/Storage1/yaoc/A_same_distribution_dataset/test_dataset/test_burst01_subint.params
    file_path       =  f"/data/Storage1/yaoc/A_same_distribution_dataset/test_dataset/test_burst{i:02d}_subint.params"  # 文件路径
    save_burst_path =  f"/data/Storage1/yaoc/A_same_distribution_dataset/test_dataset/test_56-91-dataset/label_list/test_label_list_burst{i:02d}_subint.npy"
    #save_null_path  =  "/data/Storage1/yaoc/A_Big_sample_dataset/test_1beam/burst16_subint_null.npy"
    create_list = create_nullorfrb_list()

    create_list.create_burst_list(file_path,save_burst_path,124)
    #create_list.create_null_list(save_null_path,381)



