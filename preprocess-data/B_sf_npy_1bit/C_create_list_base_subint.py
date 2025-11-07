import numpy as np

class create_nullorfrb_list():
    def __init__(self) -> None:
        pass
    
    
    def create_burst_list(self,file_path,save_path,max_value:int):
        """
        ----------------------
        
        
        给出爆发参数文件路径 以及要保存的列表npy文件路径,都是要有文件名的
        
        ----------------------

        """
        


        # 读取文本文件中的值作为索引
        with open(file_path, 'r') as file:
            index_values = [int(line.strip()) for line in file]
        print(index_values)
        # 生成对应索引值为1的列表
        max_index = max_value
        #result_list = [1 if i in index_values else 0 for i in range(max_index + 1)]
        result_list = [1 if i in index_values else 0 for i in range(max_index)]

        print(result_list)
        # 统计0和1的个数
        count_0 = result_list.count(0)
        count_1 = result_list.count(1)

        print("0 的个数:", count_0)
        print("1 的个数:", count_1)
        # 将列表保存为 .npy 文件
        np.save(save_path, result_list)
        

    def create_null_list(self,save_path,subint_len):
        """
        ----------------------
        
        
        给出没有爆发文件要保存的列表npy文件路径,都是要有文件名的
        
        ----------------------

        """
        #创建1行381列的0列表用于空的数据文件

        
        
        #zeros_list = [ 0 for i in range(subint_len) ]
        #zeros_array = np.zeros(381,)
        result_list = [ 0 for i in range(subint_len + 1)]
        np.save(save_path, result_list)