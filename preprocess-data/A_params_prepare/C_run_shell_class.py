import subprocess
import os
import shutil

class run_simulate_shell():
    def __init__(self) -> None:
        pass            
    
    
    def run_simulate_burst_shell(self,simulate_shell_path,screen_name):
        
        '''
        ----------------
        先在终端创建screen窗口,再执行模拟脚本\n
        之后生成了sf文件\n
        ----------------
        '''
        
        
        #create_screen = f'''   screen -S {screen_name} '''   
        #create_screen_command = f'gnome-terminal -- bash -c "screen -S {screen_name}; exec bash"'
        #subprocess.run(create_screen_command, shell=True)
        
        with open(simulate_shell_path, 'r') as file:
        
            commands = file.readlines()

            # 逐个执行命令
            for command in commands:
                # 去除命令行末尾的换行符
                command = command.strip()
                
                # 检查是否是有效的命令
                if command.startswith('#'):
                    # 这行是注释，跳过执行
                    continue
                
                # 执行命令
                subprocess.run(command, shell=True)
            
    def move_dat_sf_new_dir(self,params_path):
        # 获取脚本文件所在目录
        source_dir = os.path.dirname(params_path)
        print(source_dir)
        # 在脚本文件所在目录中创建新目录
        output_dir = os.path.join(source_dir, 'data_files')
        os.makedirs(output_dir, exist_ok=True)
        print(output_dir)
        
        for filename in os.listdir(source_dir):
            if filename.endswith('.dat') or filename.endswith('.sf'):
                file_path = os.path.join(source_dir, filename)
                shutil.move(file_path, output_dir)
                print(f"Moved file: {filename}")

        print(f"生成的文件已移动到: {output_dir}")    
        
        