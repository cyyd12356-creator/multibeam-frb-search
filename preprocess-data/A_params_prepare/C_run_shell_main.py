from C_run_shell_class import run_simulate_shell


params_path    =  "/data/Storage1/yaoc/def_collect/A_params_prepare/burst_params/A_8.10/params/add_head_burst19.params"

#screen_name   =  "simulate"

#create_screen_command = f'gnome-terminal -- bash -c "screen -S {screen_name}; exec bash"'
#subprocess.run(create_screen_command, shell=True)


run_shell = run_simulate_shell()


#run_shell.run_simulate_burst_shell(shell_path,screen_name)
#新建screen然后运行./run.sh 
#然后再将文件移动一下

run_shell.move_dat_sf_new_dir(params_path)