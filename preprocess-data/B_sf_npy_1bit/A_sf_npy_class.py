import astropy.io.fits as fits
import matplotlib.pyplot as plt
import numpy as np
from  os import path

class sf_npy():
    
    def __init__(self) -> None:
        pass
    
    
    def read_single_sf_save_1bit_npy(self,input_dir,out_dir,input_filename,output_filename):
        
        """
        ----------------------
        
        
        直接在频率的维度,将8转为1,只保存1bit的数组文件
        
        ----------------------

        """
        
        rsdata=[]
        input_file=path.join(input_dir,input_filename) 
        with fits.open(input_file) as hdulist:
            
            header = hdulist["SUBINT"].header
            #如果系统通道nchan为512，则变为512/8=64
            header['TDIM18']  = '(64,1,4096)'     
            header['TFORM18'] = f"{int(header['TFORM18'][:-1])//8}B"
            
            tbdata  =  hdulist["SUBINT"].data
            data    =  tbdata['DATA']
            
            nrow      =  hdulist[2].header['NAXIS2'] 
            frqchanel =  hdulist[2].header['NCHAN'] 
            samples   =  hdulist[2].header['NSBLK'] 
            rsdata = np.reshape(data, (nrow, samples, frqchanel//8)) 
            shape=rsdata.shape
            bit1_data=np.unpackbits(rsdata)
            reshape_data = bit1_data.reshape(shape[0],shape[1],shape[2]*8)      
            #先不保存unpackbits数据
            np.save(path.join(out_dir, output_filename), reshape_data)
            

    def read_single_sf_save_npy(self,input_dir,out_dir,input_filename,output_filename):
        
        """
        ----------------------
        
        
        直接在频率的维度,将8转为1,只保存1bit的数组文件
        
        ----------------------

        """
        
        rsdata=[]
        input_file=path.join(input_dir,input_filename) 
        with fits.open(input_file) as hdulist:
            
            header = hdulist["SUBINT"].header
            #如果系统通道nchan为512，则变为512/8=64
            header['TDIM18']  = '(64,1,4096)'     
            header['TFORM18'] = f"{int(header['TFORM18'][:-1])//8}B"
            
            tbdata  =  hdulist["SUBINT"].data
            data    =  tbdata['DATA']
            
            nrow      =  hdulist[2].header['NAXIS2'] 
            frqchanel =  hdulist[2].header['NCHAN'] 
            samples   =  hdulist[2].header['NSBLK'] 
            rsdata = np.reshape(data, (nrow, samples, frqchanel//8)) 
            #shape=rsdata.shape
            #bit1_data=np.unpackbits(rsdata)
            #reshape_data = bit1_data.reshape(shape[0],shape[1],shape[2]*8)      
            #先不保存unpackbits数据
            np.save(path.join(out_dir, output_filename), rsdata)
            

