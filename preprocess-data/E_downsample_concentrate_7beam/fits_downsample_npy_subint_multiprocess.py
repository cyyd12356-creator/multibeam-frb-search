from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import copy as cp
from astropy.table import Table
from matplotlib import colors
# import psrchive
from scipy.ndimage import gaussian_filter
from scipy.ndimage import median_filter
from iqrm import iqrm_mask
from matplotlib.colors import LogNorm
#%matplotlib inline
import glob
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

def dedisperse(dm, dm0, dspec, vf, tsamp, freq_ref=1500):                                                 
    """dspec: dynamic spectrum in the indics of [vf,vt]"""
    nf,nt    = dspec.shape
    fspec    = np.fft.fft(dspec, axis=1)
    tshift   = (dm-dm0)*4.148808e3*(1./(vf*vf) - 1./(freq_ref*freq_ref))
    tshift   = tshift.reshape((len(tshift),1))
    fracbins = tshift/tsamp
    f = np.float64(np.arange(0,nt))/nt
    f = f.reshape((1,len(f)))    
    fspec = fspec*np.exp(1j*f*fracbins*2*np.pi)
    if nt%2==0:
        fspec[:,int(nt/2):]=np.conj(fspec[:,int(nt/2):0:-1])
    else:
        fspec[:,int(nt/2)+1:]=np.conj(fspec[:,int(nt/2):0:-1])
    dspec2 = np.real(np.fft.ifft(fspec, axis=1))
    prof   = np.sum(dspec2,axis=0)
    return prof,dspec2
def ChanNormalization(dat):
    """
    dat: dynamic spectrum in the indics of [vf,vt]
    
    Note:
    ==========
    The frequency channels are normalized.
    """
    channel_normalization = []
    for row in dat:
        sigma = np.nanstd(row)
        mu    = np.nanmean(row)

        if sigma == 0:
            # new_row = np.empty(len(row))
            # for i in range(0, len(new_row)):
            #     new_row[i] = np.nan
            channel_normalization.append(np.zeros(len(row)))
        else:
            channel_normalization.append((row - mu) / sigma)

    channel_normalization = np.array(channel_normalization)
    print('channel_normalization.shape:{}'.format(channel_normalization.shape))
    
    return channel_normalization

def datatask(fits_filename:str, DM):
    with fits.open(fits_filename) as hdul:
        nchan = hdul['SUBINT'].header['NCHAN']           
        nsblk = hdul['SUBINT'].header['NSBLK']           
        nsub  = hdul['SUBINT'].header['NAXIS2']           
        npol  = hdul['SUBINT'].header['NPOL']    
        nbits = hdul['SUBINT'].header['NBITS']      
        nbin  = hdul['SUBINT'].header['NBIN']    
        tbin  = hdul['SUBINT'].header['TBIN']  
        chan_bw = hdul['SUBINT'].header['CHAN_BW']  
        tbdata  = hdul['SUBINT'].data
        data = tbdata['DATA']
        data = np.reshape(tbdata['DATA'], (nsub, nsblk, npol, int(nchan/(8/nbits))))
        print(data.shape, tbin) 


       # shape = data.shape

        #bit1_data = np.unpackbits(data)
       # new_data = bit1_data.reshape(shape[0], shape[1],shape[2],shape[3]*8)
        #(256, 1024, 4, 2048)

        #rsdata = np.reshape(new_data, (nsub*nsblk, npol, int(nchan/(8/nbits))))
        rsdata = np.reshape(data, (nsub*nsblk, npol, int(nchan/(8/nbits))))

        #偏振通道情况
        #dspec  = rsdata[:,0,:].T
        dspec = np.sum(rsdata[:, 0:2, :], axis=1).T
        print(dspec.shape)
        # channel_normalization = ChanNormalization(dspec)

        vf = []
        for i in range(nchan):
            f = chan_bw*i + 1000
            # f = "{:.18e}".format(f)
            vf.append(f)
        vf = np.array(vf)
        print(vf.shape, vf)

        prof, dspec2 = dedisperse(DM, 0, dspec, vf, 4.9152e-05)
        
        return dspec2, tbin

def DownSample(dat, ds, dim = 1):
    """
    dat: dynamic spectrum in the indics of [vf,vt]
    
    Note:
    ==========
    dim=1 and dim=0 correspond to time and frequency downsampling, respectively.
    """
    if dim == 1:
        row, col = dat.shape
        if col/ds != 0:
            dat2 = np.append(dat,np.zeros((row,ds-col%ds)),1)
        else:
            dat2 = dat
        dat2 = np.sum(np.reshape(dat2,(-1,ds)),1)
        dat2 = dat2.reshape(row,-1)
        data = dat2[:, 0:-1]
        print('data.shape:{}'.format(data.shape))
    
    elif dim == 0:
        row, col = dat.shape
        if row/ds != 0:
            dat2 = np.append(dat,np.zeros((ds-row%ds,col)),0)
        else:
            dat2 = dat
        dat2 = np.sum(np.reshape(dat2.T,(-1,ds)),1)
        dat2 = dat2.reshape(col,-1).T
        data = dat2[0:-1, :]
        print('data.shape:{}'.format(data.shape))

    return data
def process_one_file(input_data_file, output_dir, start_subint, end_subint, delta_subint,file_class):
    """处理单个 FITS 文件"""
    print(f"[PID {os.getpid()}] 开始处理文件: {input_data_file}")

    # 每个进程只加载一次自己的 FITS 文件
    data, tbin = datatask(input_data_file, 0)
    total_subints = data.shape[1] // 1024

    if start_subint < 0 or end_subint > total_subints:
        raise ValueError(f"{input_data_file} 子积分范围超出数据边界: total={total_subints}, start={start_subint}, end={end_subint}")

    os.makedirs(output_dir, exist_ok=True)

    results = []
    for subint_start in range(start_subint, end_subint, delta_subint):
        subint_end = min(subint_start + delta_subint, end_subint)
        print(f"[PID {os.getpid()}] 文件 {os.path.basename(input_data_file)}: 处理子积分 {subint_start} 到 {subint_end}")

        dspec3A = data[:, subint_start * 1024: subint_end * 1024]
        Adspec3 = cp.deepcopy(dspec3A)

        # mask, votes = iqrm_mask(Adspec3.mean(axis=1), radius=400)
        # Adspec3[mask, :] = 0

        freq_downsampled = DownSample(Adspec3, 8, 0)
        sample_downsampled = DownSample(freq_downsampled, 32, 1)
        channel_normalized = ChanNormalization(sample_downsampled)

        vmin, vmax = np.percentile(channel_normalized, [0, 99.9])
        clipped_data = np.clip(channel_normalized, vmin, vmax)
        flipped_data = np.flipud(clipped_data)

        base_name = os.path.basename(input_data_file).replace('.fits', '')
        output_file = os.path.join(
            output_dir,
            f"{base_name}_subint_{subint_start:04d}_{subint_end:04d}_{file_class}.npy"
        )
        np.save(output_file, flipped_data)
        print(f"[PID {os.getpid()}] 保存成功: {output_file}")
        results.append(output_file)

    return results


def process_all_files(input_dir, output_dir, start_subint, end_subint, delta_subint,file_class,n_workers=7):
    """并行处理整个文件夹内的所有 FITS 文件"""
    fits_files = sorted(glob.glob(os.path.join(input_dir, "*.fits")))
    print(f"找到 {len(fits_files)} 个 FITS 文件")

    tasks = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for f in fits_files:
            tasks.append(executor.submit(
                process_one_file, f, output_dir, start_subint, end_subint, delta_subint,file_class
            ))

        for future in as_completed(tasks):
            try:
                result = future.result()
            except Exception as e:
                print(f"文件任务出错: {e}")


# ========== 调用示例 ==========
input_dir = "/DATA/yaoc/real_data/zhou/J194723+230419/7beam"   # 你的7个fits文件目录
output_dir = "/DATA/yaoc/real_data/zhou/7beam_nomaskRFI/null"

process_all_files(
    input_dir=input_dir,
    output_dir=output_dir,
    start_subint=100,
    end_subint=157,
    delta_subint=10,
    file_class="null",
    n_workers=7   # 每个文件一个进程，正好 7 个
)
