import numpy as np  

def _rearrange(data,batch_size_per_gpu,num_gpu):
    datatmp=np.zeros((data.shape))
    seq=data.shape[0]//(batch_size_per_gpu*num_gpu)
    for k in range(seq):
        for i in range(batch_size_per_gpu):
            for j in range(num_gpu):
                datatmp[k*(batch_size_per_gpu*num_gpu)+i*num_gpu+j]=data[k*(batch_size_per_gpu*num_gpu)+i+j*batch_size_per_gpu]

    return datatmp
    



if __name__ == '__main__':
    data=list(range(1,253+1,4))+list(range(2,253+2,4))+list(range(3,253+3,4))+list(range(4,253+4,4))
    nd=_rearrange(np.array(data),64,4)
    print(nd)