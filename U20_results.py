import torch
import torch.nn as nn
from torch.autograd import Variable
from scipy.stats import ks_2samp

import random,numpy.random

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import qmc
from torch.utils.data import Dataset,DataLoader
from scipy import linalg
from torch.utils.data import Dataset,DataLoader
import math
import time

################################################
# 这里要加载数据集 ################################
################################################
df1 = pd.read_csv('D:/Projects/GAN/GAN_RealData/Training_Data/U20.csv')
train_ds = np.array(df1)

#######################################
#初始化参数 #############################
#######################################
dtype =  torch.FloatTensor
# 定义超参数
d = 20 #样本维数大小
input_dim = 20 #输入给生成器的向量维度，维度越大可以增加生成器输出样本的多样性
batch_size = 64 #批次大小

################################################
# 生成器 ########################################
################################################

class ModelG(nn.Module):
    def __init__(self):
        super(ModelG, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LeakyReLU(),
            # nn.Linear(64,128),
            # nn.LeakyReLU(),
            nn.Linear(64, d),
            nn.Sigmoid()
        )
    def forward(self, input):
        input = input.reshape(-1, input_dim)
        output = self.model(input)
        # output = output.view(-1,28,28,1)
        output = output.reshape(-1, d)
        return (output)

def weight_init(m):
    class_name=m.__class__.__name__
    if class_name.find('conv')!=-1:
        m.weight.data.normal_(0,0.02)
    if class_name.find('norm')!=-1:
        m.weight.data.normal_(1.0,0.02)


################################################
# 判别器 ########################################
################################################
class ModelD(nn.Module):
    def __init__(self):
        super(ModelD, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(d, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Linear(128,1)
            # nn.Sigmoid()
        )
    def forward(self, x):
        x = self.model(x)
        return x



###################################
# 计算统计量的函数 ###################
###################################

def get_ecdf_on_data(x,data):  ## 给出data，返回所得的多元经验分布函数在x处的值
    a=0
    for i in range(np.shape(data)[0]):
        if data[i,0]<=x[0] and data[i,1]<=x[1] and data[i,2]<=x[2] and data[i,3]<=x[3] and data[i,4]<=x[4] \
                and data[i,5]<=x[5] and data[i,6]<=x[6] and data[i,7]<=x[7] and data[i,8]<=x[8] and data[i,9]<=x[9]\
                and data[i,10]<=x[10] and data[i,11]<=x[11] and data[i,12]<=x[12] and data[i,13]<=x[13] and data[i,14]<=x[14]\
                and data[i,15]<=x[15] and data[i,16]<=x[16] and data[i,17]<=x[17] and data[i,18]<=x[18] and data[i,19]<=x[19]:           ## 经验分布函数中的示性函数
            a=a+1
    return a/np.shape(data)[0]


# def get_CVM_Stat(ngen_data,ntrn_data):        ## 给出data，返回CVM统计量的值
#     sum=0
#     for i in range(np.shape(ngen_data)[0]):
#         sum=sum+(get_ecdf_on_data(ngen_data[i,:],ngen_data)-get_ecdf_on_data(ngen_data[i,:],ntrn_data))**2
#     return (1/1000)*sum*(math.sqrt(1/1000+1/1000))**(-1)


U20_design=pd.read_csv('D:/Projects/GAN/GAN_RealData/GMMN/U20_GMMN/U20_design.csv')
U20_design=np.array(U20_design)
# print(np.shape(U20_design))


def get_CVM_Stat(ngen_data,ntrn_data):        ## 给出data，返回CVM统计量的值
    sum=0
    for i in range(np.shape(U20_design)[0]):
        sum=sum+(get_ecdf_on_data(U20_design[i,:],ngen_data)-get_ecdf_on_data(U20_design[i,:],ntrn_data))**2
    return (1/np.shape(U20_design)[0])*sum*(1/np.shape(ngen_data)[0]+1/np.shape(ntrn_data)[0])**(-1)

def get_expected_shortfall(data):
    S=[]
    for i in range(np.shape(data)[0]):
        S.append(norm.ppf(data[i,0],loc=0,scale=1)+norm.ppf(data[i,1],loc=0,scale=1)+norm.ppf(data[i,2],loc=0,scale=1))
    return np.mean(sorted(S, reverse=True)[0:round(np.shape(data)[0]/100)])








###################################
# 箱线图 ###########################
###################################

cvm_stat=[]
for j in range(20):
    model = ModelG()
    model.load_state_dict(
        torch.load("D:/Projects/GAN/GAN_RealData/GAN_param/U20/netG_%d" % 660))  # 这里根据模型结构，调用存储的模型参数
    netG = model.cpu()
    sampler = qmc.LatinHypercube(d=input_dim, seed=11 + 17 * j, strength=1,optimization='random-cd')
    lhd_sample = sampler.random(5000)
    normal_noize_sample = norm.ppf(q=lhd_sample)  # 把LHD通过逆变换变成正态噪声
    normal_noize_sample = Variable(torch.from_numpy(normal_noize_sample))
    noise_z = normal_noize_sample.type(dtype)
    data_G = netG(noise_z).cpu().detach().numpy()

    print(get_CVM_Stat(data_G,train_ds))
    cvm_stat.append(get_CVM_Stat(data_G,train_ds))



cvm_stat=pd.DataFrame(data=cvm_stat)
cvm_stat.to_csv('D:/Projects/GAN/GAN_RealData/boxplot_data/boxplot_data_GAN/U20_GAN.csv',index=False, sep=',')