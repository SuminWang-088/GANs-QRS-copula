import torch
import torch.nn as nn
from torch.autograd import Variable
from scipy.stats import ks_2samp

import random,numpy.random

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import qmc

#######################################
#初始化参数 #############################
#######################################
dtype =  torch.FloatTensor
# 定义超参数
d = 10 #样本维数大小
input_dim = 10 #输入给生成器的向量维度，维度越大可以增加生成器输出样本的多样性
batch_size = 512 #批次大小

################################################
# 生成器 ########################################
################################################

class ModelG(nn.Module):
    def __init__(self):
        super(ModelG, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LeakyReLU(),

            nn.Linear(64, d),
            nn.Sigmoid()
        )
    def forward(self, input):
        input = input.reshape(-1, input_dim)
        output = self.model(input)
        # output = output.view(-1,28,28,1)
        output = output.reshape(-1, d)
        return (output)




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
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        x = self.model(x)
        return x


###################################
# 箱线图 ###########################
###################################

for i in [1000,2000,5000,10000,20000,50000,100000]:
    for j in range(20):
        model = ModelG()
        model.load_state_dict(
            torch.load("D:/Projects/GAN/GAN_RealData/GAN_param/U10/netG_%d" % 500))  # 这里根据模型结构，调用存储的模型参数
        netG = model.cpu()
        # sampler = qmc.LatinHypercube(d=input_dim, seed=11 + 7 * j,strength=1)
        sampler = qmc.LatinHypercube(d=input_dim, seed=12 + 13 * j,strength=1,optimization='random-cd')
        lhd_sample = sampler.random(i)
        normal_noize_sample = norm.ppf(q=lhd_sample)  # 把LHD通过逆变换变成正态噪声
        normal_noize_sample = Variable(torch.from_numpy(normal_noize_sample))
        noise_z = normal_noize_sample.type(dtype)
        data_G = netG(noise_z).cpu().detach().numpy()

        data_G=pd.DataFrame(data=data_G)
        data_G.to_csv('D:/Projects/GAN/GAN_RealData/GAN_generated_sample/U10/size_%d_rep_%d.csv' %(i,j),index=False, sep=',')