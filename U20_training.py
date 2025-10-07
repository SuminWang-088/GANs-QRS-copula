import torch
import torch.nn as nn
from torch.autograd import Variable

import random,numpy.random

import numpy as np
import pandas as pd
from scipy.stats import norm
from torch.utils.data import Dataset,DataLoader
from scipy import linalg
from torch.utils.data import Dataset,DataLoader
import math
import time



################################################
# 设置随机种子保证训练结果可复现 #####################
################################################
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


# 设置随机数种子
setup_seed(100)




#######################################
#初始化参数 #############################
#######################################
dtype =  torch.FloatTensor
# 定义超参数
d = 20 #样本维数大小
input_dim = 20 #输入给生成器的向量维度，维度越大可以增加生成器输出样本的多样性
batch_size = 512 #批次大小

################################################
# 这里要加载数据集 ################################
################################################
df1 = pd.read_csv('D:/Projects/GAN/GAN_RealData/Training_Data/U20.csv')
train_ds = np.array(df1)

dataloader = torch.utils.data.DataLoader(
    dataset = train_ds,
    batch_size = batch_size,
    shuffle = True
)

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
            nn.Linear(256,128),
            nn.LeakyReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        x = self.model(x)
        return x

###################################
# 初始化模型以及优化 #################
###################################
# device = 'cuda' if torch.cuda.is_available() else 'cpu' #选择设备
device ='cpu'

netG = ModelG().to(device) #初始化生成器
netG.apply(weight_init)

netD = ModelD().to(device) #初始化判别器
netD.apply(weight_init)

criterion = torch.nn.BCELoss()
optimizerD = torch.optim.Adam(netD.parameters(), lr=0.001, betas=(0.5, 0.999))
optimizerG = torch.optim.Adam(netG.parameters(), lr=0.001, betas=(0.5, 0.999))


####################################
# 需要用到的一些函数 ##################
####################################
# 噪声函数
def rand_sample1(data):
    #dtype1 =  torch.FloatTensor
    #samples = Variable(torch.from_numpy(data).type(dtype1))
    sample = np.random.normal(size = (np.shape(data)[0],input_dim))
    sample = sample.reshape(np.shape(data)[0], input_dim, 1, 1)
    sample2 = Variable(torch.from_numpy(sample))
    return sample2
# rand_sample1噪声是直接生成正态分布随机数


criterion=torch.nn.MSELoss()

# 循环训练模型的函数
def train_ConvNet(data):
    data = Variable(data)
    criterion=nn.BCELoss()

    valid = Variable(torch.ones(data.size(0), 1)).float().cpu()
    fake = Variable(torch.zeros(data.size(0), 1)).float().cpu()

    data = data.type(dtype)
    noise_z = rand_sample1(np.random.rand(np.shape(data)[0])).type(dtype)
    # noise_z = torch.cat((noise_z, target1),dim=1)
    optimizerD.zero_grad()
    output1 = netG(noise_z)
    # output1 = torch.cat((output1,target2),dim=1)
    output = netD(output1.detach())
    loss1 = criterion(output, fake)
    loss1.backward()  # 反向传播
    # optimizerD.step()
    # print(np.shape(output1),np.shape(target),np.shape(data),np.shape(label))
    output = netD(data)
    loss2 = criterion(output, valid)
    dis_loss = loss1+loss2
    loss2.backward()  # 反向传播
    # dis_loss.backward()
    optimizerD.step()

    for p in netD.parameters():
        p.data.clamp_(-0.15,0.15)

    optimizerG.zero_grad()  # 清空梯度
    noise_z = rand_sample1(np.random.rand(np.shape(data)[0])).type(dtype)
    # noise_z = torch.cat((noise_z, target1),dim=1)
    output1 = netG(noise_z)  # 神经网络完成一次前馈的计算过程，得到预测输出output
    # output1 = output1.cuda()
    # output1 = torch.cat((output1,target2),dim=1)
    output = netD(output1)  # 用识别器网络来做分类
    # output = output.squeeze(dim=1)
    loss = criterion(output, valid)  # 将output与标签target比较，计算误差
    loss.backward()  # 反向传播
    optimizerG.step()  # 一步随机梯度下降算法
    return loss



########################
# 循环训练 ##############
########################
D_loss = []
G_loss = []
train_loss = []
step=0
for epoch in range(801):
    d_epoch_loss = 0
    g_epoch_loss = 0
    count = len(dataloader)
    print("epoch start")
    t1 = time.time()
    for batch_idx, data in enumerate(dataloader):
        # if np.shape(data)[0] > input_dim:
        data = Variable(data)
        data = data.to(device)
        size = data.size(0)

        loss = train_ConvNet(data)
        train_loss.append(loss.cpu().data.numpy())
        # train_rights.append(right) #将计算结果装到列表容器train_rights中
        step += 1
    t2 = time.time()
    print('Epoch is %.4d' % epoch)
    print("net finish: : %.4f" % (t2 - t1))

##########################
# 保存模型#################
##########################
    if (epoch) in range(0,801,5):
        torch.save(netG.state_dict(), "D:/Projects/GAN/GAN_RealData/GAN_param/U20/netG_%d"%(epoch))