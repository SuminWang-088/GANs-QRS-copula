import os
import argparse

import torch
import torch.nn as nn
from torch.autograd import Variable
import seaborn as sns

import random,numpy.random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import qmc
from torch.utils.data import Dataset,DataLoader
from scipy import linalg
from torch.utils.data import Dataset,DataLoader
import math
import time

#######################################
#初始化参数 #############################
#######################################


model1=torch.load("D:/Projects/GAN/GAN_RealData/GAN_param/U10_param/netG_%d" % 170)
print(model1)