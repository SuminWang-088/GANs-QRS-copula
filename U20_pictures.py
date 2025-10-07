import pandas as pd
import numpy as np
import matplotlib.pyplot as plt




###############
#### 箱线图 ####
###############
U20_GAN_CvM=pd.read_csv('D:/Projects/GAN/GAN_RealData/boxplot_data/boxplot_data_GAN/U20_GAN.csv')
U20_GAN_CvM=np.array(U20_GAN_CvM).flatten()

U20_GMMN_CvM=pd.read_csv("D:/Projects/GAN/GAN_RealData/boxplot_data/boxplot_data_GMMN/U20_gmmn_CvM.csv")
U20_GMMN_CvM=np.array(U20_GMMN_CvM).flatten()

U20_gumCop_CvM=pd.read_csv('D:/Projects/GAN/GAN_RealData/boxplot_data/boxplot_data_Copula/group_20_gumbel_CvM.csv')
U20_gumCop_CvM=np.array(U20_gumCop_CvM).flatten()

U20_clayCop_CvM=pd.read_csv('D:/Projects/GAN/GAN_RealData/boxplot_data/boxplot_data_Copula/group_20_clayton_CvM.csv')
U20_clayCop_CvM=np.array(U20_clayCop_CvM).flatten()

U20_tCop_CvM=pd.read_csv('D:/Projects/GAN/GAN_RealData/boxplot_data/boxplot_data_Copula/group_20_t_CvM.csv')
U20_tCop_CvM=np.array(U20_tCop_CvM).flatten()



fig,ax=plt.subplots()

data=[U20_GAN_CvM, U20_GMMN_CvM,U20_gumCop_CvM, U20_clayCop_CvM, U20_tCop_CvM]
bplot1=ax.boxplot(data,patch_artist=True,medianprops=dict(color='grey',linewidth=1))
ax.set_xticklabels(["GAN", "GMMN", "Gumbel Copula", "Clayton Copula", "t Copula"],fontsize=8.5)
plt.ylabel('Test Statistic')
plt.title('d=20, test statistic')
plt.yscale('log',base=2)
colors=['Red','Cyan','Blue','Green','Yellow']

for patch, color in zip(bplot1['boxes'], colors):
    patch.set_facecolor(color)

plt.show()










###############
#### 折线图 ####
###############

GAN_es_sd=pd.read_csv('D:/Projects/GAN/GAN_RealData/linechart_data/U20/GAN_es_sd.csv')
GMMN_es_sd=pd.read_csv('D:/Projects/GAN/GAN_RealData/linechart_data/U20/U20_gmmn_es_sd.csv')
gumCop_es_sd=pd.read_csv('D:/Projects/GAN/GAN_RealData/linechart_data/U20/gumCop_es_sd.csv')
clayCop_es_sd=pd.read_csv('D:/Projects/GAN/GAN_RealData/linechart_data/U20/clayCop_es_sd.csv')
tCop_es_sd=pd.read_csv('D:/Projects/GAN/GAN_RealData/linechart_data/U20/tCop_es_sd.csv')

GAN_VaR_sd=pd.read_csv('D:/Projects/GAN/GAN_RealData/linechart_data/U20/GAN_VaR_sd.csv')
GMMN_VaR_sd=pd.read_csv('D:/Projects/GAN/GAN_RealData/linechart_data/U20/U20_gmmn_VaR_sd.csv')
gumCop_VaR_sd=pd.read_csv('D:/Projects/GAN/GAN_RealData/linechart_data/U20/gumCop_VaR_sd.csv')
clayCop_VaR_sd=pd.read_csv('D:/Projects/GAN/GAN_RealData/linechart_data/U20/clayCop_VaR_sd.csv')
tCop_VaR_sd=pd.read_csv('D:/Projects/GAN/GAN_RealData/linechart_data/U20/tCop_VaR_sd.csv')



fig,ax=plt.subplots()


x_axis=[1000,2000,5000,10000,20000,50000,100000]
x=[1,2,3,4,5,6,7]
x_indx=['1000','2000','5000','10000','20000','50000','100000']


plt.plot(x,GAN_es_sd,'r*--',alpha=0.5,linewidth=0.7,label='GAN')
plt.plot(x,GMMN_es_sd,'co--',alpha=0.5,linewidth=0.7,label='GMMN')
plt.plot(x,gumCop_es_sd,'bo--',alpha=0.5,linewidth=0.7,label='Gumbel Copula PRS')
plt.plot(x,clayCop_es_sd,'go--',alpha=0.5,linewidth=0.7,label='Clayton Copula PRS')
plt.plot(x,tCop_es_sd,'yo--',alpha=0.5,linewidth=0.7,label='t Copula PRS')

_ =plt.xticks(x,x_indx)

plt.legend()
plt.title('d=20, standard deviation of expected shortfall function',fontsize= 10)
plt.xlabel('n_gen',fontsize = 10)
# plt.xticks(x_axis)
plt.yscale('log',base=2)
plt.ylabel('Standard Deviation of Expected Shortfall Function',fontsize = 10)
plt.show()









# fig,ax=plt.subplots()
#
#
# x_axis=[1000,2000,5000,10000,20000,50000,100000]
# x=[1,2,3,4,5,6,7]
# x_indx=['1000','2000','5000','10000','20000','50000','100000']
#
#
# plt.plot(x,GAN_VaR_sd,'r*--',alpha=0.5,linewidth=1,label='GAN')
# plt.plot(x,GMMN_VaR_sd,'co--',alpha=0.5,linewidth=1,label='GMMN')
# # plt.plot(x,gumCop_VaR_sd,'bo--',alpha=0.5,linewidth=1,label='Gumbel Copula PRS')
# # plt.plot(x,clayCop_VaR_sd,'go--',alpha=0.5,linewidth=1,label='Clayton Copula PRS')
# # plt.plot(x,tCop_VaR_sd,'yo--',alpha=0.5,linewidth=1,label='t Copula PRS')
#
# _ =plt.xticks(x,x_indx)
#
# plt.legend()
# plt.title('Portfolios of d=10 Case, value at risk function',fontsize= 15)
# plt.xlabel('n_gen',fontsize = 10)
# # plt.xticks(x_axis)
# plt.ylabel('Standard Deviation of Value at Risk Function',fontsize = 10)
# plt.show()