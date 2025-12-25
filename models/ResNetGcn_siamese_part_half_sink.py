from __future__ import absolute_import

import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd import Variable
from torch.nn.parameter import Parameter
from torch import Tensor
import torchvision
import torchvision.models as models
import random
import math
__all__ = ['ResNet50Gcn_siamese_part_half_sink']
#from .resnet import ResNet, BasicBlock, Bottleneck, ResNetNonLocal

class Sinkhorn(nn.Module):
    """
    BiStochastic Layer turns the input matrix into a bi-stochastic matrix.
    Parameter: maximum iterations max_iter
               a small number for numerical stability epsilon
    Input: input matrix s
    Output: bi-stochastic matrix s
    """
    '''
    输入：通常是 Voting 层输出的 softmax 归一化后的亲和性矩阵。
    Sinkhorn 归一化:通过多次迭代,对矩阵的行和列分别做归一化,使得最终输出的矩阵每行每列的和都接近1(即双随机矩阵)。
    输出：一个适合做最优分配/排列的概率矩阵，便于后续做组成员的最优匹配。
    为模型增加一个 Sinkhorn 层，用于将亲和性矩阵进一步归一化为双随机矩阵，便于做组成员的最优匹配和排列推理。这是群体重识别等任务中常用的排列优化工具。
    '''
    def __init__(self, max_iter=10, epsilon=1e-4):
        super(Sinkhorn, self).__init__()
        self.max_iter = max_iter
        self.epsilon = epsilon

    def forward(self, s, nrows=None, ncols=None, exp=False, exp_alpha=20, dummy_row=False, dtype=torch.float32):
        batch_size = s.shape[0]

        if dummy_row:
            dummy_shape = list(s.shape)
            dummy_shape[1] = s.shape[2] - s.shape[1]
            s = torch.cat((s, torch.full(dummy_shape, 0.).to(s.device)), dim=1)
            new_nrows = ncols
            for b in range(batch_size):
                s[b, nrows[b]:new_nrows[b], :ncols[b]] = self.epsilon
            nrows = new_nrows

        row_norm_ones = torch.zeros(batch_size, s.shape[1], s.shape[1], device=s.device)  # size: row x row
        col_norm_ones = torch.zeros(batch_size, s.shape[2], s.shape[2], device=s.device)  # size: col x col
        for b in range(batch_size):
            row_slice = slice(0, nrows[b] if nrows is not None else s.shape[2])
            col_slice = slice(0, ncols[b] if ncols is not None else s.shape[1])
            row_norm_ones[b, row_slice, row_slice] = 1
            col_norm_ones[b, col_slice, col_slice] = 1

        # for Sinkhorn stacked on last dimension
        if len(s.shape) == 4:
            row_norm_ones = row_norm_ones.unsqueeze(-1)
            col_norm_ones = col_norm_ones.unsqueeze(-1)

        s += self.epsilon

        for i in range(self.max_iter):
            if exp:
                s = torch.exp(exp_alpha * s)
            if i % 2 == 1:
                # column norm
                sum = torch.sum(torch.mul(s.unsqueeze(3), col_norm_ones.unsqueeze(1)), dim=2)
            else:
                # row norm
                sum = torch.sum(torch.mul(row_norm_ones.unsqueeze(3), s.unsqueeze(1)), dim=2)

            tmp = torch.zeros_like(s)
            for b in range(batch_size):
                row_slice = slice(0, nrows[b] if nrows is not None else s.shape[2])
                col_slice = slice(0, ncols[b] if ncols is not None else s.shape[1])
                tmp[b, row_slice, col_slice] = 1 / sum[b, row_slice, col_slice]
            s = s * tmp

        if dummy_row and dummy_shape[1] > 0:
            s = s[:, :-dummy_shape[1]]

        return s

class Voting(nn.Module):
    """
    Voting Layer computes a new row-stotatic matrix with softmax. A large number (alpha) is multiplied to the input
    stochastic matrix to scale up the difference.
    Parameter: value multiplied before softmax alpha
               threshold that will ignore such points while calculating displacement in pixels pixel_thresh
    Input: permutation or doubly stochastic matrix s
           ///point set on source image P_src
           ///point set on target image P_tgt
           ground truth number of effective points in source image ns_gt
    Output: softmax matrix s
    """
    '''
        作用是对亲和性矩阵(affinity matrix)进行“投票”归一化处理。
        会对输入的亲和性矩阵 s(通常是组间或组内的相似性分数)进行 softmax 操作，并用一个较大的系数(如 alpha=200)放大分数差异，使得 softmax 更“尖锐”，即更接近于 one-hot。
        这样可以突出最相关的匹配关系，常用于排列推理、匹配优化等任务。
    '''
    def __init__(self, alpha=200, pixel_thresh=None):
        super(Voting, self).__init__()
        self.alpha = alpha # 用于放大 softmax 输入的系数
        self.softmax = nn.Softmax(dim=-1)  # Voting among columns
        '''
        对最后一维执行softmax
        这里的 dim=-1 表示对最后一个维度进行 softmax 操作,通常是对每个节点的相似性分数进行归一化处理。
        输入形状为 [batch_size, num_candidates]，则对每个样本的 num_candidates 个得分进行归一化，输出概率分布。
        '''
        self.pixel_thresh = pixel_thresh # 像素阈值，用于过滤低置信度结果

    def forward(self, s, nrow_gt, ncol_gt=None):
        ret_s = torch.zeros_like(s) # 初始化一个与输入 s （相似度矩阵）形状相同的零张量 ret_s，用于存储 softmax 结果。
        # filter dummy nodes
        for b, n in enumerate(nrow_gt): #遍历每个 batch（组），n 表示该 batch 中有效节点的数量。
            if ncol_gt is None:
                ret_s[b, 0:n, :] = \
                    self.softmax(self.alpha * s[b, 0:n, :])
            else:
                ret_s[b, 0:n, 0:ncol_gt[b]] =\
                    self.softmax(self.alpha * s[b, 0:n, 0:ncol_gt[b]])

        return ret_s

class Affinity(nn.Module):
    """
    计算两个特征矩阵之间的亲和性矩阵(Affinity Matrix)。亲和性矩阵常用于衡量样本间的相似性
    Affinity Layer to compute the affinity matrix from feature space.
    M = X * A * Y^T
    Parameter: scale of weight d
    Input: feature X, Y
    Output: affinity matrix M
    """
    def __init__(self, d):
        super(Affinity, self).__init__()
        self.d = int(d) #特征维度，决定了矩阵 A 的大小
        self.A = Parameter(Tensor(self.d, self.d)) ## 初始化一个可学习的参数矩阵 A，大小为 d x d
        #Parameter：将A定义为一个可学习的参数，这意味着在训练过程中，PyTorch会自动计算A的梯度并更新其值。
        self.reset_parameters() #初始化参数

    def reset_parameters(self): # 参数初始化方法
        stdv = 1. / math.sqrt(self.d) # stdv = 1/√d
        self.A.data.uniform_(-stdv, stdv) # 将矩阵 A 的值初始化为均匀分布，范围在 -stdv 到 stdv 之间
        self.A.data += torch.eye(self.d) #将初始化后的矩阵A 加上单位矩阵，使A初期初始时接近单位矩阵。
        #这使得在训练初期，亲和性矩阵M近似于 X * I * Y^T，即 M 接近于 X 和 Y 的内积。有助于模型在训练初期表现更稳定。

    def forward(self, X, Y):
        assert X.shape[2] == Y.shape[2] == self.d #确保输入特征矩阵 X 和 Y 的最后一个维度与参数 A 的大小一致
        #M = torch.matmul(X, self.A)
        M = torch.matmul(X, (self.A + self.A.transpose(0, 1)) / 2)  #X * A  
        '''
            symmetric_A = (self.A + self.A.transpose(0, 1)) / 2
            将矩阵 self.A 强制转换为对称矩阵(即 A = A^T)。
            对称矩阵在计算相似度时更常见，因为它保证了 M[i,j] = M[j,i]（即样本 i 与 j 的相似度等于 j 与 i 的相似度）。
            torch.matmul(X, symmetric_A) 等价于 X·A
        '''
        M = torch.matmul(M, Y.transpose(1, 2)) # M = X * A * Y^T
        '''
            X:形状为 [batch_size=2, num_samples_X=3, feature_dim=4]。
            Y:形状为 [batch_size=2, num_samples_Y=5, feature_dim=4]。
            A:形状为 [4, 4] 的可学习对称矩阵。
            则输出 M的形状为 [2, 3, 5],表示每个批次中,X的 3 个样本与 Y的 5 个样本之间的相似度。
        '''
        return M
        

def sampler_fn(adj):
    n = adj.size(0) #节点数量 有几个真实行人
    #print(adj.data)
    adj = adj.data>0 #将邻接矩阵转换为布尔矩阵，表示是否存在边
    n_max = adj.sum(dim=0).max() - 1 #adj.sum(dim=0)：计算每个节点的邻居数量。.max()：取最大值。- 1：表示去掉自身
    nei = [] #存储所有节点的邻居节点索引
    for i in range(n):
        tmp = [j for j in range(n) if adj[i,j]>0 and j != i]#获取节点i的有效邻居（排除自身且有边相连的节点）
        if len(tmp) != n_max:#如果节点 i 的邻居数量不等于 n_max，则进行补齐
            while(len(tmp)<n_max):
                tmp += tmp #如果邻居数量小于 n_max，复制自身直到数量达到或超过n_max [1, 2, 3] -> [1, 2, 3, 1, 2, 3]
            random.shuffle(tmp)#打乱邻居节点的顺序
            tmp = tmp[0:n_max]#取前 n_max 个邻居
        nei += tmp# #将所有节点的邻居索引添加到 nei 列表中
    return nei

class BatchedGraphSAGEMean1(nn.Module):
    def __init__(self, infeat, outfeat, use_bn=True, mean=False, add_self=False): 
        '''
            infeat:输入特征维度。
            outfeat:输出特征维度。
            use_bn:是否使用批量归一化(BatchNorm)。
            mean:是否使用均值聚合（代码中未实际使用，可能用于后续扩展）。
            add_self:是否在聚合时包含自身特征（代码中未实际使用，可能用于后续扩展）。
        '''
        super(BatchedGraphSAGEMean1, self).__init__()
        self.add_self = add_self
        self.use_bn = use_bn
        self.mean = mean
        self.aggregator = True 
        '''
            是否使用聚合器(Aggregator)来处理图数据。这是一个标记属性，用于标识该模块的核心功能是聚合操作,明确标记该模块的核心功能
            在复杂的图神经网络中，模型可能包含多种类型的模块（如聚合层、池化层、分类层等），通过设置这个标记，可以：
            简化模块识别：在后续代码中，可以通过检查 module.aggregator 快速判断一个模块是否为聚合层。
            条件执行：例如，在某些方法中可能需要对所有聚合层进行特殊处理：
        '''
        #print(infeat,outfeat)infeat 和 outfeat 仅用于初始化线性层（如 self.W_x），之后不再需要在其他方法中引用，因此无需保存为类属性。
        #如果不需要在 forward 或其他方法中访问输入 / 输出维度，显式保存这些值会增加代码冗余。
        self.W_x = nn.Linear(infeat, outfeat, bias=True) #对应公式三中W矩阵
        '''
            对节点自身特征进行线性变换。作用：将每个节点原始特征(如ResNet提取的特征)投影到隐藏空间,为后续聚合做准备
            功能：实现线性变换 
            y=xWT+b 其中：
            x是输入特征,维度为 infeat。1*2048
            W是可学习的权重矩阵,维度为 [outfeat, infeat]。 128*2048
            b是可学习的偏置向量,维度为 outfeat。 1*128
            y是输出特征,维度为 outfeat。 1*128
        '''
        nn.init.xavier_uniform_(self.W_x.weight, gain=nn.init.calculate_gain('relu'))
        '''
        通过 nn.init.xavier_uniform_ 函数对 W_x 的权重进行初始化，使用 Xavier 均匀分布初始化方法。
        这行代码对上面定义的线性层的权重参数进行初始化。
        xavier_uniform_ 是一种常用的权重初始化方法(Xavier均匀分布初始化)，有助于保持前向和反向传播时的方差稳定，防止梯度消失或爆炸。
        gain=nn.init.calculate_gain('relu') 表示根据激活函数类型(这里是 ReLU)自动调整初始化的缩放因子，使其更适合 ReLU 激活
        '''
        self.W_neib = nn.Linear(infeat, outfeat, bias=True) #对应公式三中的W矩阵
        '''
            对邻居节点特征进行线性变换。作用：对邻居节点特征(如mean聚合后的邻居特征)进行映射,提取邻域信息。
        '''
        nn.init.xavier_uniform_(self.W_neib.weight, gain=nn.init.calculate_gain('relu'))

        self.W_relative = nn.Linear(infeat, outfeat, bias=True) #对应公式9中的W矩阵
        '''
            对**节点与其邻居或跨图节点的“相对特征”**进行线性变换。
            作用：编码节点与邻居（或跨图节点）之间的差异性或关系性特征，通常是节点特征与邻居特征的差值或其他关系特征。
        '''
        nn.init.xavier_uniform_(self.W_relative.weight, gain=nn.init.calculate_gain('relu'))

        if self.use_bn:
            self.bn = nn.BatchNorm1d(3*outfeat) 
            '''
            PyTorch 中的 1D 批量归一化层，用于处理形状为 [batch_size, num_features] 的特征（通常是线性层或全连接层的输出）
            如果 use_bn 为 True,则在该层后面添加一个一维的批量归一化层,特征维度为 3*outfeat。
            在 BatchedGraphSAGEMean1 的 forward 里，节点的最终特征是将三部分（自身特征、邻居特征、相对特征）拼接得到的，
            每一部分都是 outfeat 维度，所以拼接后的特征维度为 outfeat + outfeat + outfeat = 3*outfeat,因此批量归一化层的输入维度为 3*outfeat。
            '''
            #self.bn = nn.BatchNorm1d(16)

    def forward(self, x1, x2, adj1, adj2):
        #print(adj.shape) 一个列表，列表里面有batchsize个图的邻接矩阵
        #print(x1.shape)# [8, 5, 4, 2048]，可理解为 [batch, instances, parts, features]
        #xshape = x1.shape
        #x1 = x1.view(x1.shape[0], x1.shape[1], -1)
        #x2 = x2.view(x2.shape[0], x2.shape[1], -1)
        #print(x1.shape)
        b = x1.size(0) #batch size
        parts = x1.size(2) #每个图的部分数量
        #print(b)
        #print(len(adj))
        h_k_list1 = []
        h_k_list2 = []
        for i in range(b):
            # first graph in the pair
            sample_size1 = adj1[i].size(0)#adj1[i] 是节点 i 的邻居列表 size(0) 返回邻居的数量
            idx_neib1 = sampler_fn(adj1[i]) #调用采样函数获取节点 i 的邻居索引
            x_neib1 = x1[i, idx_neib1, ].contiguous() #获取节点 i 的邻居特征
            #print(x_neib1.shape)   #[sample_size1 * n_max, parts, features] n_max 是每个节点的邻居数（补齐后）
            x_neib1 = x_neib1.view(sample_size1, -1, x_neib1.size(1), x_neib1.size(2)) 
            #print(x_neib1.shape) #将邻居特征重塑为 [sample_size1, n_max, parts, features] 的形状
            x_neib1 = x_neib1.mean(dim=1) #沿维度 1（邻居分组维度）求平均，将多个邻居的特征聚合为一个。
            #print(x_neib1.shape) # [sample_size1, parts, features] 计算每个部分的平均特征
            # second graph in the pair
            sample_size2 = adj2[i].size(0)
            idx_neib2 = sampler_fn(adj2[i])
            x_neib2 = x2[i, idx_neib2,].contiguous()
            x_neib2 = x_neib2.view(sample_size2, -1, x_neib2.size(1), x_neib2.size(2))
            x_neib2 = x_neib2.mean(dim=1)

            # calculate between graph message
            x1_valid = x1[i, :sample_size1, :] #i 表示当前 batch 的索引，sample_size1 是当前 batch 中第一个图的真实节点数量（即有效实例数）
            x2_valid = x2[i, :sample_size2, :] #表示：取第 i 个 batch 的前 sample_size1 个实例的所有 part 和所有特征，形状为 [sample_size1, parts, features]

            # concatenate part features
            x1_valid = x1_valid.contiguous() #内存连续化，确保数据在内存中是连续存储的
            x2_valid = x2_valid.contiguous()
            x1_valid = x1_valid.view(x1_valid.shape[0], -1) #将特征展平为二维 [sample_size1, parts * features]
            x2_valid = x2_valid.view(x2_valid.shape[0], -1)
            # to verify that the cosine similarity is implemented correctly
            '''
            cos = nn.CosineSimilarity()
            for ii in range(sample_size1):
                for jj in range(sample_size2):
                    sim = cos(x1_valid[ii].unsqueeze(0), x2_valid[jj].unsqueeze(0))
                    print(sim)
            '''
            x1_valid_s = x1_valid.unsqueeze(2).expand(sample_size1, x1_valid.size(1), sample_size2)
            x2_valid_s = x2_valid.permute(1, 0).contiguous()
            x2_valid_s = x2_valid_s.unsqueeze(0).expand(sample_size1, x1_valid.size(1), sample_size2)
            cos = nn.CosineSimilarity(dim=1, eps=1e-6)
            sim = cos(x1_valid_s, x2_valid_s)
            att1 = F.softmax(sim, dim=1)
            att2 = F.softmax(sim.transpose(1,0).contiguous(), dim=1)
            mu1 = x1_valid - torch.matmul(att1, x2_valid)
            mu2 = x2_valid - torch.matmul(att2, x1_valid)
            #print(mu1.shape, mu2.shape)
            mu1 = mu1.view(mu1.shape[0], parts, -1)
            mu2 = mu2.view(mu2.shape[0], parts, -1)

            # calculate within graph and inter graph message
            h_k1 = torch.cat((self.W_x(x1[i, :sample_size1, :]), self.W_neib(x_neib1), self.W_relative(mu1)), 2).unsqueeze(0)
            h_k_junk1 = torch.cat((self.W_x(x1[i, sample_size1:, :]), self.W_x(x1[i, sample_size1:, :]), self.W_x(x1[i, sample_size1:, :])), 2).unsqueeze(
                0)

            h_k2 = torch.cat((self.W_x(x2[i, :sample_size2, :]), self.W_neib(x_neib2), self.W_relative(mu2)), 2).unsqueeze(0)
            h_k_junk2 = torch.cat((self.W_x(x2[i, sample_size2:, :]), self.W_x(x2[i, sample_size2:, :]), self.W_x(x2[i, sample_size2:, :])), 2).unsqueeze(
                0)
            
            h_k1 = torch.cat((h_k1, h_k_junk1), 1)
            h_k_list1.append(h_k1)

            h_k2 = torch.cat((h_k2, h_k_junk2), 1)
            h_k_list2.append(h_k2)

        h_k_f1 = torch.cat(h_k_list1, dim=0)
        h_k_f2 = torch.cat(h_k_list2, dim=0)
        #print(h_k_f.shape)

        h_k_f1 = F.normalize(h_k_f1, dim=3, p=2)
        h_k_f1 = F.relu(h_k_f1)
        h_k_f2 = F.normalize(h_k_f2, dim=3, p=2)
        h_k_f2 = F.relu(h_k_f2)
        #print(h_k_f1.shape)
        if self.use_bn:
            h_k_f1 = h_k_f1.view(-1, h_k_f1.size(2), h_k_f1.size(3))
            #self.bn = nn.BatchNorm1d(h_k.size(1))
            h_k_f1 = self.bn(h_k_f1.permute(0,2,1).contiguous())
            #print(h_k.shape)
            h_k_f1 = h_k_f1.permute(0, 2, 1)
            #print(h_k.shape)
            h_k_f1 = h_k_f1.view(b, -1, h_k_f1.size(1), h_k_f1.size(2))

            h_k_f2 = h_k_f2.view(-1, h_k_f2.size(2), h_k_f2.size(3))
            h_k_f2 = self.bn(h_k_f2.permute(0, 2, 1).contiguous())
            # print(h_k.shape)
            h_k_f2 = h_k_f2.permute(0, 2, 1)
            h_k_f2 = h_k_f2.view(b, -1, h_k_f2.size(1), h_k_f2.size(2))

        h_k_f1 = h_k_f1.contiguous()
        #print(h_k_f1.shape)
        h_k_f2 = h_k_f2.contiguous()
        #h_k_f1 = h_k_f1.view(xshape[0], xshape[1], xshape[2], -1)
        #h_k_f2 = h_k_f2.view(xshape[0], xshape[1], xshape[2], -1)
        return h_k_f1, h_k_f2 #是两个图的最终特征表示，分别包含每个节点的聚合特征，形状为 [batch_size, instances, parts, features][8, 5, 4, 384]

class BatchedGAT_cat2(nn.Module):
    def __init__(self, infeat, outfeat, use_bn=True, mean=False, add_self=False):
        super(BatchedGAT_cat2, self).__init__()
        '''
            infeat:输入特征的维度。
            outfeat:输出特征的维度。
            use_bn:是否使用批量归一化(BatchNorm),默认为 True。
            mean:是否使用均值聚合(暂未实际用到)。
            add_self:是否包含自身特征(暂未实际用到)。
        '''
        self.add_self = add_self
        self.use_bn = use_bn
        self.mean = mean
        self.aggregator = True #标记该模块为聚合层（方便后续代码识别和处理）
        self.num_head = 4 #多头注意力机制的头数，表示每个节点会用4个不同的注意力头进行特征聚合。
        #这里的4个head是对每个part都用4个注意力头，而不是“每个头只关注一个part”。
        self.W_x = nn.Linear(infeat, outfeat, bias=True) #对节点自身特征进行线性变换 
        nn.init.xavier_uniform_(self.W_x.weight, gain=nn.init.calculate_gain('relu'))

        self.W_neib = nn.Linear(infeat, outfeat, bias=True) #对邻居节点特征进行线性变换
        nn.init.xavier_uniform_(self.W_neib.weight, gain=nn.init.calculate_gain('relu'))

        self.W_a = nn.ModuleList([nn.Linear(2*infeat, 1, bias=False) for i in range(self.num_head)])
        '''
            nn.ModuleList:PyTorch 中用于存储多个子模块的容器，会自动跟踪子模块的参数，使其能被优化器更新（类似列表，但专为模块设计）。 
            列表生成式：创建 self.num_head 个(代码中为 4 个)nn.Linear 层，形成 “多头” 结构。
            每个 nn.Linear 的作用：作为注意力评分函数，输入是拼接后的特征，输出是该头的注意力分数。
            计算节点间的重要性权重(注意力分数)eijp 或eig^pq,为注意力归一化(计算注意力权重)做准备
            在图注意力网络(GAT)中,通常会将中心节点特征和邻居节点特征拼接(concatenate)后输入到注意力权重网络,所以输入维度是两倍的节点特征维度。
            论文公式3中的 ϕ函数（多头实现），对拼接特征做线性变换。
        '''
        for i in range(self.num_head):
            nn.init.xavier_uniform_(self.W_a[i].weight, gain=nn.init.calculate_gain('relu'))

        self.alpha = 0.2
        self.leakyrelu = nn.LeakyReLU(self.alpha) 
        ''' 
            LeakyReLU 激活函数，带有负斜率 alpha=0.2,用于增加非线性特性。
            LeakyReLU 是 ReLU 激活函数的变体，解决了 ReLU 在负区间梯度消失的问题。
        '''
        if self.use_bn:
            self.bn = nn.BatchNorm1d(2 * (self.num_head + 1) * outfeat)
            '''
            self.num_head + 1:每个节点特征经过多头注意力聚合后,除了 num_head 个注意力头的输出，还会拼接原始特征或其他分支的输出。
            乘以2:模型是孪生结构(Siamese)，每次处理一对图(如pimgs1和pimgs2),在特征归一化时会将两组特征拼接在一起进行归一化处理,所以要乘以2。
            再乘以 outfeat:每个分支的特征维度。
            '''

    def forward(self, x1, x2, adj1, adj2):
        b = x1.size(0)
        h_k_list1 = []
        h_k_list2 = []
   
        # first image in pair
        #x = self.W_x(x)
        for i in range(b):
            sample_size1 = adj1[i].size(0)
            idx_neib1 = sampler_fn(adj1[i])
            x_neib1 = x1[i, idx_neib1, :].contiguous()
            x_neib1 = x_neib1.view(sample_size1, -1, x_neib1.size(1), x_neib1.size(2))
            #print(x_neib.shape)

            # Inner part attention 
            a1_input1 = torch.cat((x1[i, :sample_size1, :].unsqueeze(1).repeat(1, sample_size1-1, 1, 1), x_neib1), 3)
            #print(a_input.shape)
            h1_k1 = self.W_x(x1[i, :sample_size1, :].unsqueeze(0))
            h1_k_junk1 = self.W_x(x1[i, sample_size1:, :].unsqueeze(0))

            for j in range(self.num_head):
                e = self.leakyrelu(self.W_a[j](a1_input1.permute(0,2,1,3)).squeeze(3)) # 计算注意力分数
                #print(e.shape)
                attention= F.softmax(e, dim=2) # 对注意力分数进行 softmax 归一化 计算注意力权重
                #print(attention.shape)
                h_prime = torch.matmul(attention.unsqueeze(2), x_neib1.permute(0, 2, 1, 3))
                #print(h_k.shape)
                #print(h_prime.shape)
                h1_k1 = torch.cat((h1_k1, self.W_neib(h_prime.permute(2, 0, 1, 3))), 3)
                h1_k_junk1 = torch.cat((h1_k_junk1, self.W_neib(x1[i, sample_size1:, :].unsqueeze(0))), 3)
            h1_k1 = torch.cat((h1_k1, h1_k_junk1), 1)
            #h_k_list.append(h_k)

            # Inner part + inter part attention
            x_neib1 = x_neib1.permute(0, 2, 1, 3).contiguous() # (s, s-1, p, d)
            x_neib1 = x_neib1.view(x_neib1.size(0) * x_neib1.size(1), x_neib1.size(2), x_neib1.size(3)) # (sp, s-1, d)
            #print(x.shape)
            #print(x[i, :sample_size, :].shape)
            a1_input2 = torch.cat((x1[i, :sample_size1, :].contiguous().view(-1, x1.size(3)).unsqueeze(1).repeat(1, sample_size1 - 1, 1), x_neib1), 2) # (sp, s-1, 2d)
            h1_k2 = self.W_x(x1[i, :sample_size1, :].unsqueeze(0)) #(1, s, p, d_h)
            h1_k_junk2 = self.W_x(x1[i, sample_size1:, :].unsqueeze(0)) # (1, s*, p, d_h)
            for j in range(self.num_head):
                e = self.leakyrelu(self.W_a[j](a1_input2).squeeze(2)) #(sp, s-1)
                attention = F.softmax(e, dim=1) #(sp, s-1)
                h_prime = torch.matmul(attention.unsqueeze(1), x_neib1) #(sp, 1, d)
                h_prime = h_prime.permute(1, 0, 2).contiguous() #(1, sp, d)
                h_prime = h_prime.view(h_prime.size(0), sample_size1, -1, h_prime.size(2)) #(1, s, p, d)
                h1_k2 = torch.cat((h1_k2, self.W_neib(h_prime)), 3)
                h1_k_junk2 = torch.cat((h1_k_junk2, self.W_neib(x1[i, sample_size1:, :].unsqueeze(0))), 3)
            h1_k2 = torch.cat((h1_k2, h1_k_junk2), 1)
            h_k_list1.append(torch.cat((h1_k1, h1_k2), 3))

        h_k_f1 = torch.cat(h_k_list1, dim=0)

        h_k_f1 = F.normalize(h_k_f1, dim=3, p=2)
        h_k_f1 = F.relu(h_k_f1)
        if self.use_bn:
            h_k_f1 = h_k_f1.view(-1, h_k_f1.size(2), h_k_f1.size(3))
            h_k_f1 = self.bn(h_k_f1.permute(0, 2, 1).contiguous())
            # print(h_k.shape)
            h_k_f1 = h_k_f1.permute(0, 2, 1)
            h_k_f1 = h_k_f1.view(b, -1, h_k_f1.size(1), h_k_f1.size(2))
        
        # second image in pair
        #x = self.W_x(x)
        for i in range(b):
            sample_size2 = adj2[i].size(0)
            idx_neib2 = sampler_fn(adj2[i])
            x_neib2 = x2[i, idx_neib2, :].contiguous()
            x_neib2 = x_neib2.view(sample_size2, -1, x_neib2.size(1), x_neib2.size(2))
            #print(x_neib.shape)

            # Inner part attention 
            a2_input1 = torch.cat((x2[i, :sample_size2, :].unsqueeze(1).repeat(1, sample_size2-1, 1, 1), x_neib2), 3)
            #print(a_input.shape)
            h2_k1 = self.W_x(x2[i, :sample_size2, :].unsqueeze(0))
            h2_k_junk1 = self.W_x(x2[i, sample_size2:, :].unsqueeze(0))

            for j in range(self.num_head):
                e = self.leakyrelu(self.W_a[j](a2_input1.permute(0,2,1,3)).squeeze(3))
                #print(e.shape)
                attention= F.softmax(e, dim=2)
                #print(attention.shape)
                h_prime = torch.matmul(attention.unsqueeze(2), x_neib2.permute(0, 2, 1, 3))
                #print(h_k.shape)
                #print(h_prime.shape)
                h2_k1 = torch.cat((h2_k1, self.W_neib(h_prime.permute(2, 0, 1, 3))), 3)
                h2_k_junk1 = torch.cat((h2_k_junk1, self.W_neib(x2[i, sample_size2:, :].unsqueeze(0))), 3)
            h2_k1 = torch.cat((h2_k1, h2_k_junk1), 1)
            #h_k_list.append(h_k)

            # Inner part + inter part attention
            x_neib2 = x_neib2.permute(0, 2, 1, 3).contiguous() # (s, s-1, p, d)
            x_neib2 = x_neib2.view(x_neib2.size(0) * x_neib2.size(1), x_neib2.size(2), x_neib2.size(3)) # (sp, s-1, d)
            #print(x.shape)
            #print(x[i, :sample_size, :].shape)
            a2_input2 = torch.cat((x2[i, :sample_size2, :].contiguous().view(-1, x2.size(3)).unsqueeze(1).repeat(1, sample_size2 - 1, 1), x_neib2), 2) # (sp, s-1, 2d)
            h2_k2 = self.W_x(x2[i, :sample_size2, :].unsqueeze(0)) #(1, s, p, d_h)
            h2_k_junk2 = self.W_x(x2[i, sample_size2:, :].unsqueeze(0)) # (1, s*, p, d_h)
            for j in range(self.num_head):
                e = self.leakyrelu(self.W_a[j](a2_input2).squeeze(2)) #(sp, s-1)
                attention = F.softmax(e, dim=1) #(sp, s-1)
                h_prime = torch.matmul(attention.unsqueeze(1), x_neib2) #(sp, 1, d)
                h_prime = h_prime.permute(1, 0, 2).contiguous() #(1, sp, d)
                h_prime = h_prime.view(h_prime.size(0), sample_size2, -1, h_prime.size(2)) #(1, s, p, d)
                h2_k2 = torch.cat((h2_k2, self.W_neib(h_prime)), 3)
                h2_k_junk2 = torch.cat((h2_k_junk2, self.W_neib(x2[i, sample_size2:, :].unsqueeze(0))), 3)
            h2_k2 = torch.cat((h2_k2, h2_k_junk2), 1)
            h_k_list2.append(torch.cat((h2_k1, h2_k2), 3))

        h_k_f2 = torch.cat(h_k_list2, dim=0)

        h_k_f2 = F.normalize(h_k_f2, dim=3, p=2)
        h_k_f2 = F.relu(h_k_f2)
        if self.use_bn:
            h_k_f2 = h_k_f2.view(-1, h_k_f2.size(2), h_k_f2.size(3))
            h_k_f2 = self.bn(h_k_f2.permute(0, 2, 1).contiguous())
            # print(h_k.shape)
            h_k_f2 = h_k_f2.permute(0, 2, 1)
            h_k_f2 = h_k_f2.view(b, -1, h_k_f2.size(1), h_k_f2.size(2))

        return h_k_f1, h_k_f2 #是两个图的最终特征表示，分别包含每个节点的聚合特征，形状为 [batch_size, instances, parts, features][8, 5, 4, 1280]

class ResNet50Gcn_siamese_part_half_sink(nn.Module):
    def __init__(self, num_classes, num_person_classes, loss={'xent'}, **kwargs):
        super(ResNet50Gcn_siamese_part_half_sink, self).__init__()
        self.loss = loss
        resnet50 = torchvision.models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1) #pretrained=True
        self.base = nn.Sequential(*list(resnet50.children())[:-2]) #使用预训练的 ResNet-50 提取图像的通用特征，去掉最后的平均池化层和全连接层
        #[conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc]去掉最后两层 
        self.gap = nn.AdaptiveAvgPool2d(1) #自适应平均池化层（Adaptive Average Pooling），用于将输入的特征图压缩为固定大小（1×1）的特征向量
        '''
            对每个通道(channel)的整个特征图(height*width)求平均值,将其压缩为一个标量值。
            如特征图尺寸为 (batch_size, 2048, 7, 7)，则经过自适应平均池化后变为 (batch_size, 2048, 1, 1)
        '''
        self.feat_dim = 2048 
        '''
        用的是 ResNet-50作为特征提取器,其最后一个卷积层(layer4)的输出通道数为 2048。因此feat_dim 设置为 2048。
        这个属性主要用于统一管理特征维度
        在定义分类头或特征映射层时，需要明确输入维度，此时直接使用 self.feat_dim 即可：
        self.classifier = nn.Linear(self.feat_dim, num_classes)
        self.classifier_person = nn.Linear(self.feat_dim, num_person_classes)
        这样可以确保在整个模型中使用一致的特征维度，避免因为特征维度不匹配而导致的错误。
        '''
        self.part = 4 # 将每个图像划分为 4 个部分进行处理

        # self.num_nodes = 3
        #self.hidden_dim = 1024
        self.hidden_dim = 128 #表示隐藏层的特征维度，即在图神经网络（GCN、GAT等）中，每个节点经过图卷积后输出的特征向量长度为 128。
        # self.adj = torch.ones((self.num_nodes, self.num_nodes))
        # self.adj.requires_gradient = False
        '''
        self.layers = nn.ModuleList([
            BatchedGraphSAGEMean1(self.feat_dim, self.hidden_dim),
            ])
        self.classifier = nn.Linear(2*self.part*self.hidden_dim, num_classes)
        self.classifier_person = nn.ModuleList([nn.Linear(2*self.hidden_dim, num_person_classes) for i in range(self.part)])
        '''
        self.layers = nn.ModuleList([
            # BatchedGAT_cat2(self.feat_dim, self.hidden_dim),
            BatchedGraphSAGEMean1(self.feat_dim, self.hidden_dim),
            BatchedGAT_cat2(3*self.hidden_dim, self.hidden_dim),
            ])
        self.classifier = nn.Linear(2*5*self.part*self.hidden_dim, num_classes)
        '''
            全局分类器
            2:两组（孪生结构）
            5:每组5个人(实例数)
            self.part:每人4个part
            self.hidden_dim:每个part的特征维度128
            num_classes:全局组类别数
        '''
        self.classifier_person = nn.ModuleList([nn.Linear(2*5*self.hidden_dim, num_person_classes) for i in range(self.part)])
        '''
            每个 part 的分类器
            2:两组（孪生结构）
            5:每组5个人(实例数)
            self.hidden_dim:每个part的特征维度128
            num_person_classes:每个part的类别数
            nn.ModuleList:存储多个子模块(这里是多个线性层)。
            循环 for i in range(self.part)：为每个部位创建独立的分类器。
        '''
        
        '''
        self.layers = nn.ModuleList([
            BatchedGcnLayer(self.feat_dim, self.hidden_dim),
        ])
        self.classifier = nn.Linear(self.hidden_dim, num_classes)
        self.classifier_person = nn.Linear(self.hidden_dim, num_person_classes)
        '''
        self.affinity = Affinity(2*5*self.part*self.hidden_dim)
        '''
            实例化了一个 Affinity 层,用于计算两个组(或两张图)之间的特征相似性矩阵(affinity matrix)。
            2:孪生结构，两组(如 x1 和 x2)特征拼接。
            5:每组有5个人(实例数)。
            self.part:每个人被分为4个部分(part)。
            self.hidden_dim:每个part的特征维度(如128)
            所以,2*5*self.part*self.hidden_dim 就是两组所有人、所有part拼接后的总特征维度。
        '''
        self.voting_layer = Voting() # 投票层 对亲和力矩阵进行投票，得到最终的匹配结果
        self.bi_stochastic = Sinkhorn() # 双向随机化层
        '''
            self.affinity 计算组间所有成员的特征相似性（亲和性矩阵）。
            self.voting_layer 对亲和性矩阵做 softmax,使得每一行(或每一列)只有一个值接近1,其余接近0,突出最优匹配关系。
            self.bi_stochastic 用 Sinkhorn 算法将矩阵进一步归一化为双随机矩阵(每行每列和都为1),便于做最优分配/排列。
        '''

    def forward(self, x1, x2, adj1, adj2):
        feat1 = self.base(x1)
        feat2 = self.base(x2)
        '''
         Resnet-50 提取的特征图通常是一个四维张量，形状为 [batch_size, channels, height, width]，例如 [40, 2048, 8, 4]。
         会进行32倍下采样,输出的特征图高度和宽度分别为原图像的1/32。 256x128的输入图像经过ResNet-50处理后,输出的特征图大小为8x4。
        '''
        #print(feat1.shape)
        
        #global_feat1 = self.gap(self.base(x1))
        #global_feat2 = self.gap(self.base(x2))
        '''
        f_p1 = global_feat1
        f_p1 = f_p1.view(f_p1.shape[0], -1)
        f_p2 = global_feat2
        f_p2 = f_p2.view(f_p2.shape[0] , -1)
        '''
        bs = len(adj1) # batch size,即输入图像对的数量

        part_feat1 = F.avg_pool2d(feat1, (int(feat1.size(-2) / self.part), feat1.size(-1))).squeeze()
        '''
            输入特征图 feat1:通常是 CNN 提取的特征，形状为 [batch_size, channels, height, width](例如 [40, 2048, 8, 4])
            kernel_size = (int(feat1.size(-2) / self.part), feat1.size(-1))
            feat1.size(-2)：特征图高度(如 8)。
            self.part:分块数量(如 4)，则窗口高度为 8/4 = 2。
            feat1.size(-1)：特征图宽度(如 4),窗口宽度直接取 4。
            最终池化窗口为 (2, 4)(假设 self.part=4)。
            将特征图沿高度方向等分为 self.part 块（如 4 块），每块进行全局平均池化。
            输入 [40, 2048, 8, 4] → 输出 [40, 2048, 4, 1](每块高度 4,宽度压缩为 1)。
            .squeeze():移除维度为 1 的维度，输出变为 [40, 2048, 4]。
        '''
        f1 = part_feat1.permute(0, 2, 1).contiguous().view(bs, int(part_feat1.shape[0] / bs), self.part, -1)
        '''
            permute(0, 2, 1):交换维度顺序，从 [batch, channels, parts] 变为 [batch, parts, channels]。例如 [40, 2048, 4] → [40, 4, 2048]。
            contiguous():确保张量在内存中连续存储（某些操作如 view 要求张量连续）。
            bs:批次大小(如 8)。
            int(part_feat1.shape[0] / bs) 40/ 8 = 5,即每个批次有 5 个实例。
            self.part:分块数(如 4) 每个实例有 4 个部分。
            -1:自动计算剩余维度(如 2048)。
            最终形状为 [8, 5, 4, 2048]，可理解为 [batch, instances, parts, features]。
        '''
        #print(part_feat1.shape, f1.shape)
        part_feat2 = F.avg_pool2d(feat2, (int(feat2.size(-2) / self.part), feat2.size(-1))).squeeze()
        f2 = part_feat2.permute(0, 2, 1).contiguous().view(bs, int(part_feat2.shape[0] / bs), self.part, -1)
        #f1 = global_feat1.view(bs, int(global_feat1.shape[0] / bs), -1)
        #f2 = global_feat2.view(bs, int(global_feat2.shape[0] / bs), -1)

        for layer in self.layers:
            if isinstance(layer, BatchedGraphSAGEMean1) or isinstance(layer, BatchedGAT_cat2):
                f1, f2 = layer(f1, f2, adj1, adj2)
                #print(f1.shape, f2.shape) 形状为 [batch_size, instances, parts, features] [8, 5, 4, 1280]
                #返回的 instances 是填充过的实例数，而不是每个图的真实实例数。如果需要真实实例数，可以通过邻接矩阵的大小（adj1[i].size(0) 或 adj2[i].size(0)）来获取。
        ns_src = []
        ns_tgt = []
        for adj in adj1: #遍历第一个图的邻接矩阵
            ns_src.append(adj.shape[0]) #记录每个图的有效节点数
        for adj in adj2: #遍历第二个图的邻接矩阵
            ns_tgt.append(adj.shape[0]) #记录每个图的有效节点数
        emb1 = f1.contiguous() #将 f1 的内存布局转换为连续的
        emb1 = emb1.view(emb1.shape[0], emb1.shape[1], -1) #将 f1 的形状调整为 [batch_size, instances, parts * features]，即将 parts 维度展平
        emb2 = f2.contiguous()
        emb2 = emb2.view(emb2.shape[0], emb2.shape[1], -1)
        #print("emb1", emb1.shape, "emb2", emb2.shape)
        s = self.affinity(emb1, emb2)  #计算两个图的亲和力矩阵，形状为 [batch_size, instances_src, instances_tgt]
        #print('affinity', s.shape)
        s = self.voting_layer(s, ns_src, ns_tgt) #对亲和力矩阵进行投票，得到最终的匹配结果，形状仍为 [batch_size, instances_src, instances_tgt]
        #print('voting', s.shape)
        s = self.bi_stochastic(s, ns_src, ns_tgt) #双向随机化，得到双随机矩阵，形状仍为 [batch_size, instances_src, instances_tgt]

        f_p1 = f1.contiguous()
        f_p1 = f_p1.view(f_p1.shape[0] * f_p1.shape[1], f_p1.shape[2], -1) #将 f1 的形状调整为 [batch_size * instances, parts, features]，即将 instances 维度展平
        #print(f_p1.shape)
        f_p2 = f2.contiguous()
        f_p2 = f_p2.view(f_p2.shape[0] * f_p2.shape[1], f_p2.shape[2], -1)

        # readout
        f1_list = []
        for i in range(f1.shape[0]): #遍历第一个图的所有实例
            sample_size1 = adj1[i].size(0) #记录每个实例的有效节点数
            f_tmp = torch.mean(f1[i, :sample_size1], 0) 
            '''
            f1[i, :sample_size1] 的形状为 [sample_size1, parts, features]
            torch.mean(..., 0):对 f1[i, :sample_size1] 的第 0 维（即节点维度）进行平均
            计算的是第 i 个图中所有有效节点的特征均值,结果的形状为 [parts, features]。
            '''
            f_tmp = f_tmp.view(f_tmp.shape[0], -1) #将 [parts, features] 展平为 [parts, features]，不改变形状，但确保了张量的内存布局是连续的。
            f1_list.append(f_tmp.unsqueeze(0)) #unsqueeze(0)：在 f_tmp 的第 0 维前插入一个新维度，将其形状从 [parts, features] 变为 [1, parts, features]
            #并添加到 f1_list 中，为后续拼接所有图的全局特征做准备。
        f1 = torch.cat(f1_list, 0) #将所有实例的全局特征拼接在一起，形成一个新的张量，形状为 [batch_size, parts, features]
        f1 = f1.view(f1.shape[0], -1) #将 f1 的形状调整为 [batch_size, parts * features]，即将 parts 维度展平

        f2_list = []
        for i in range(f2.shape[0]):
            sample_size2 = adj2[i].size(0)
            f_tmp = torch.mean(f2[i, :sample_size2], 0)
            f_tmp = f_tmp.view(f_tmp.shape[0], -1)
            f2_list.append(f_tmp.unsqueeze(0))

        f2 = torch.cat(f2_list, 0)
        f2 = f2.view(f2.shape[0], -1)

        y_g1 = self.classifier(f1) #是第一个图的全局分类结果。它的形状为 [batch_size, num_classes]，表示每个图属于某个类别的概率分布
        y_g2 = self.classifier(f2)
        #y = self.classifier(f)
        y_p1_list = []
        f_p1_list = []
        for i in range(self.part): #遍历每个 part
            f_p1_list.append(f_p1[:, i, :])
            '''
            f_p1 是第一个图的所有实例的部分特征，形状为 [batch_size * instances, parts, features]。
            f_p1[:, i, :] 表示取出第 i 个部分的特征，形状为 [batch_size * instances, features]
            f_p1_list.append(f_p1[:, i, :]):将第 i 个部分的特征添加到 f_p1_list 中。f_p1_list 是一个列表，用于存储每个部分的特征。
            '''
            y_p1_list.append(self.classifier_person[i](f_p1[:,i,:]))
            '''
            self.classifier_person[i] 是一个线性分类器(nn.Linear),专门用于对第 i 个部分的特征进行分类
            输入是第 i 个部分的特征 [batch_size * instances, features]，输出是分类结果，形状为 [batch_size * instances, num_person_classes]
            将第 i 个部分的分类结果添加到 y_p1_list 中。
            '''

        y_p2_list = []
        f_p2_list = []
        for i in range(self.part):
            f_p2_list.append(f_p2[:, i, :])
            y_p2_list.append(self.classifier_person[i](f_p2[:,i,:]))

        if not self.training: #如果模型不在训练模式
            return f1, f2, f_p1_list, f_p2_list

        #y_p1 = self.classifier_person(f_p1)
        #y_p2 = self.classifier_person(f_p2)

        #y_g1 = self.classifier(f1)
        #y_g2 = self.classifier(f2)

        return f1, f2, f_p1_list, f_p2_list, y_p1_list, y_p2_list, y_g1, y_g2, s
        
