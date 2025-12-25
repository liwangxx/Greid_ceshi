import os
import sys
import time
import datetime
import argparse
import os.path as osp
import transforms as T
import numpy as np


import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.autograd import Variable
from torch.optim import lr_scheduler
from dataset_road import RoadGroup
from dataset import CUHKGroup
from utils import AverageMeter, Logger, save_checkpoint, WarmupMultiStepLR, re_ranking, build_adj, build_pairs, build_pairs_correspondence
from samplers import RandomIdentitySampler
from losses import CrossEntropyLabelSmooth, TripletLoss, ContrastiveLoss, TripletLossFilter, PermutationLoss
from eval_metrics import evaluate, evaluate_person
import models
import torch.nn.functional as F


parser = argparse.ArgumentParser(description='Train video model with cross entropy loss')
# Datasets
parser.add_argument('-d', '--dataset', type=str, default='road-group')
parser.add_argument('-j', '--workers', default=4, type=int,
                    help="number of data loading workers (default: 4)")
parser.add_argument('--height', type=int, default=224,
                    help="height of an image (default: 224)")
parser.add_argument('--width', type=int, default=224,
                    help="width of an image (default: 112)")
# Optimization options
parser.add_argument('--max-epoch', default=200, type=int,
                    help="maximum epochs to run")
parser.add_argument('--start-epoch', default=0, type=int,
                    help="manual epoch number (useful on restarts)")
parser.add_argument('--train-batch', default=8, type=int,
                    help="train batch size")
parser.add_argument('--test-batch', default=1, type=int, help="has to be 1")
parser.add_argument('--gallery-batch', default=16, type=int, help="gallery batch size")
parser.add_argument('--lr', '--learning-rate', default=0.0003, type=float,
                    help="initial learning rate, use 0.0001 for rnn, use 0.0003 for pooling and attention")
parser.add_argument('--stepsize', default=70, type=int,
                    help="stepsize to decay learning rate (>0 means this is enabled)")
parser.add_argument('--gamma', default=0.1, type=float,
                    help="learning rate decay")
parser.add_argument('--weight-decay', default=5e-04, type=float,
                    help="weight decay (default: 5e-04)")
parser.add_argument('--margin', type=float, default=0.3, help="margin for triplet loss")
parser.add_argument('--num-instances', type=int, default=2,
                    help="number of instances per identity must be = 2 ")
parser.add_argument('--htri-only', action='store_true', default=False,
                    help="if this is True, only htri loss is used in training")
parser.add_argument('--xent-only', type=bool, default=False,
                    help="if this is True, only xent loss is used in training")
parser.add_argument('--data-root', type=str, default='dataset/Road_Group/images', help='root path of the images')

# Architecture
parser.add_argument('-a', '--arch', type=str, default='resnet50gcn_siamese_part_half_sink', help="resnet503d, resnet50tp, resnet50ta, resnetrnn")
parser.add_argument('--pool', type=str, default='avg', choices=['avg', 'max'])
parser.add_argument('--pretrained-model', type=str, default='', help='for test')


# Miscs
parser.add_argument('--print-freq', type=int, default=10, help="print frequency")
parser.add_argument('--seed', type=int, default=1, help="manual seed")
parser.add_argument('--evaluate', type=bool, default=False, help="evaluation only")
parser.add_argument('--eval-step', type=int, default=200,
                    help="run evaluation for every N epochs (set to -1 to test after training)")
parser.add_argument('--save-dir', type=str, default='log1')
parser.add_argument('--use-cpu', action='store_true', help="use cpu")
parser.add_argument('--gpu-devices', default='0', type=str, help='gpu device ids for CUDA_VISIBLE_DEVICES')
parser.add_argument('--warmup', action='store_true', help='use warming up scheduler')

args = parser.parse_args()

def main():
    torch.manual_seed(args.seed) #设置cpu随机种子，确保实验的可重复性
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_devices #设置可见的GPU设备 如"0,1"表示使用第0和第1号GPU，必须在初始化torch.cuda之前设置（通常放在代码最开头）
    use_gpu = torch.cuda.is_available() #检查是否有可用的GPU设备，如果有则使用GPU，否则使用CPU
    if args.use_cpu: use_gpu = False

    if not args.evaluate:
        sys.stdout = Logger(osp.join(args.save_dir, 'log_train.txt'))
    else:
        sys.stdout = Logger(osp.join(args.save_dir, 'log_test.txt'))
    print("==========\nArgs:{}\n==========".format(args))

    if use_gpu:
        print("Currently using GPU {}".format(args.gpu_devices))
        cudnn.benchmark = True#启用 CuDNN 的自动优化器：CuDNN 会根据输入数据的大小，自动选择最优的卷积算法（如 Winograd、FFT 等），加速前向传播 适用输入数据尺寸固定时
        torch.cuda.manual_seed_all(args.seed)#设置所有可见GPU的随机种子（与 CPU 种子args.seed一致），确保在多GPU训练时每个GPU上的随机数生成器都使用相同的种子
    else:
        print("Currently using CPU (GPU is highly recommended)")

    #print("Initializing dataset {}".format(args.dataset))
    # dataset = data_manager.init_dataset(name=args.dataset)

    transform_train = T.Compose([
        T.Random2DTranslation(args.height, args.width),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(0.5)
    ])
    transform_train_p = T.Compose([
        T.Random2DTranslation(256, 128),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(0.5)
    ])

    transform_test = T.Compose([
        T.Resize((args.height, args.width)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    transform_test_p = T.Compose([
        T.Resize((256, 128)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
        
   
    train_file = 'data/road_train.pkl'
    test_file = 'data/road_test.pkl'
    # gallery_file = 'data/road_gallery.pkl'
    data_root = args.data_root
    # 使用数据集的前50%
    dataset_train = RoadGroup(train_file, data_root, True, transform_train, transform_train_p, use_subset=1)
    dataset_test = RoadGroup(test_file, data_root, False, transform_test, transform_test_p, use_subset=1)
    dataset_query = RoadGroup(test_file, data_root, False, transform_test, transform_test_p, use_subset=1)
    # dataset_gallery = RoadGroup(gallery_file, data_root, False, transform_test, transform_test_p, use_subset=0.4)


    pin_memory = True if use_gpu else False # pin_memory=True表示将数据加载到固定内存中，这样可以加速数据传输到GPU的速度，通常在使用GPU时设置为True

    if args.xent_only:
        trainloader = DataLoader(
        dataset_train,
        batch_size=args.train_batch, shuffle=True, num_workers=args.workers,
        pin_memory=pin_memory, drop_last=True,
    )
    else:
        trainloader = DataLoader( #这里的 DataLoader 会不断调用 dataset_train 的 __getitem__ 方法来获取每一个样本（或每个 batch 的样本）
            dataset_train,
            sampler=RandomIdentitySampler(dataset_train, num_instances=args.num_instances),
            batch_size=args.train_batch, num_workers=args.workers,
            pin_memory=pin_memory, drop_last=True,
        )

    queryloader = DataLoader(
        dataset_test,
        batch_size=args.test_batch, shuffle=False, num_workers=args.workers,
        pin_memory=pin_memory, drop_last=False,
    )

    querygalleryloader = DataLoader(
        dataset_query,
        batch_size=args.gallery_batch, shuffle=False, num_workers=args.workers,
        pin_memory=pin_memory, drop_last=True,
    )

    '''galleryloader = DataLoader(
        dataset_gallery,
        batch_size=args.gallery_batch, shuffle=False, num_workers=args.workers,
        pin_memory=pin_memory, drop_last=True,
     )'''

    print("Initializing model: {}".format(args.arch))
    if args.xent_only: #根据参数xent_only的值来决定是否只使用交叉熵损失函数 并models.init_model(...)根据配置参数动态生成模型后续训练、测试等流程都用的这个model变量
        # model = models.init_model(name=args.arch, num_classes=dataset_train.num_train_gids, loss={'xent'})
        model = models.init_model(name=args.arch, num_classes=dataset_train.num_train_gids, loss={'xent'})
    else:
        # model = models.init_model(name=args.arch, num_classes=dataset_train.num_train_gids, loss={'xent', 'htri'})
        model = models.init_model(name=args.arch, num_classes=dataset_train.num_train_gids,
                                  num_person_classes=dataset_train.num_train_pids, loss={'xent', 'htri'})
        #dataset_train.num_train_gids 这是训练集中的身份数（gids）
        #dataset_train.num_train_pids 这是训练集中的人员数（pids） 
    #criterion_xent = CrossEntropyLabelSmooth(num_classes=dataset_train.num_train_gids, use_gpu=use_gpu)
    #criterion_xent_person = CrossEntropyLabelSmooth(num_classes=dataset_train.num_train_pids, use_gpu=use_gpu)
    
    if os.path.exists(args.pretrained_model):
        print("Loading checkpoint from '{}'".format(args.pretrained_model))
        checkpoint = torch.load(args.pretrained_model) #用PyTorch的 torch.load 加载模型权重文件，返回一个字典,包含模型权重 (state_dict)、优化器状态、训练轮次等信息。
        model_dict = model.state_dict() # 获取当前模型的参数（权重）字典,它包含了模型的所有可学习参数。
        pretrain_dict = checkpoint['state_dict'] # 从加载的检查点中提取预训练模型的参数字典。
        pretrain_dict = {k:v for k, v in pretrain_dict.items() if k in model_dict} # 只保留那些在当前模型字典中存在的参数，这样可以避免加载不匹配的参数。
        model_dict.update(pretrain_dict) #用预训练模型的参数更新当前模型的参数
        model.load_state_dict(model_dict)#将更新后的状态字典应用到当前模型

    criterion_xent = nn.CrossEntropyLoss(ignore_index=-1) # CrossEntropyLoss是一个用于多分类任务的损失函数，它计算预测类别与真实类别之间的交叉熵损失。
    criterion_xent_person = nn.CrossEntropyLoss(ignore_index=-1) #同上 ignore_index=-1表示标签为-1的样本（如补齐的虚拟成员）在计算损失时会被忽略，不参与梯度更新。
    criterion_htri = TripletLoss(margin=args.margin)#定义三元组损失（Triplet Loss），用于度量学习，拉近同类样本距离、拉远异类样本距离。margin是三元组损失的超参数 
    criterion_pair = ContrastiveLoss(margin=args.margin)#定义对比损失（Contrastive Loss），用于判别样本对是否属于同一类。
    criterion_htri_filter = TripletLossFilter(margin=args.margin)#定义带过滤机制的三元组损失，通常用于过滤掉无效或难以学习的三元组，提高训练效率和效果。
    criterion_permutation = PermutationLoss()#定义排列损失（Permutation Loss），用于处理组内成员顺序不确定的问题，常见于群体重识别等任务。

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr,
                                 weight_decay=args.weight_decay)#只对模型中 requires_grad=True 的参数进行优化（即只优化需要梯度的参数，通常是可学习参数）。
                                                                #这样可以避免冻结层或不需要训练的参数被错误地更新。

    if args.stepsize > 0:
        if args.warmup: #学习率调度器
        # 修复：适合Road Group的warmup配置
            if args.max_epoch <= 300: 
                scheduler = WarmupMultiStepLR(optimizer, [100, 200], warmup_iters=20) #在训练初期缓慢增加学习率，然后在特定轮次降低学习率
            else:
                scheduler = WarmupMultiStepLR(optimizer, [150, 300, 450], warmup_iters=30)
        else:
            scheduler = lr_scheduler.StepLR(optimizer, step_size=args.stepsize, gamma=args.gamma) #每经过 step_size 轮，学习率乘以 gamma

    start_epoch = args.start_epoch

    if use_gpu:
        model = nn.DataParallel(model).cuda()#nn.DataParallel是PyTorch中用于多GPU训练的模块，它可以将模型复制到多个GPU上，并在每个GPU上并行处理输入数据。
        ''' 将模型复制到每个可用的 GPU 上
            将输入批次数据按 GPU 数量分割（如 batch_size=64,有 4 个 GPU,则每个 GPU 处理 16 张图像）
            每个 GPU 独立计算前向传播
            收集所有 GPU 的输出，在主 GPU 上计算损失和反向传播
            同步梯度更新所有 GPU 上的模型参数
            model:要并行化的模型
            device_ids:可选参数，指定使用哪些 GPU(默认使用所有可见 GPU)
            output_device:可选参数，指定输出结果的 GPU(默认使用第一个 GPU)
        '''
    if args.evaluate:
        print("Evaluate only")
        test_gcn_person_batch(model, queryloader, querygalleryloader, args.pool, use_gpu)
        #test_gcn_batch(model, queryloader, querygalleryloader, galleryloader, args.pool, use_gpu)
        #test_gcn(model, queryloader, galleryloader, args.pool, use_gpu)
        #test(model, queryloader, galleryloader, args.pool, use_gpu)
        return
    epoch_times = []
    start_time = time.time()
    best_rank1 = -np.inf
    for epoch in range(start_epoch, args.max_epoch):
        #print("==> Epoch {}/{}  lr:{}".format(epoch + 1, args.max_epoch, scheduler.get_lr()[0]))
        epoch_start_time = time.time()
        print("==> Epoch {}/{} 开始训练...".format(epoch + 1, args.max_epoch))
        train_gcn(model, criterion_xent, criterion_xent_person, criterion_pair, criterion_htri_filter, criterion_htri, criterion_permutation, optimizer, trainloader, use_gpu)
        #train(model, criterion_xent, criterion_htri, optimizer, trainloader, use_gpu)

        if args.stepsize > 0: scheduler.step()
        epoch_end_time = time.time()
        epoch_time = epoch_end_time - epoch_start_time
        epoch_times.append(epoch_time)

        # 计算平均每个epoch时间和预计剩余时间
        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        remaining_epochs = args.max_epoch - (epoch + 1)
        estimated_remaining_time = remaining_epochs * avg_epoch_time

        # 转换为时:分:秒格式
        hours = int(estimated_remaining_time // 3600)
        minutes = int((estimated_remaining_time % 3600) // 60)
        seconds = int(estimated_remaining_time % 60)

        print("====> Epoch {}/{} 完成".format(epoch + 1, args.max_epoch))
        print("      每轮平均耗时: {:.2f}s".format(avg_epoch_time))
        print("      预计剩余时间: {:02d}:{:02d}:{:02d}".format(hours, minutes, seconds))

        if args.eval_step > 0 and (epoch + 1) % args.eval_step == 0 or (epoch + 1) == args.max_epoch:
            print("==> Test")
            rank1 = test_gcn_person_batch(model, queryloader, querygalleryloader, args.pool, use_gpu)
            #rank1 = test_gcn(model, queryloader, galleryloader, args.pool, use_gpu=False)
            #rank1 = test(model, queryloader, galleryloader, args.pool, use_gpu)
            is_best = rank1 > best_rank1
            if is_best: best_rank1 = rank1
            
            if use_gpu:
                state_dict = model.module.state_dict()
            else:
                state_dict = model.state_dict()
            save_checkpoint({
                'state_dict': state_dict,
                'rank1': rank1,
                'epoch': epoch,
            }, is_best, osp.join(args.save_dir, 'checkpoint_ep' + str(epoch + 1) + '.pth.tar'))

    elapsed = round(time.time() - start_time)
    elapsed = str(datetime.timedelta(seconds=elapsed))
    print("Finished. Total elapsed time (h:m:s): {}".format(elapsed))

def train_gcn(model, criterion_xent, criterion_xent_person, criterion_pair, criterion_htri_filter, criterion_htri, criterion_permutation, optimizer, trainloader, use_gpu):
    model.train() #将模型设置为训练模式，这会启用 dropout 和 batch normalization 等层的训练行为, self.training 属性自动同步，无需手动传递参数。
    losses = AverageMeter() #用于计算损失的平均值

    num_nodes = 5 #每个图的节点数
    #adj = torch.ones((num_nodes, num_nodes))
    #if use_gpu:
    #    adj = adj.cuda()
    #adj = Variable(adj)
    #adj.requires_gradient = False

    for batch_idx, (imgs, gids, pimgs, pids, _) in enumerate(trainloader):#遍历训练集的每一个batch 对于getitem的返回值 batchsize为8 所以8个为一组
        '''
        batch_size 指的是每次迭代从数据加载器(DataLoader)中获取的样本数量。当你设置 batch_size=8 时,trainloader 每次迭代会返回 8 个样本的数据
        imgs:全局场景图像,形状：[8, 3, H, W],含义:8 张全局图像，每张图像有 3 个通道(RGB),尺寸为 H*W  tensor类型
        gids:组 ID(Group ID),形状:[8],含义:8 张图像对应的组标签(例如，同一个摄像头下的不同帧属于同一组) tensor([32, 32, 18, 18, 14, 14,  2,  2])
        pimgs:局部图像,形状:[8, 5, 3, H, W],含义:8 张图像的局部区域，每张图像有 5 个局部区域，每个区域有 3 个通道(RGB),尺寸为 H*W  tensor类型
        pids:局部 ID(Part ID),形状:[5, 8],含义:8 张图像的局部区域对应的标签(例如，同一组内的不同局部区域可能有相同的标签) 后面转换成标准的 [8, 5] 形式
        _ : 其他信息(如时间戳等),通常在数据集中不需要使用,所以用下划线(_)来表示忽略
        pids = [    # 这里dataloader会按列堆叠 a11 a12 a13 a14 a15是一个图的pid  这个pids是一个列表,每个元素是一个张量,表示每个样本的局部区域ID
                tensor([a11, a21, ..., a81]),  # 第1个成员,8个样本
                tensor([a12, a22, ..., a82]),  # 第2个成员,8个样本
                ...
                tensor([a15, a25, ..., a85])   # 第5个成员,8个样本
                ]   list of tensors
        '''
        
        pids = torch.cat(pids, dim=0) # 将局部 ID 列表拼接成一个张量,形状为 [8*5]，即每个图像的所有局部区域的 ID 为tensor类型
        pids = pids.view(num_nodes, -1).permute(1, 0) #把拼接后的 [40] 一维张量，变成 [8, 5] 的二维张量，每一行对应一个样本的5个成员pid，方便后续按样本处理。

        # build per image adj
        adj = build_adj(pids) #为样本构建邻接矩阵,每个样本的局部区域之间的关系,返回一个列表，每个元素是一个形状为 [n, n] 的邻接矩阵,只包括真实行人的。
        #print(adj)    #adj是一个包含多个 NumPy 数组（邻接矩阵）的列表
        adj_new = []
        for adj0 in adj: #遍历每个样本的邻接矩阵
            adj0 = torch.from_numpy(adj0) #将 NumPy 数组转换为 PyTorch 张量  可能的问题：建议手动指定类型（如 .float()还是.int()），避免精度问题
            #print(adj0.shape) [n, n] 形状的张量，n真实行人数量
            if use_gpu:
                adj0 = adj0.cuda() #如果使用GPU，将张量移动到GPU上
                #adj0 = Variable(adj0) #将张量转换为可训练的变量 现在 PyTorch 中不需要显式使用 Variable，因为张量本身就可以自动跟踪梯度
                adj0.requires_grad = False #设置requires_grad=False，表示在反向传播时不需要计算该张量的梯度 不影响结果只是提高速度减少内存使用
            #print(adj0)
            adj_new.append(adj0) # #将每个样本的邻接矩阵添加到 adj_new 列表中
        #print(adj_new) #adj_new长度为batchsize是一个列表，每个元素是一个形状为 [n, n] 的张量，n是真实行人数量

        #imgs1, imgs2, gids1, gids2, pimgs1, pimgs2, pids1, pids2, adj1, adj2, siamese_target = build_pairs(imgs, gids, pimgs, pids, adj_new)
        imgs1, imgs2, gids1, gids2, pimgs1, pimgs2, pids1, pids2, adj1, adj2, siamese_target, sinkhorn_target = build_pairs_correspondence(imgs, gids, pimgs, pids, adj_new)
        '''
        训练过程中，把一个 batch 的数据(imgs, gids, pimgs, pids, adj_new)按一定规则生成成对的数据，用于“孪生网络”或“对比学习”训练。
        imgs1, imgs2:配对后的全局图像（两组）
        gids1, gids2:配对后的组ID(两组)
        pimgs1, pimgs2:配对后的局部图像（两组）
        pids1, pids2:配对后的局部ID(两组)
        adj1, adj2:配对后的邻接矩阵（两组） 是列表 列表里面包括batchsize个样本的邻接矩阵 每个邻接矩阵是tensor类型
        siamese_target:孪生网络的标签（如是否同组/同人）
        sinkhorn_target:Sinkhorn排列损失的目标(用于排列不变性学习)
        '''
        pids1 = pids1.reshape(-1)#将pids1从二维张量变为一维张量，形状为 [8*5]，即每个图像的所有局部区域的 ID
        pids2 = pids2.reshape(-1)#将pids2从二维张量变为一维张量，形状为 [8*5]，即每个图像的所有局部区域的 ID
        #print(pids)
        if use_gpu:
            pimgs1, pids1, pimgs2, pids2 = pimgs1.cuda(), pids1.cuda(), pimgs2.cuda(), pids2.cuda()
            gids1, gids2 = gids1.cuda(), gids2.cuda()
            siamese_target = siamese_target.cuda()
            sinkhorn_target = sinkhorn_target.cuda()
        #pimgs1, pids1 = Variable(pimgs1), Variable(pids1) #将局部图像和对应的局部ID转换为可训练的变量 PyTorch 0.4及以后版本，Variable 和 Tensor 已经合并
        #pimgs2, pids2 = Variable(pimgs2), Variable(pids2) #将局部图像和对应的局部ID转换为可训练的变量
        b, s, c, h, w = pimgs1.size() #获取局部图像的批次大小、行人数量、通道数、高度和宽度
        #pimgs = pimgs.permute(1, 0, 2, 3, 4).contiguous()
        pimgs1 = pimgs1.view(b * s, c, h, w) #将局部图像从 [b, s, c, h, w] 变为 [b*s, c, h, w]，即每个批次的所有局部区域的图像
        pimgs2 = pimgs2.view(b * s, c, h, w)# 将局部图像从 [b, s, c, h, w] 变为 [b*s, c, h, w]，即每个批次的所有局部区域的图像

        #features = model(pimgs, adj)
        if args.xent_only:
            outputs = model(pimgs, adj_new)
            #loss = criterion_xent(outputs, pids)
            loss = criterion_xent(outputs, gids)
        else:
            # combine hard triplet loss with cross entropy loss
            features1, features2, features_p1, features_p2, outputs_p1, outputs_p2, outputs_g1, outputs_g2, sinkhorn_matrix = model(pimgs1, pimgs2, adj1, adj2)
            #print(outputs.size(), features.size())
            #xent_loss = criterion_xent(outputs, pids)
            #htri_loss = criterion_htri(features, pids)
            #xent_loss = criterion_xent(outputs, gids)
            #htri_loss = criterion_htri(features, gids)
            xent_loss_p1 = torch.sum(torch.stack([criterion_xent_person(o_p1, pids1) for o_p1 in outputs_p1]))
            xent_loss_p2 = torch.sum(torch.stack([criterion_xent_person(o_p2, pids2) for o_p2 in outputs_p2]))
            htri_loss_p1 = torch.sum(torch.stack([criterion_htri_filter(f_p1, pids1) for f_p1 in features_p1]))
            htri_loss_p2 = torch.sum(torch.stack([criterion_htri_filter(f_p2, pids2) for f_p2 in features_p2]))
            #xent_loss_p2 = criterion_xent_person(outputs_p2, pids2)
            htri_loss_g1 = criterion_htri(features1, gids1)
            htri_loss_g2 = criterion_htri(features2, gids2)
            xent_loss_g1 = criterion_xent(outputs_g1, gids1)
            xent_loss_g2 = criterion_xent(outputs_g2, gids2)
            pair_loss = criterion_pair(features1, features2, siamese_target)
            permutation_loss = criterion_permutation(sinkhorn_matrix, sinkhorn_target, adj1, adj2, siamese_target)
            #loss = xent_loss_p1 + xent_loss_p2 + pair_loss + xent_loss_g1 + xent_loss_g2
            #loss = xent_loss_p1 + xent_loss_p2 + pair_loss + xent_loss_g1 + xent_loss_g2 + htri_loss_g1 + htri_loss_g2 + 0.2*htri_loss_p1 + 0.2*htri_loss_p2
            #loss = xent_loss_p1 + xent_loss_p2 + pair_loss + xent_loss_g1 + xent_loss_g2 + htri_loss_p1 + htri_loss_p2 + htri_loss_g1 + htri_loss_g2 + 0.05*permutation_loss
            #loss = xent_loss_p1 + xent_loss_p2 + pair_loss
            loss = (xent_loss_p1 + xent_loss_p2 + xent_loss_g1 + xent_loss_g2 + 0.1 * (htri_loss_p1 + htri_loss_p2) + htri_loss_g1 + htri_loss_g2) 
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.update(loss.data.item(), pids.size(0))

        if (batch_idx+1) % args.print_freq == 0:
            print("Batch {}/{}\t Loss {:.6f} ({:.6f})".format(batch_idx+1, len(trainloader), losses.val, losses.avg))

def test_gcn(model, queryloader, galleryloader, pool, use_gpu, ranks=[1, 5, 10, 20]):
    model.eval()

    q_pids, q_camids = [], []
    g_pids, g_camids = [], []

    for batch_idx, (_, gids, pimgs, pids, camids) in enumerate(queryloader):
        q_pids.extend(gids)
        q_camids.extend(camids)
    q_pids = np.asarray(q_pids)
    q_camids = np.asarray(q_camids)
    max_qcam = camids + 1

    for batch_idx, (_, gids, pimgs, pids, camids) in enumerate(galleryloader):
        g_pids.extend(gids)
        g_camids.extend(camids + max_qcam)
    g_pids = np.asarray(g_pids)
    g_camids = np.asarray(g_camids)

    m, n = q_pids.shape[0], g_pids.shape[0]
    distmat = torch.zeros((m, m + n))
    
    g_camids = np.concatenate((q_camids, g_camids), axis=0)
    g_pids = np.concatenate((q_pids, g_pids), axis=0) 

    with torch.no_grad():
        for batch_idx, (_, gids, pimgs, pids, camids) in enumerate(queryloader):
            if use_gpu:
                pimgs = pimgs.cuda()
            pimgs = Variable(pimgs)
            # b=1, n=number of clips, s=16
            b, s, c, h, w = pimgs.size()
            #pimgs = pimgs.permute(1, 0, 2, 3, 4)
            assert(b==1)
            pimgs = pimgs.view(s, c, h, w)
            num_nodes = s
            adj = torch.ones((num_nodes, num_nodes))
            if use_gpu:
                adj = adj.cuda()
            adj = Variable(adj)


            for batch_idx_q, (_, gids_q, pimgs_q, pids_q, camids_q) in enumerate(queryloader):
                if use_gpu:
                    pimgs_q = pimgs_q.cuda()
                pimgs_q = Variable(pimgs_q)
                # pimgs = pimgs.permute(1, 0, 2, 3, 4)
                b, s, c, h, w = pimgs_q.size()
                pimgs_q = pimgs_q.view(s, c, h, w)
                assert (b == 1)
                num_nodes = s
                adj_q = torch.ones((num_nodes, num_nodes))
                if use_gpu:
                    adj_q = adj_q.cuda()
                adj_q = Variable(adj_q)
                features1, features2 = model(pimgs, pimgs_q, [adj], [adj_q]) #只接收前两个值
                #dist = torch.pow(features1, 2).sum(dim=1, keepdim=True) + \
                #          torch.pow(features2, 2).sum(dim=1, keepdim=True).t()
                #dist.addmm_(1, -2, features1, features2.t())
                #print(dist)
                dist = F.pairwise_distance(features1, features2)
                #print(dist)
                distmat[batch_idx, batch_idx_q] = dist

            for batch_idx_g, (_, gids_g, pimgs_g, pids_g, camids_g) in enumerate(galleryloader):
                if use_gpu:
                    pimgs_g = pimgs_g.cuda()
                pimgs_g = Variable(pimgs_g)
                # pimgs = pimgs.permute(1, 0, 2, 3, 4)
                b, s, c, h, w = pimgs_g.size()
                pimgs_g = pimgs_g.view(s, c, h, w)
                assert (b == 1)
                num_nodes = s
                adj_g = torch.ones((num_nodes, num_nodes))
                if use_gpu:
                    adj_g = adj_g.cuda()
                adj_g = Variable(adj_g)
                features1, features2 = model(pimgs, pimgs_g, [adj], [adj_g])
                #dist = torch.pow(features1, 2).sum(dim=1, keepdim=True) + \
                #          torch.pow(features2, 2).sum(dim=1, keepdim=True).t()
                #dist.addmm_(1, -2, features1, features2.t())
                #print(dist)
                dist = F.pairwise_distance(features1, features2)
                #print(dist)
                distmat[batch_idx, batch_idx_g + m] = dist
    distmat = distmat.numpy()
    #print(distmat)

    print("Computing CMC and mAP")
    cmc, mAP = evaluate(distmat, q_pids, g_pids, q_camids, g_camids)

    print("Results ----------")
    print("mAP: {:.1%}".format(mAP))
    print("CMC curve")
    for r in ranks:
        print("Rank-{:<3}: {:.1%}".format(r, cmc[r-1]))
    print("------------------")

    '''
    dist_qq = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, m) + \
              torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, m).t()
    dist_qq.addmm_(1, -2, qf, qf.t())
    dist_qq = dist_qq.numpy()

    dist_gg = torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, n) + \
              torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, n).t()
    dist_gg.addmm_(1, -2, gf, gf.t())
    dist_gg = dist_gg.numpy()

    dist_re_rank = re_ranking(distmat, dist_qq, dist_gg)

    print("Computing CMC and mAP")
    cmc, mAP = evaluate(dist_re_rank, q_pids, g_pids, q_camids, g_camids)

    print("Results ----------")
    print("mAP: {:.1%}".format(mAP))
    print("CMC curve")
    for r in ranks:
        print("Rank-{:<3}: {:.1%}".format(r, cmc[r-1]))
    print("------------------")
    '''

    return cmc[0]


def test_gcn_person_batch(model, queryloader, querygalleryloader,  pool, use_gpu, ranks=[1, 5, 10, 20]):
    model.eval()

    g_bs = 16

    q_pids, q_pids_p, q_camids, q_camids_p = [], [], [], []
    g_pids, g_pids_p, g_camids, g_camids_p = [], [], [], []
    for batch_idx, (_, gids, pimgs, pids, camids, _) in enumerate(queryloader):
        q_pids.extend(gids)
        q_pids_p.extend(pids)
        q_camids.extend(camids)
        # Fix tensor conversion issue: extract scalar value from tensor if needed
        if hasattr(camids, 'item'):
            # camids is a tensor, extract scalar value
            camid_value = camids.item()
        elif isinstance(camids, (list, tuple)) and len(camids) > 0:
            # camids is a list/tuple, get first element
            if hasattr(camids[0], 'item'):
                camid_value = camids[0].item()
            else:
                camid_value = camids[0]
        else:
            # fallback: use as is
            camid_value = camids
        q_camids_p.extend([camid_value] * len(pids))
    #print(camids)
    q_pids = np.asarray(q_pids)
    q_pids_p = np.asarray(q_pids_p)
    q_pids_p = np.squeeze(q_pids_p)
    q_camids = np.asarray(q_camids)
    q_camids_p = np.asarray(q_camids_p)
    # Fix tensor conversion issue for max_qcam
    if hasattr(camids, 'item'):
        max_qcam = camids.item() + 1
    elif isinstance(camids, (list, tuple)) and len(camids) > 0:
        if hasattr(camids[0], 'item'):
            max_qcam = camids[0].item() + 1
        else:
            max_qcam = camids[0] + 1
    else:
        max_qcam = camids + 1
    print(q_pids.shape, q_pids_p.shape, q_camids.shape, q_camids_p.shape)

    for batch_idx, (_, gids, pimgs, pids, camids, _) in enumerate(querygalleryloader):
        g_pids.extend(gids)
        #print(gids, pids, camids)
        tmp_pids = []
        for j in range(g_bs):
            tmp_pids.append([])
            for i in range(len(pids)):
                tmp_pids[j].append(pids[i][j])
        # tmp_pids -> list g_bs * 5
        for i in range(g_bs):
            g_pids_p.extend(tmp_pids[i])
            #print(camids)
            #print(camids[i].item())
            g_camids.extend([camids[i]])
            # Fix tensor conversion issue: extract scalar value from tensor if needed
            if hasattr(camids[i], 'item'):
                camid_value = camids[i].item()
            else:
                camid_value = camids[i]
            g_camids_p.extend([camid_value]* len(tmp_pids[i]))
        #g_camids_p.extend([camids]* len(pids))
    #g_pids = np.asarray(g_pids)
    #g_pids_p = np.asarray(g_pids_p)
    #g_camids = np.asarray(g_camids)
    #g_camids_p = np.asarray(g_camids_p)
    #print(g_pids.shape, g_pids_p.shape, g_camids.shape, g_camids_p.shape)

    '''for batch_idx, (_, gids, pimgs, pids, camids, _) in enumerate(galleryloader):
        g_pids.extend(gids)
        #print(gids, pids, camids)
        tmp_pids = []
        for j in range(g_bs):
            tmp_pids.append([])
            for i in range(len(pids)):
                tmp_pids[j].append(pids[i][j])
        # tmp_pids -> list g_bs * 5
        for i in range(g_bs):
            g_pids_p.extend(tmp_pids[i])
            #print(camids)
            #print(camids[i].item())
            g_camids.extend([camids[i]])
            # Fix tensor conversion issue: extract scalar value from tensor if needed
            if hasattr(camids[i], 'item'):
                camid_value = camids[i].item()
            else:
                camid_value = camids[i]
            g_camids_p.extend([camid_value + max_qcam]* len(tmp_pids[i]))
        #g_camids_p.extend([camids]* len(pids))'''
    g_pids = np.asarray(g_pids)
    g_pids_p = np.asarray(g_pids_p)
    g_camids = np.asarray(g_camids)
    g_camids_p = np.asarray(g_camids_p)
    print(g_pids.shape, g_pids_p.shape, g_camids.shape, g_camids_p.shape)

    m, n = q_pids.shape[0], g_pids.shape[0]
    distmat = torch.zeros((m, n))

    m, n = q_pids_p.shape[0], g_pids_p.shape[0]
    distmat_p = torch.zeros((m, n))
    p_start = 0
    p_end = 0

    with torch.no_grad():
        for batch_idx, (_, gids, pimgs, pids, camids, lenp) in enumerate(queryloader):
            #if batch_idx < 1720:
            #    continue
            start_time = time.time()
            if use_gpu:
                pimgs = pimgs.cuda()
            pimgs = Variable(pimgs)
            # b=1, n=number of clips, s=16
            b, s, c, h, w = pimgs.size()
            #pimgs = pimgs.permute(1, 0, 2, 3, 4)
            assert(b==1)
            pimgs = pimgs.repeat(g_bs, 1, 1, 1, 1)
            pimgs = pimgs.view(g_bs*s, c, h, w)
            #pimgs = pimgs.view(s, c, h, w)
            num_nodes = s
            adj = []
            adj0 = torch.ones((lenp, lenp))
            if use_gpu:
                adj0 = adj0.cuda()
                adj0 = Variable(adj0)
                adj0.requires_gradient = False
            for aa in range(g_bs):
                adj.append(adj0)
            p_start = batch_idx * s
            p_end = (batch_idx + 1) * s
            #print(p_start, p_end)
            #print(batch_idx, g_bs, s)
            g_start = 0
            g_end = 0

            for batch_idx_g, (_, gids_g, pimgs_g, pids_g, camids_g, lenp_g) in enumerate(querygalleryloader):
                if use_gpu:
                    pimgs_g = pimgs_g.cuda()
                pimgs_g = Variable(pimgs_g)
                # pimgs = pimgs.permute(1, 0, 2, 3, 4)
                b, s, c, h, w = pimgs_g.size()
                pimgs_g = pimgs_g.view(b*s, c, h, w)
                #pimgs_g = pimgs_g.view(s, c, h, w)
                assert (b == g_bs)
                num_nodes = s
                adj_g = []
                for aa in range(g_bs):
                    adj1 = torch.ones((lenp_g[aa], lenp_g[aa]))
                    if use_gpu:
                       adj1 = adj1.cuda()
                    adj1 = Variable(adj1)
                    adj1.requires_gradient = False
                    adj_g.append(adj1)
                features1, features2, features_p1, features_p2 = model(pimgs, pimgs_g, adj, adj_g)
                #print(features_p1[0].shape, features_p2[0].shape)
                features_p1 = torch.cat(features_p1, dim=1)
                features_p2 = torch.cat(features_p2, dim=1)
                #print(features_p1.shape)
                dist_p = torch.pow(features_p1, 2).sum(dim=1, keepdim=True) + \
                          torch.pow(features_p2, 2).sum(dim=1, keepdim=True).t()
                dist_p.addmm_(1, -2, features_p1, features_p2.t())
                #p_end = p_start + dist_p.shape[0]
                #assert (p_end - p_start) == dist_p.shape[0]
                #print(p_end-p_start, dist_p.shape[0])
                g_end = g_start + dist_p.shape[1]
                #print(dist_p.shape)
                #print(features_p1.shape, features_p2.shape)
                #print(distmat_p[p_start:p_end, g_start:g_end].shape)
                #distmat_p[p_start:p_end, g_start:g_end] = dist_p
                for i in range(g_bs):
                    distmat_p[p_start:p_end, g_start+i*s:g_start+(i+1)*s] = dist_p[i*s:(i+1)*s, i*s:(i+1)*s]
                #distmat_p[p_start:p_end, g_start:g_end] = dist_p
                assert(g_end == g_start+(i+1)*s)
                g_start = g_end
                #print(dist)
                dist = F.pairwise_distance(features1, features2)
                #print(dist.shape)
                distmat[batch_idx,batch_idx_g*g_bs:(batch_idx_g+1)*g_bs] = dist
                #distmat[batch_idx, batch_idx_g] = dist
            #print(g_end)
            max_batch_idx_g = batch_idx_g + 1
            '''for batch_idx_g, (_, gids_g, pimgs_g, pids_g, camids_g, lenp_g) in enumerate(galleryloader):
                if use_gpu:
                    pimgs_g = pimgs_g.cuda()
                pimgs_g = Variable(pimgs_g)
                # pimgs = pimgs.permute(1, 0, 2, 3, 4)
                b, s, c, h, w = pimgs_g.size()
                pimgs_g = pimgs_g.view(b*s, c, h, w)
                #pimgs_g = pimgs_g.view(s, c, h, w)
                assert (b == g_bs)
                num_nodes = s
                adj_g = []
                for aa in range(g_bs):
                    adj1 = torch.ones((lenp_g[aa], lenp_g[aa]))
                    if use_gpu:
                       adj1 = adj1.cuda()
                    adj1 = Variable(adj1)
                    adj1.requires_gradient = False
                    adj_g.append(adj1)
                features1, features2, features_p1, features_p2 = model(pimgs, pimgs_g, adj, adj_g)
                #print(features_p1[0].shape, features_p2[0].shape)
                features_p1 = torch.cat(features_p1, dim=1)
                features_p2 = torch.cat(features_p2, dim=1)
                #print(features_p1.shape)
                dist_p = torch.pow(features_p1, 2).sum(dim=1, keepdim=True) + \
                          torch.pow(features_p2, 2).sum(dim=1, keepdim=True).t()
                dist_p.addmm_(1, -2, features_p1, features_p2.t())
                #p_end = p_start + dist_p.shape[0]
                #assert (p_end - p_start) == dist_p.shape[0]
                #print(p_end-p_start, dist_p.shape[0])
                g_end = g_start + dist_p.shape[1]
                #print(dist_p.shape)
                #print(features_p1.shape, features_p2.shape)
                #print(distmat_p[p_start:p_end, g_start:g_end].shape)
                #distmat_p[p_start:p_end, g_start:g_end] = dist_p
                for i in range(g_bs):
                    distmat_p[p_start:p_end, g_start+i*s:g_start+(i+1)*s] = dist_p[i*s:(i+1)*s, i*s:(i+1)*s]
                #distmat_p[p_start:p_end, g_start:g_end] = dist_p
                assert(g_end == g_start+(i+1)*s)
                g_start = g_end
                #print(dist)
                dist = F.pairwise_distance(features1, features2)
                #print(dist.shape)
                distmat[batch_idx, (max_batch_idx_g + batch_idx_g)*g_bs:(max_batch_idx_g + batch_idx_g+1)*g_bs] = dist'''
            #print(g_end)
            #p_start = p_end
            #print(batch_idx)
            end_time = time.time()
            print("image {:04d}, time : {:f}".format(batch_idx, end_time - start_time))
    distmat = distmat.numpy()
    distmat_p = distmat_p.numpy()
    #print(distmat)

    print("Computing CMC and mAP")
    print(distmat.shape, q_pids.shape, g_pids.shape, q_camids.shape, g_camids.shape)
    cmc, mAP = evaluate(distmat, q_pids, g_pids, q_camids, g_camids)
    #cmc_p, mAP_p = evaluate_person(distmat_p, q_pids_p, g_pids_p, q_camids_p, g_camids_p)

    print("Group Reid Results ----------")
    print("mAP: {:.1%}".format(mAP))
    print("CMC curve")
    for r in ranks:
        print("Rank-{:<3}: {:.1%}".format(r, cmc[r-1]))
    print("------------------")

    print(distmat_p.shape, q_pids_p.shape, g_pids_p.shape, q_camids_p.shape, g_camids_p.shape)
    cmc_p, mAP_p = evaluate_person(distmat_p, q_pids_p, g_pids_p, q_camids_p, g_camids_p)
    print("Person Reid Results ----------")
    print("mAP: {:.1%}".format(mAP_p))
    print("CMC curve")
    for r in ranks:
        print("Rank-{:<3}: {:.1%}".format(r, cmc_p[r - 1]))
    print("------------------")

    return cmc[0]

if __name__ == '__main__':
    main()
