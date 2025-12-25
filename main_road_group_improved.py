import os
import sys
import time
import datetime
import argparse
import os.path as osp
import transforms as T
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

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

# 损失监控器
class LossMonitor:
    def __init__(self, save_dir):
        self.losses = defaultdict(list)
        self.accuracies = []
        self.learning_rates = []
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
    def log_losses(self, epoch, **kwargs):
        """记录各种损失"""
        for name, value in kwargs.items():
            if hasattr(value, 'item'):
                self.losses[name].append((epoch, value.item()))
            else:
                self.losses[name].append((epoch, value))
                
    def log_accuracy(self, epoch, rank1):
        """记录准确率"""
        self.accuracies.append((epoch, rank1))
        
    def log_lr(self, epoch, lr):
        """记录学习率"""
        self.learning_rates.append((epoch, lr))
        
    def plot_losses(self, save_name='training_curves.png'):
        """绘制训练曲线"""
        if not self.losses:
            return
            
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 计算子图数量
        loss_names = list(self.losses.keys())
        n_losses = len(loss_names)
        n_cols = 3
        n_rows = (n_losses + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
            
        # 绘制损失曲线
        for i, name in enumerate(loss_names):
            if i < len(axes):
                epochs, values = zip(*self.losses[name])
                axes[i].plot(epochs, values, 'b-', linewidth=2)
                axes[i].set_title(f'{name}', fontsize=12)
                axes[i].set_xlabel('Epoch')
                axes[i].set_ylabel('Loss')
                axes[i].grid(True, alpha=0.3)
                
        # 隐藏多余的子图
        for i in range(n_losses, len(axes)):
            axes[i].set_visible(False)
            
        plt.tight_layout()
        plt.savefig(osp.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 绘制准确率曲线
        if self.accuracies:
            plt.figure(figsize=(10, 6))
            epochs, ranks = zip(*self.accuracies)
            plt.plot(epochs, ranks, 'r-', linewidth=2, marker='o')
            plt.title('Rank-1 Accuracy Over Time', fontsize=14)
            plt.xlabel('Epoch')
            plt.ylabel('Rank-1 Accuracy (%)')
            plt.grid(True, alpha=0.3)
            plt.savefig(osp.join(self.save_dir, 'accuracy_curve.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
        print(f"训练曲线已保存至: {self.save_dir}")

# 焦点损失
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, ignore_index=-1):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, ignore_index=self.ignore_index, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        return focal_loss.mean()

parser = argparse.ArgumentParser(description='Improved Road Group ReID Training')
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
parser.add_argument('--train-batch', default=16, type=int,
                    help="train batch size")
parser.add_argument('--test-batch', default=1, type=int, help="has to be 1")
parser.add_argument('--gallery-batch', default=16, type=int, help="gallery batch size")
parser.add_argument('--lr', '--learning-rate', default=0.0003, type=float,
                    help="initial learning rate")
parser.add_argument('--stepsize', default=70, type=int,
                    help="stepsize to decay learning rate")
parser.add_argument('--gamma', default=0.1, type=float,
                    help="learning rate decay")
parser.add_argument('--weight-decay', default=5e-04, type=float,
                    help="weight decay")
parser.add_argument('--margin', type=float, default=0.3, help="margin for triplet loss")
parser.add_argument('--num-instances', type=int, default=2,
                    help="number of instances per identity")
parser.add_argument('--htri-only', action='store_true', default=False,
                    help="if this is True, only htri loss is used in training")
parser.add_argument('--xent-only', type=bool, default=False,
                    help="if this is True, only xent loss is used in training")
parser.add_argument('--data-root', type=str, default='dataset/Road_Group/images', help='root path of the images')

# Architecture
parser.add_argument('-a', '--arch', type=str, default='resnet50gcn_siamese_part_half_sink')
parser.add_argument('--pool', type=str, default='avg', choices=['avg', 'max'])
parser.add_argument('--pretrained-model', type=str, default='', help='for test')

# Loss weights - 新增损失权重控制
parser.add_argument('--xent_weight_group', type=float, default=1.0, help='cross entropy loss weight')
parser.add_argument('--xent_weight_person', type=float, default=1.0, help='cross entropy loss weight')
parser.add_argument('--htri_weight_person', type=float, default=0.5, help='person triplet loss weight')
parser.add_argument('--htri_weight_group', type=float, default=1.0, help='group triplet loss weight')
parser.add_argument('--pair_loss_weight', type=float, default=0.2, help='contrastive pair loss weight')
parser.add_argument('--perm_loss_weight', type=float, default=0.0, help='permutation loss weight')
parser.add_argument('--use_focal_loss', action='store_true', help='use focal loss instead of cross entropy')

# Miscs
parser.add_argument('--print-freq', type=int, default=10, help="print frequency")
parser.add_argument('--seed', type=int, default=1, help="manual seed")
parser.add_argument('--evaluate', type=bool, default=False, help="evaluation only")
parser.add_argument('--eval-step', type=int, default=25,
                    help="run evaluation for every N epochs")
parser.add_argument('--save-dir', type=str, default='road-log-improved')
parser.add_argument('--use-cpu', action='store_true', help="use cpu")
parser.add_argument('--gpu-devices', default='0', type=str, help='gpu device ids for CUDA_VISIBLE_DEVICES')
parser.add_argument('--warmup', action='store_true', help='use warming up scheduler')

args = parser.parse_args()

def main():
    torch.manual_seed(args.seed)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_devices
    use_gpu = torch.cuda.is_available()
    if args.use_cpu: use_gpu = False

    if not args.evaluate:
        sys.stdout = Logger(osp.join(args.save_dir, 'log_train.txt'))
    else:
        sys.stdout = Logger(osp.join(args.save_dir, 'log_test.txt'))
    print("==========\nArgs:{}\n==========".format(args))

    if use_gpu:
        print("Currently using GPU {}".format(args.gpu_devices))
        cudnn.benchmark = True
        torch.cuda.manual_seed_all(args.seed)
    else:
        print("Currently using CPU (GPU is highly recommended)")

    # 初始化损失监控器
    loss_monitor = LossMonitor(args.save_dir)

    # 数据增强策略改进
    transform_train = T.Compose([
        T.Random2DTranslation(args.height, args.width),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.8, 1.2)),
        T.RandomGrayscale(p=0.08),
        T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.05),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(probability=0.15)
    ])
    
    transform_train_p = T.Compose([
        T.Random2DTranslation(256, 128),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.8, 1.2)),
        T.RandomGrayscale(p=0.08),
        T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.05),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(probability=0.15)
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
    data_root = args.data_root
    
    dataset_train = RoadGroup(train_file, data_root, True, transform_train, transform_train_p, use_subset=1)
    dataset_test = RoadGroup(test_file, data_root, False, transform_test, transform_test_p, use_subset=1)
    dataset_query = RoadGroup(test_file, data_root, False, transform_test, transform_test_p, use_subset=1)

    pin_memory = True if use_gpu else False

    if args.xent_only:
        trainloader = DataLoader(
        dataset_train,
        batch_size=args.train_batch, shuffle=True, num_workers=args.workers,
        pin_memory=pin_memory, drop_last=True,
    )
    else:
        trainloader = DataLoader(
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

    print("Initializing model: {}".format(args.arch))
    if args.xent_only:
        model = models.init_model(name=args.arch, num_classes=dataset_train.num_train_gids, loss={'xent'})
    else:
        model = models.init_model(name=args.arch, num_classes=dataset_train.num_train_gids,
                                  num_person_classes=dataset_train.num_train_pids, loss={'xent', 'htri'})
    
    if os.path.exists(args.pretrained_model):
        print("Loading checkpoint from '{}'".format(args.pretrained_model))
        checkpoint = torch.load(args.pretrained_model)
        model_dict = model.state_dict()
        pretrain_dict = checkpoint['state_dict']
        pretrain_dict = {k:v for k, v in pretrain_dict.items() if k in model_dict}
        model_dict.update(pretrain_dict)
        model.load_state_dict(model_dict)

    # 改进的损失函数
    if args.use_focal_loss:
        criterion_xent = FocalLoss(alpha=0.25, gamma=2.0, ignore_index=-1)
        criterion_xent_person = FocalLoss(alpha=0.25, gamma=2.0, ignore_index=-1)
    else:
        criterion_xent = nn.CrossEntropyLoss(ignore_index=-1)
        criterion_xent_person = nn.CrossEntropyLoss(ignore_index=-1)
        
    criterion_htri = TripletLoss(margin=args.margin)
    criterion_pair = ContrastiveLoss(margin=args.margin)
    criterion_htri_filter = TripletLossFilter(margin=args.margin)
    criterion_permutation = PermutationLoss()

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr,
                                 weight_decay=args.weight_decay)

    if args.stepsize > 0:
        if args.warmup:
        # 自动生成milestones，保持和StepLR一致的衰减节奏
            milestones = [args.stepsize * i for i in range(1, args.max_epoch // args.stepsize + 1)]
            scheduler = WarmupMultiStepLR(optimizer, milestones)
        else:
            scheduler = lr_scheduler.StepLR(optimizer, step_size=args.stepsize, gamma=args.gamma)

    start_epoch = args.start_epoch

    if use_gpu:
        model = nn.DataParallel(model).cuda()
        
    if args.evaluate:
        print("Evaluate only")
        test_gcn_person_batch(model, queryloader, querygalleryloader, args.pool, use_gpu)
        return

    epoch_times = []
    start_time = time.time()
    best_rank1 = -np.inf
    
    print("开始训练...")
    print(f"损失权重配置: xent_person={args.xent_weight_person}, xent_group={args.xent_weight_group},htri_person={args.htri_weight_person}, htri_group={args.htri_weight_group}, pair={args.pair_loss_weight}, perm={args.perm_loss_weight}")
    
    for epoch in range(start_epoch, args.max_epoch):
        epoch_start_time = time.time()
        print("==> Epoch {}/{} 开始训练...".format(epoch + 1, args.max_epoch))
        
        # 训练
        avg_losses = train_gcn_improved(model, criterion_xent, criterion_xent_person, criterion_pair, 
                                      criterion_htri_filter, criterion_htri, criterion_permutation, 
                                      optimizer, trainloader, use_gpu, args, loss_monitor, epoch)

        if args.stepsize > 0: 
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        else:
            current_lr = args.lr
            
        loss_monitor.log_lr(epoch, current_lr)
        
        epoch_end_time = time.time()
        epoch_time = epoch_end_time - epoch_start_time
        epoch_times.append(epoch_time)

        # 计算预计剩余时间
        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        remaining_epochs = args.max_epoch - (epoch + 1)
        estimated_remaining_time = remaining_epochs * avg_epoch_time

        hours = int(estimated_remaining_time // 3600)
        minutes = int((estimated_remaining_time % 3600) // 60)
        seconds = int(estimated_remaining_time % 60)

        print("====> Epoch {}/{} 完成".format(epoch + 1, args.max_epoch))
        print("      每轮平均耗时: {:.2f}s".format(avg_epoch_time))
        print("      预计剩余时间: {:02d}:{:02d}:{:02d}".format(hours, minutes, seconds))
        print("      当前学习率: {:.2e}".format(current_lr))

        if args.eval_step > 0 and (epoch + 1) % args.eval_step == 0 or (epoch + 1) == args.max_epoch:
            print("==> Test")
            # 导入并调用测试函数
            
            rank1 = test_gcn_person_batch(model, queryloader, querygalleryloader, args.pool, use_gpu)
            
            loss_monitor.log_accuracy(epoch, rank1)
            is_best = rank1 > best_rank1
            if is_best: 
                best_rank1 = rank1
                print(f"*** 新的最佳结果: Rank-1 = {best_rank1:.1%} ***")
            
            if use_gpu:
                state_dict = model.module.state_dict()
            else:
                state_dict = model.state_dict()
            save_checkpoint({
                'state_dict': state_dict,
                'rank1': rank1,
                'epoch': epoch,
            }, is_best, osp.join(args.save_dir, 'checkpoint_ep' + str(epoch + 1) + '.pth.tar'))
            
        # 每10个epoch绘制一次曲线
        if (epoch + 1) % 10 == 0:
            loss_monitor.plot_losses()

    elapsed = round(time.time() - start_time)
    elapsed = str(datetime.timedelta(seconds=elapsed))
    print("Finished. Total elapsed time (h:m:s): {}".format(elapsed))
    print(f"最佳 Rank-1 准确率: {best_rank1:.1%}")
    
    # 保存最终的训练曲线
    loss_monitor.plot_losses('final_training_curves.png')

def train_gcn_improved(model, criterion_xent, criterion_xent_person, criterion_pair, criterion_htri_filter, 
                      criterion_htri, criterion_permutation, optimizer, trainloader, use_gpu, args, loss_monitor, epoch):
    model.train()
    losses = AverageMeter()
    
    # 各个损失的记录
    loss_components = {
        'total_loss': AverageMeter(),
        'xent_loss_p1': AverageMeter(),
        'xent_loss_p2': AverageMeter(), 
        'xent_loss_g1': AverageMeter(),
        'xent_loss_g2': AverageMeter(),
        'htri_loss_p1': AverageMeter(),
        'htri_loss_p2': AverageMeter(),
        'htri_loss_g1': AverageMeter(),
        'htri_loss_g2': AverageMeter(),
        'pair_loss': AverageMeter(),
        'perm_loss': AverageMeter()
    }

    num_nodes = 5

    for batch_idx, (imgs, gids, pimgs, pids, _) in enumerate(trainloader):
        pids = torch.cat(pids, dim=0)
        pids = pids.view(num_nodes, -1).permute(1, 0)

        # build per image adj
        adj = build_adj(pids)
        adj_new = []
        for adj0 in adj:
            adj0 = torch.from_numpy(adj0)
            if use_gpu:
                adj0 = adj0.cuda()
                adj0.requires_grad = False
            adj_new.append(adj0)

        imgs1, imgs2, gids1, gids2, pimgs1, pimgs2, pids1, pids2, adj1, adj2, siamese_target, sinkhorn_target = build_pairs_correspondence(imgs, gids, pimgs, pids, adj_new)
        
        pids1 = pids1.reshape(-1)
        pids2 = pids2.reshape(-1)
        
        if use_gpu:
            pimgs1, pids1, pimgs2, pids2 = pimgs1.cuda(), pids1.cuda(), pimgs2.cuda(), pids2.cuda()
            gids1, gids2 = gids1.cuda(), gids2.cuda()
            siamese_target = siamese_target.cuda()
            sinkhorn_target = sinkhorn_target.cuda()
            
        b, s, c, h, w = pimgs1.size()
        pimgs1 = pimgs1.view(b * s, c, h, w)
        pimgs2 = pimgs2.view(b * s, c, h, w)

        if args.xent_only:
            outputs = model(pimgs, adj_new)
            loss = criterion_xent(outputs, gids)
        else:
            features1, features2, features_p1, features_p2, outputs_p1, outputs_p2, outputs_g1, outputs_g2, sinkhorn_matrix = model(pimgs1, pimgs2, adj1, adj2)
            
            # 计算各个损失
            xent_loss_p1 = torch.sum(torch.stack([criterion_xent_person(o_p1, pids1) for o_p1 in outputs_p1]))
            xent_loss_p2 = torch.sum(torch.stack([criterion_xent_person(o_p2, pids2) for o_p2 in outputs_p2]))
            htri_loss_p1 = torch.sum(torch.stack([criterion_htri_filter(f_p1, pids1) for f_p1 in features_p1]))
            htri_loss_p2 = torch.sum(torch.stack([criterion_htri_filter(f_p2, pids2) for f_p2 in features_p2]))
            
            htri_loss_g1 = criterion_htri(features1, gids1)
            htri_loss_g2 = criterion_htri(features2, gids2)
            xent_loss_g1 = criterion_xent(outputs_g1, gids1)
            xent_loss_g2 = criterion_xent(outputs_g2, gids2)
            pair_loss = criterion_pair(features1, features2, siamese_target)
            
            # 排列损失
            if args.perm_loss_weight > 0:
                permutation_loss = criterion_permutation(sinkhorn_matrix, sinkhorn_target, adj1, adj2, siamese_target)
            else:
                permutation_loss = torch.tensor(0.0).cuda() if use_gpu else torch.tensor(0.0)
            
            # 组合损失 - 使用可配置的权重
            loss = (args.xent_weight_person * (xent_loss_p1 + xent_loss_p2) + args.xent_weight_group * (xent_loss_g1 + xent_loss_g2) + 
                   args.htri_weight_person * (htri_loss_p1 + htri_loss_p2) +
                   args.htri_weight_group * (htri_loss_g1 + htri_loss_g2) + 
                   args.pair_loss_weight * pair_loss +
                   args.perm_loss_weight * permutation_loss)
            
            # 记录各个损失分量
            loss_components['xent_loss_p1'].update(xent_loss_p1.item(), pids.size(0))
            loss_components['xent_loss_p2'].update(xent_loss_p2.item(), pids.size(0))
            loss_components['xent_loss_g1'].update(xent_loss_g1.item(), pids.size(0))
            loss_components['xent_loss_g2'].update(xent_loss_g2.item(), pids.size(0))
            loss_components['htri_loss_p1'].update(htri_loss_p1.item(), pids.size(0))
            loss_components['htri_loss_p2'].update(htri_loss_p2.item(), pids.size(0))
            loss_components['htri_loss_g1'].update(htri_loss_g1.item(), pids.size(0))
            loss_components['htri_loss_g2'].update(htri_loss_g2.item(), pids.size(0))
            loss_components['pair_loss'].update(pair_loss.item(), pids.size(0))
            loss_components['perm_loss'].update(permutation_loss.item(), pids.size(0))
            
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        loss_components['total_loss'].update(loss.item(), pids.size(0))
        losses.update(loss.item(), pids.size(0))

        if (batch_idx+1) % args.print_freq == 0:
            print("Batch {}/{}\t Total Loss {:.6f} ({:.6f})".format(batch_idx+1, len(trainloader), losses.val, losses.avg))
            print("  XEnt: P1={:.4f} P2={:.4f} G1={:.4f} G2={:.4f}".format(
                loss_components['xent_loss_p1'].val, loss_components['xent_loss_p2'].val,
                loss_components['xent_loss_g1'].val, loss_components['xent_loss_g2'].val))
            print("  HTri: P1={:.4f} P2={:.4f} G1={:.4f} G2={:.4f}".format(
                loss_components['htri_loss_p1'].val, loss_components['htri_loss_p2'].val,
                loss_components['htri_loss_g1'].val, loss_components['htri_loss_g2'].val))
            print("  Pair={:.4f} Perm={:.4f}".format(
                loss_components['pair_loss'].val, loss_components['perm_loss'].val))

    # 记录epoch平均损失
    epoch_losses = {name: meter.avg for name, meter in loss_components.items()}
    loss_monitor.log_losses(epoch, **epoch_losses)
    
    return epoch_losses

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