import pickle
import numpy as np
import torch
import os
import random
from PIL import Image

def read_image(img_path):
    """Keep reading image until succeed.
    This can avoid IOError incurred by heavy IO process."""
    got_img = False
    while not got_img:
        try:
            img = Image.open(img_path).convert('RGB')
            got_img = True
        except IOError:
            print("IOError incurred when reading '{}'. Will redo. Don't worry. Just chill.".format(img_path))
            pass
    return img

def relabel(labels):
    labels_all = []
    for label in labels: #labels = [['dog', '-1', 'cat'], ['bird', 'dog']]
        labels_all += label # ['dog', '-1', 'cat', 'bird', 'dog']
    u_label = list(set(labels_all)) # ['dog', '-1', 'cat', 'bird']
    if "-1" in u_label:
        u_label.remove("-1")   # ['dog', 'cat', 'bird']
    new_label = []
    class_p = 0
    for label in labels:
        t_new_label = [] #用于存储当前label的转换结果
        for ll in label:
            if ll == "-1":
                t_new_label.append(-1) # 特殊标签"-1"直接转换为-1
            else:
                idx = u_label.index(ll) # 查找标签在u_label中的索引
                t_new_label.append(idx) # 添加索引到临时列表 第一次循环t_new_label = [1, -1, 0]  # 'dog'→1, '-1'→-1, 'cat'→0
        class_p = max(class_p, max(t_new_label)) #class_p = max(0, 1) = 1 更新最大值
        new_label.append(t_new_label) # new_label = [[1, -1, 0]]
        #第二次循环t_new_label = [2, 1]  'bird'→2, 'dog'→1
        #class_p = max(1, 2) = 2  更新最大值
        #new_label = [[1, -1, 0], [2, 1]]  最终结果
    return new_label, class_p+1  # # 返回转换后的标签和类别数（+1是因为索引从0开始）

def relabel_gid(labels): # labels = ['group1', 'group3', 'group1', 'group2']
    labels_all = list(set(labels)) # 去重 ['group1', 'group2', 'group3']
    new_label = [] # 用于存储转换后的标签索引
    for label in labels: # 遍历原始标签
        new_label.append(labels_all.index(label)) #查找当前标签在唯一标签列表中的索引位置 new_label = [0, 2, 0, 1] # 'group1'→0, 'group3'→2, 'group2'→1
    #class_g = len(new_label)
    class_g = len(labels_all) #  返回类别数 唯一组id数 本例是3
    return new_label, class_g

class CUHKGroup(object):

    def __init__(self, datafile, dataroot, rlb=False, transform=None, transform_p=None, use_subset=None):
        super(CUHKGroup, self).__init__()
        with open(datafile, 'rb') as f:
            self.all_im_name, self.all_group_id, self.all_group_pid, self.all_group_bbox = pickle.load(f)
            # all_im_name = ['img1.jpg', 'img2.jpg', ...] numpy.str
            # all_group_id = [group1, group2, ...]  # 每个组的ID列表 int
            # all_group_pid = [['dog', '-1', 'cat'], ['bird', 'dog'],...]  # 每个组的人员ID列表 numpy.str
            # all_group_bbox = [[[x1, y1, w, h], [x2, y2, w, h], [x3,y3,w,h]],[[x1,y1,w,h],[x2,y2,w,h]],...]  # 每个组的每个行人的边界框列表 int
        # 如果use_subset不为None，则只使用数据集的前一部分
        if use_subset is not None and 0 < use_subset < 1:
            subset_size = int(len(self.all_im_name) * use_subset)
            self.all_im_name = self.all_im_name[:subset_size]
            self.all_group_id = self.all_group_id[:subset_size]
            self.all_group_pid = self.all_group_pid[:subset_size]
            self.all_group_bbox = self.all_group_bbox[:subset_size]
            print(f"Using {use_subset*100}% of dataset: {subset_size}/{subset_size/use_subset:.0f} samples")
        
        self.dataroot = dataroot
        self.transform = transform
        self.transform_p = transform_p
        self.relabel = rlb
        self.max_num = 5

        if self.relabel: #对训练集的pid和gid进行重新标记 这里是整个训练集的
            self.all_group_pid, self.num_train_pids = relabel(self.all_group_pid)  #[[1, -1, 0], [2, 1]]经过这里pid是int了  唯一pid数
            self.all_group_id, self.num_train_gids = relabel_gid(self.all_group_id) #[0, 2, 0, 1]  组数
        #self.num_train_gids = len(set(self.all_group_id))


    def __len__(self):
        return len(self.all_im_name)

    def __getitem__(self, index):
        im_name = os.path.join(self.dataroot, self.all_im_name[index]) #如果dataroot是'/data/cuhk', all_im_name[0]是['img1.jpg']，则im_name为'/data/cuhk/img1.jpg'
        group_id = self.all_group_id[index]#如果all_group_id[0]是group1，则group_id为group1
        group_pid = self.all_group_pid[index]#如果all_group_pid[0]是['dog', '-1', 'cat']，则group_pid为['dog', '-1', 'cat']
        group_bbox = self.all_group_bbox[index]#如果all_group_bbox[0]是[[x1, y1, w, h], ...]，则group_bbox为[[x1, y1, w, h], ...]
        tmp_pid = []
        #tmp_pid_shuffle = []
        len_p = self.max_num if len(group_pid) > self.max_num else len(group_pid)

        img = read_image(im_name) #读取图片
        box_g = [[], [], [], []] 
        if self.relabel:
            imgs_p = []
            #imgs_p_shuffle = []
            while len(group_pid) < self.max_num:
                group_pid.append(-1)  # 如果group_pid长度小于max_num，则补充-1
                group_bbox.append(group_bbox[-1]) # 如果group_bbox长度小于max_num，则复制最后一个边界框 和上面的-1对应 后面可试group_bbox.append([0, 0, 0, 0])
            if len(group_pid) > self.max_num: # 如果group_pid长度大于max_num，则截断前max_num个元素
                group_pid = group_pid[:self.max_num]
            for i, pid in enumerate(group_pid):
                tmp_pid.append(pid) #收集当前组的人员ID
                tmp_bbox = group_bbox[i] #收集当前组当前行人id的边界框
                tmp_pimg = img.crop((tmp_bbox[0], tmp_bbox[1], tmp_bbox[0] + tmp_bbox[2], tmp_bbox[1] + tmp_bbox[3]))  #裁剪图片，得到当前行人的图像
                box_g[0].append(tmp_bbox[0]) #所有行人的左上角x坐标
                box_g[1].append(tmp_bbox[1]) #所有行人的左上角y坐标
                box_g[2].append(tmp_bbox[0] + tmp_bbox[2]) #所有行人的右下角x坐标
                box_g[3].append(tmp_bbox[1] + tmp_bbox[3]) #所有行人的右下角y坐标
                # tmp_pimg.show()
                if self.transform_p is not None:
                    tmp_pimg = self.transform_p(tmp_pimg) #用transform_train_p对当前行人图像进行预处理
                tmp_pimg = tmp_pimg.unsqueeze(0) #为图像张量添加一个批次维度 由[3, 256, 128]变为[1, 3, 256, 128]
                imgs_p.append(tmp_pimg) #将当前行人图像添加到imgs_p列表中 收集当前batch的所有行人图像
            if -1 in tmp_pid:
                len_idx = tmp_pid.index(-1) #如果tmp_pid中存在 - 1（表示有填充的虚拟行人），则len_idx为第一个 - 1 的索引
            else:
                len_idx = self.max_num#否则，所有行人都是有效的，len_idx等于self.max_num ['dog', '-1', 'cat'] 变成[1, -1, 0] len_idx=1
                #若tmp_pid=[1001, 1002, -1, -1]，则len_idx=2 若tmp_pid=[1001, 1002, 1003, 1004]，则len_idx=4
            rand_idx = list(range(len_idx)) #若len_idx=3，初始rand_idx=[0, 1, 2]
            random.shuffle(rand_idx) #打乱索引顺序 可能变成rand_idx=[2, 0, 1]
            imgs_p_shuffle = [imgs_p[i] for i in rand_idx] #根据打乱后的索引顺序重新排列行人图像
            if len(imgs_p_shuffle) < self.max_num: #如果打乱后的行人图像数量小于max_num
                for i in range(len_idx, self.max_num): #补充缺失的行人图像
                    imgs_p_shuffle.append(imgs_p[i]) #
            tmp_pid_shuffle = [tmp_pid[i] for i in rand_idx] #根据打乱后的索引顺序重新排列行人ID
            if len(tmp_pid_shuffle) < self.max_num: #如果打乱后的行人ID数量小于max_num
                for i in range(len_idx, self.max_num):#补充缺失的行人ID
                    tmp_pid_shuffle.append(tmp_pid[i])
            imgs_p_shuffle = torch.cat(imgs_p_shuffle, dim=0) # #将所有行人图像张量沿着批次维度拼接成一个大张量
            #print(tmp_pid)   [1, 3, 256, 128]-> [max_num, 3, 224, 224]  # imgs_p_shuffle的形状
            #print(tmp_pid_shuffle)
            
            img = img.crop((min(box_g[0]), min(box_g[1]), max(box_g[2]), max(box_g[3]))) #裁剪原图像，得到包含所有行人的区域
            if self.transform is not None:
                img = self.transform(img) #用transform_train对原图像进行预处理
            return img, group_id, imgs_p_shuffle, tmp_pid_shuffle, index 
            ''' img:处理后的全局图像，形状通常为[3, args.height, args.width]
                group_id:当前图像组的 ID(通常用于标识同一摄像头下的不同帧)
                imgs_p_shuffle:打乱后的行人图像张量，形状为[self.max_num, C, H, W]
                tmp_pid_shuffle:对应的行人 ID 列表，可能包含 - 1 填充值
                index:样本在数据集中的索引（用于调试或定位）
            '''
        else:
            imgs_p = []
            #tmp_pid = []
            while len(group_pid) < self.max_num: # 如果group_pid长度小于max_num，则补充"-1"和最后一个边界框
                group_pid.append("-1")
                group_bbox.append(group_bbox[-1])
            if len(group_pid) > self.max_num: # 如果group_pid长度大于max_num，则截断前max_num个元素
                group_pid = group_pid[:self.max_num]
            #print(group_pid)
            #print(group_bbox)
            for i, pid in enumerate(group_pid): # 遍历每个组的人员ID和边界框
                tmp_pid.append(pid) #收集当前组的人员ID
                #print(i)
                #print(len(group_bbox))
                tmp_bbox = group_bbox[i] #收集当前组当前行人id的边界框
                tmp_pimg = img.crop((tmp_bbox[0], tmp_bbox[1], tmp_bbox[0] + tmp_bbox[2], tmp_bbox[1] + tmp_bbox[3])) #裁剪图片，得到当前行人的图像
                box_g[0].append(tmp_bbox[0]) # 所有行人的左上角x坐标
                box_g[1].append(tmp_bbox[1]) # 所有行人的左上角y坐标
                box_g[2].append(tmp_bbox[0] + tmp_bbox[2]) # 所有行人的右下角x坐标
                box_g[3].append(tmp_bbox[1] + tmp_bbox[3]) 

                if self.transform_p is not None:
                    tmp_pimg = self.transform_p(tmp_pimg) #用transform_test_p对当前行人图像进行预处理
                tmp_pimg = tmp_pimg.unsqueeze(0) #为图像张量添加一个批次维度 由[3, 256, 128]变为[1, 3, 256, 128]
                imgs_p.append(tmp_pimg) #将当前行人图像添加到imgs_p列表中 收集当前batch的所有行人图像
            imgs_p = torch.cat(imgs_p, dim=0) #将所有行人图像张量沿着批次维度拼接成一个大张量

            img = img.crop((min(box_g[0]), min(box_g[1]), max(box_g[2]), max(box_g[3]))) #裁剪原图像，得到包含所有行人的区域
            if self.transform is not None:# 如果transform不为None，用transform_test对原图像进行预处理
                img = self.transform(img)

            return img, group_id, imgs_p, tmp_pid, index, len_p #返回处理后的全局图像、当前图像组的ID、行人图像张量、对应的行人ID列表、样本在数据集中的索引和当前batch的行人数量

