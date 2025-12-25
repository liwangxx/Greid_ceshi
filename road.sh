/home/liwang/.conda/envs/GReId/bin/python /home/liwang/group_reid/main_road_group.py \
    --dataset road-group \
    --data-root dataset/Road_Group/images \
    --train-batch 16 \
    --lr 0.0003 \
    --height 256 \
    --width 128 \
    --num-instances 2 \
    --stepsize 80 \
    --gamma 0.1 \
    --weight-decay 0.0005 \
    --eval-step 25 \
    --max-epoch 100 \
    --margin 0.3 \
    --save-dir road-log \
    --print-freq 5 \
    --gpu-devices 0

1、loss = (xent_loss_p1 + xent_loss_p2 + xent_loss_g1 + xent_loss_g2 + 0.1 * pair_loss + 0.1 * (htri_loss_p1 + htri_loss_p2) + htri_loss_g1 + htri_loss_g2 )     
rank-1 在50个epoch为55.6  100epoch为51.9
2、loss = (xent_loss_p1 + xent_loss_p2 + xent_loss_g1 + xent_loss_g2 + 0.2 * pair_loss + 0.2 * (htri_loss_p1 + htri_loss_p2) + htri_loss_g1 + htri_loss_g2 )
rank-1 在25个epoch为31.9% 50epoch为45.6 75epoch为49.4% 100epoch为51.2 125epoch为51.2 150epoch 为50%
3、loss = (xent_loss_p1 + xent_loss_p2 + xent_loss_g1 + xent_loss_g2 + 0.1 * pair_loss + 0.1 * (htri_loss_p1 + htri_loss_p2) + htri_loss_g1 + htri_loss_g2+0.01*permutation_loss ) 
rank-1 在25个epoch为33.1  50epoch为46.3 75epoch为49.4% 100epoch为51.9% 125epoch为51.2 150epoch 为50.6 说明permutation_loss是负作用
4、loss = (xent_loss_p1 + xent_loss_p2 + xent_loss_g1 + xent_loss_g2 + 0.2 * (htri_loss_p1 + htri_loss_p2) + htri_loss_g1 + htri_loss_g2)
rank-1 在25个epoch为60% 50epoch为58.7% 75epoch为57.5% 100epoch为58.7% 125epoch为57.5% 150epoch为55.6%
5、loss = (xent_loss_p1 + xent_loss_p2 + xent_loss_g1 + xent_loss_g2 + 0.1 * (htri_loss_p1 + htri_loss_p2) + htri_loss_g1 + htri_loss_g2)
rank-1   在25个epoch为59.4% 50epoch为61.3% 75epoch为60.6% 100epoch为60% 
--margin 改为0.1  在25个epoch为58.7% 50epoch为56.9% 75epoch为57.5%
--margin 改为0.2 在25个epoch为60% 50epoch为60% 75epoch为58.7%
--batch-size 改为8 在25个epoch为56.9% 50epoch为56.2% 75epoch为56.9% 100epoch为57.5%
Rank-1  : 25epoch 67.5%
Rank-1  : 61.9%

数据增强后：
rank1 25epoch 52.5% 50epoch 58.1% 75epoch 55.0%
lr 改为0.0005 rank1 25epoch 58.7% 50epoch 55.6% 75epoch 56.9%  100epoch 57.5%

batch-size 改为32 lr改为0.0005 stepsize改为70
rank1 25epoch 52.5% 50epoch 57.5% 75epoch 59.4% 100epoch 58.1%
损失函数加上pair loss*0.1 Rank-1 25epoch 35% 50epoch 46.3% 75epoch 45.6% 


/home/liwang/.conda/envs/GReId/bin/python /home/liwang/group_reid/main_road_group_improved.py \
    --dataset road-group \
    --data-root dataset/Road_Group/images \
    --train-batch 32 \
    --num-instances 2 \
    --lr 0.00035 \
    --stepsize 60 \
    --gamma 0.1 \
    --weight-decay 0.0005 \
    --eval-step 20 \
    --max-epoch 200 \
    --margin 0.4 \
    --warmup \
    --xent_weight 2.0 \
    --htri_weight_person 2.0 \
    --htri_weight_group 2.5 \
    --pair_loss_weight 0.2 \
    --perm_loss_weight 0.25 \
    --save-dir road-log-improved-v7 \
    --print-freq 5 \
    --gpu-devices 0