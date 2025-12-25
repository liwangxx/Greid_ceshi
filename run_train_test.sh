nohup python -u main_group_gcn_siamese_relative_part_1.py --data-root /raid/yy1/data/cuhk/Image/SSM --max-epoch 300 --stepsize 100 --eval-step 300 --gpu-devices 0 > log.txt 2>&1 &
python main_group_gcn_siamese_part_half_fulltest_sink.py --dataset road-group --data-root dataset/Road_Group/images --max-epoch 300 --stepsize 100 --eval-step 1 --gpu-devices 0 --save-dir road-log  --print-freq 10
python main_road_group.py --dataset road-group --data-root dataset/Road_Group/images --max-epoch 300 --stepsize 70 --eval-step 100 --gpu-devices 0 --save-dir road-log  --print-freq 10
python main_group_gcn_siamese_part_half_fulltest_sink.py --data-root dataset/CUHK-SYSU/images --max-epoch 300 --stepsize 100 --eval-step 1 --gpu-devices 0 --save-dir cuhk-log  --print-freq 10 --gallery-batch 16
python main_road_group.py \
  --dataset road-group \
  --data-root dataset/Road_Group/images \
  --gpu-devices 0 \
  --print-freq 10 \
  --lr 0.0002 \
  --stepsize 80 \
  --gamma 0.5 \
  --train-batch 12 \
  --weight-decay 1e-04 \
  --margin 0.5 \
  --max-epoch 350 \
  --eval-step 50 \
  --save-dir road-v2-log

  /home/liwang/.conda/envs/GReId/bin/python /home/liwang/group_reid/main_road_group.py \
  --dataset road-group \
  --data-root dataset/Road_Group/images \
  --start-epoch 200 \
  --max-epoch 400 \
  --lr 0.00005 \
  --stepsize 80 \
  --gamma 0.5 \
  --eval-step 25 \
  --gpu-devices 0 \
  --save-dir road-log-v2-continue \
  --pretrained-model road-log/checkpoint_ep200.pth.tar \
  --print-freq 10 \
  --gallery-batch 16 \
  --train-batch 4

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
    --eval-step 50 \
    --max-epoch 200 \
    --save-dir road-log \
    --gpu-devices 0