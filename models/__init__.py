from __future__ import absolute_import

from .ResNetGcn_siamese_relative_part_1 import * #这两行把当前目录下的两个模型文件中的所有内容都导入进来。
from .ResNetGcn_siamese_part_half_sink import *


__factory = { #定义一个字典__factory，用于存储模型的名称和对应的类,键是模型名称字符串，值是对应的模型类。
              #这样可以通过字符串名称动态选择和实例化不同的模型。

    'resnet50gcn_siamese_relative_part_1': ResNet50Gcn_siamese_relative_part_1,
    'resnet50gcn_siamese_part_half_sink': ResNet50Gcn_siamese_part_half_sink
}

def get_names(): #这个函数返回所有可用模型的名称列表（即 __factory 的所有 key）
    return __factory.keys()

def init_model(name, *args, **kwargs): #这个函数根据传入的模型名称 name 和可选的参数 args 和 kwargs 来初始化模型。
    if name not in __factory.keys():
        raise KeyError("Unknown model: {}".format(name))
    return __factory[name](*args, **kwargs)
