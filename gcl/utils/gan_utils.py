"""
Copyright (C) 2019 NVIDIA Corporation.  All rights reserved.
Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
"""

from torch.utils.data import DataLoader
from torch.autograd import Variable
from torch.optim import lr_scheduler
from torchvision import transforms
import torch
import os
import math
import torchvision.utils as vutils
import yaml
import numpy as np
import torch.nn.init as init
import time


def denormalize1(x):
    mean = torch.FloatTensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1).cuda()
    std = torch.FloatTensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1).cuda()
    x_org = (x * std) + mean

    return x_org


def get_config(config):
    with open(config, 'r') as stream:
        return yaml.load(stream, Loader=yaml.FullLoader)


def prepare_sub_folder(output_directory):
    image_directory = os.path.join(output_directory, 'images')
    if not os.path.exists(image_directory):
        print("Creating directory: {}".format(image_directory))
        os.makedirs(image_directory)
    checkpoint_directory = os.path.join(output_directory, 'checkpoints')
    if not os.path.exists(checkpoint_directory):
        print("Creating directory: {}".format(checkpoint_directory))
        os.makedirs(checkpoint_directory)
    return checkpoint_directory, image_directory



# Get model list for resume
def get_model_list(dirname, key):
    import os
    import re

    if not os.path.exists(dirname):
        return None

    # Only match numeric checkpoints:
    #   gen_00034000.pt
    #   dis_00034000.pt
    # Ignore:
    #   gen_best_val_psnr.pt
    #   gen_best_val_psnr.pt.json
    #   optimizer.pt
    #   *.json
    pattern = re.compile(r"^{}_[0-9]+\.pt$".format(re.escape(key)))

    model_list = []
    for fname in os.listdir(dirname):
        full_path = os.path.join(dirname, fname)
        if os.path.isfile(full_path) and pattern.match(fname):
            model_list.append(full_path)

    if len(model_list) == 0:
        return None

    def get_iter_number(p):
        base = os.path.basename(p)
        return int(base.split("_")[-1].split(".")[0])

    model_list.sort(key=get_iter_number)
    return model_list[-1]

def get_scheduler(optimizer, hyperparameters, iterations=-1):
    if 'lr_policy' not in hyperparameters or hyperparameters['lr_policy'] == 'constant':
        scheduler = None  # constant scheduler
    elif hyperparameters['lr_policy'] == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=hyperparameters['step_size'],
                                        gamma=hyperparameters['gamma'], last_epoch=iterations)
    elif hyperparameters['lr_policy'] == 'multistep':
        # 50000 -- 75000 --
        step = hyperparameters['step_size']
        scheduler = lr_scheduler.MultiStepLR(optimizer,
                                             milestones=[step],
                                             gamma=hyperparameters['gamma'], last_epoch=iterations)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', hyperparameters['lr_policy'])
    return scheduler


def weights_init(init_type='gaussian'):
    def init_fun(m):
        classname = m.__class__.__name__
        if (classname.find('Conv') == 0 or classname.find('Linear') == 0) and hasattr(m, 'weight'):
            # print m.__class__.__name__
            if init_type == 'gaussian':
                init.normal_(m.weight.data, 0.0, 0.02)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=math.sqrt(2))
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=math.sqrt(2))
            elif init_type == 'default':
                pass
            else:
                assert 0, "Unsupported initialization: {}".format(init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)

    return init_fun


class Timer:
    def __init__(self, msg):
        self.msg = msg
        self.start_time = None

    def __enter__(self):
        self.start_time = time.time()

    def __exit__(self, exc_type, exc_value, exc_tb):
        print(self.msg % (time.time() - self.start_time))


def denormalize_recon(x):
    mean = torch.FloatTensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std = torch.FloatTensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()

    x_recon = (x * std) + mean
    x_recon = torch.clamp(x_recon, min=0., max=1.0)

    return x_recon


def denormalize(x):
    mean = torch.FloatTensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std = torch.FloatTensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()

    x_org = (x * std) + mean

    return x_org


