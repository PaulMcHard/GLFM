import os
from PIL import Image
from torchvision import transforms
import glob
from torch.utils.data import Dataset
# from utils.mvtec3d_util import *
from torch.utils.data import DataLoader
import numpy as np

import random
from self_supervised.generateAD import *



DATASETS_PATH = '/data/adam3d/'

def mvtec3d_classes():
    return [
        "bagel",
        "cable_gland",
        "carrot",
        "cookie",
        "dowel",
        "foam",
        "peach",
        "potato",
        "rope",
        "tire",
    ]
def adam3d_classes():
    return [
        "1m1",
        "1m2",
        "1m3",
        "2m1",
        "2m2h",
        "2m2m",
        "3m1",
        "3m2",
        "3m2c",
        "4m1",
        "4m2",
        "4m2c",
        "gripper_open",
        "gripper_closed",
        "helicalgear1",
        "helicalgear2",
        "rackgear",
        "spiralgear",
        "spurgear",
        "tapa2m1",
        "tapa3m1",
        "tapa4m1",
        "tapatbb",
    ]


class Generate3D_AD(Dataset):

    def __init__(self, path=DATASETS_PATH, split='train', img_size=512, p=0.5):
        super().__init__()
        self.size = img_size
        self.p = p 

        self.tiff_tot_paths = self.load_dataset(path=path)

    def load_dataset(self, path=DATASETS_PATH):
        tiff_tot_paths = []
        #print(f'Loading dataset from {path} ...')
        for name in adam3d_classes():
            self.img_path = os.path.join(path, name, 'train')
            tiff_paths = glob.glob(os.path.join(self.img_path, 'good', 'xyz') + "/*.tiff")
            #print(f'Found {len(tiff_paths)} TIFF files for class {name}')
            #print(tiff_paths)   
            tiff_paths.sort()
            tiff_tot_paths.extend(tiff_paths)

        return tiff_tot_paths

    def __len__(self):
        return len(self.tiff_tot_paths)

    def __getitem__(self, idx):

        tiff_path = self.tiff_tot_paths[idx]
        organized_pc = read_tiff_organized_pc(tiff_path)
        organized_pc = resize_organized_pc(organized_pc).permute(1,2,0)
        unorganized_pc = organized_pc_to_unorganized_pc(organized_pc=organized_pc).numpy()
        
        nonzero_indices = np.nonzero(np.all(unorganized_pc != 0, axis=1))[0]
        unorganized_pc_no_zeros = unorganized_pc[nonzero_indices, :]

        if random.randint(0,100)<=100*self.p:
            pcd, mask = stretching(unorganized_pc_no_zeros)
            label = 1
      
        pcd = torch.Tensor(pcd)
        mask = torch.Tensor(mask)

        return pcd,mask,label
