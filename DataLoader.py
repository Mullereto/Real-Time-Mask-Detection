import os
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from ultralytics import YOLO
import xml.etree.ElementTree as ET
from torch.utils.data import DataLoader
from utils import load_config

class MaskDataset(Dataset):
    def __init__(self, config, split:str):
        if split == "train":
            self.img_dir = config["dataset"]["images_dir"]
            self.ann_dir = config["dataset"]["annotations_dir"]
        else:
            self.img_dir = config["val"]["images_dir"]
            self.ann_dir = config["val"]["annotations_dir"]

        self.classes = config["dataset"].get("classes", ["with_mask", "without_mask", "mask_weared_incorrect"])
        self.conf = config["yolo"].get("conf", 0.25)
        self.model_path = config["yolo"]["model_path"]
        
        self.transform = self.do_transform()
        self.img_files = [f for f in os.listdir(self.img_dir) if f.endswith(".png")]
        self.annotation_files  = os.listdir(self.ann_dir)

        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        
        self.samples = self.do_samples()
        
        self.yolo = YOLO(self.model_path)
        
    def __len__(self):
        return len(self.img_files)

    def do_transform(self):
        transformer = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                    [0.229, 0.224, 0.225])
                ])
        return transformer
    
    def do_samples(self):
        samples = []
        for img_name in self.img_files:
            img_path = os.path.join(self.img_dir, img_name)
            xml_path = os.path.join(self.ann_dir, img_name.replace(".png", ".xml"))

            tree = ET.parse(xml_path)
            root = tree.getroot()

            for obj in root.findall("object"):
                cls_name = obj.find("name").text
                label = self.class_to_idx[cls_name]

                bbox = obj.find("bndbox")
                x_min = int(bbox.find("xmin").text)
                y_min = int(bbox.find("ymin").text)
                x_max = int(bbox.find("xmax").text)
                y_max = int(bbox.find("ymax").text)

                samples.append((img_path, (x_min, y_min, x_max, y_max, label)))
        return samples
    
    def __getitem__(self, idx):
        img_path, (x1, y1, x2, y2, label) = self.samples[idx]

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face = img[y1:y2, x1:x2]

        if self.transform:
            face = self.transform(face)

        return face, torch.tensor(label, dtype=torch.long)


def do_dataloader(dataset, config):
    dataloader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=config["training"]["shuffle"],
        num_workers=config["training"]["num_workers"],
    )
    return dataloader


if __name__ == '__main__':
    config = load_config("config.yaml")
    
    dataset = MaskDataset(config, split="train")


    loader = do_dataloader(dataset, config)

    for batch in loader:
        print(batch)
        break


