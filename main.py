from Trainer import Trainer
from DataLoader import MaskDataset, do_dataloader
from utils import load_config
from Model import FaceMaskModel

if __name__ == '__main__':
    
    config = load_config("config.yaml")
    
    train_dataset = MaskDataset(
            config,
            split="train"
        )
    val_dataset = MaskDataset(
            config,
            split="val"
        )

    train_loader = do_dataloader(train_dataset, config)

    val_loader = do_dataloader(val_dataset, config)


    # Model
    model = FaceMaskModel(num_classes=config['dataset']["num_classes"], freeze_backbone=config["training"]["freeze_backbone"])

    # Trainer
    trainer = Trainer(model, config, train_loader, val_loader)
    trainer.train()
