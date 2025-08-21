import torch
import torch.optim as optim
import torch.nn as nn
from torch.amp import autocast, GradScaler
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm
import numpy as np


class Trainer:
    def __init__(self, model, config, train_loader, val_loader):
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = torch.device(self.config['training']["device"])
        self.model = model.to(self.device)

        self.epochs = self.config['training']["epochs"]
        self.criterion = nn.CrossEntropyLoss(ignore_index=-1)  # ✅ ignore invalid labels
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.config['training']["lr"], weight_decay=1e-4)

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=self.optimizer, mode="min", factor=0.1, patience=3, verbose=True
        )

        self.scaler = GradScaler()

    def train(self):
        best_val_f1 = 0

        for epoch in range(self.epochs):
            self.model.train()
            running_loss = 0.0
            all_labels, all_preds = [], []

            print(f"\nEpoch {epoch + 1}/{self.epochs}")
            print(f"Current LR: {self.optimizer.param_groups[0]['lr']}")

            for img, label in tqdm(self.train_loader, desc=f"Training Epoch {epoch + 1}"):
                img, label = img.to(self.device), label.to(self.device)

                self.optimizer.zero_grad()

                with autocast(device_type=self.device.type):
                    output = self.model(img)
                    loss = self.criterion(output, label)

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

                running_loss += loss.item()
                _, predicted = torch.max(output, 1)

                all_labels.extend(label.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())


            # Epoch metrics
            train_f1 = f1_score(all_labels, all_preds, average="weighted")
            train_acc = accuracy_score(all_labels, all_preds)
            train_loss = running_loss / len(self.train_loader)

            print(f"Train Loss: {train_loss:.4f} | Train F1: {train_f1:.4f} | Train Acc: {train_acc:.4f}")

            # Validation
            val_loss, val_f1, val_acc = self.validate()

            self.scheduler.step(val_loss)

            print(f"Epoch {epoch+1}: LR = {self.optimizer.param_groups[0]['lr']}")

            # Save Best Model
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                torch.save(self.model.state_dict(), f"{self.config['training']['save_dir']}/best_model.pth")
                print(f"💾 Best Model Saved! Val F1: {val_f1:.4f} | Val Acc: {val_acc:.4f}")

    def validate(self):
        self.model.eval()
        running_loss = 0.0
        all_labels, all_preds = [], []

        with torch.no_grad():
            for img, label in tqdm(self.val_loader, desc="Validating"):
                img, label = img.to(self.device), label.to(self.device)

                output = self.model(img)
                loss = self.criterion(output, label)

                running_loss += loss.item()
                _, predicted = torch.max(output, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(label.cpu().numpy())

        val_f1 = f1_score(all_labels, all_preds, average="weighted")
        val_acc = accuracy_score(all_labels, all_preds)
        avg_val_loss = running_loss / len(self.val_loader)

        print(f"✅ Val Loss: {avg_val_loss:.4f} | Val F1: {val_f1:.4f} | Val Acc: {val_acc:.4f}")
        return avg_val_loss, val_f1, val_acc
