import os
import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import xml.etree.ElementTree as ET
from torchvision.transforms import functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import random

class LLVIPDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        
        # LLVIP dataset structure
        self.image_dir = os.path.join(root_dir,'infrared', split)
        self.annotation_dir = os.path.join(root_dir, 'Annotations')
        
        # Get all image files
        self.image_files = [f for f in os.listdir(self.image_dir) if f.endswith('.jpg')]
        
        print(f"Found {len(self.image_files)} images in {split} set")
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load annotations
        annotation_name = img_name.replace('.jpg', '.xml')
        annotation_path = os.path.join(self.annotation_dir, annotation_name)
        
        boxes, labels = self.parse_annotation(annotation_path)
        
        # Convert to numpy arrays for albumentations
        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)
        
        # Apply transformations
        if self.transform:
            try:
                transformed = self.transform(image=image, bboxes=boxes, labels=labels)
                image = transformed['image']
                boxes = np.array(transformed['bboxes'], dtype=np.float32)
                labels = np.array(transformed['labels'], dtype=np.int64)
            except Exception as e:
                print(f"Error transforming image {img_name}: {e}")
                image = F.to_tensor(image)
        else:
            image = F.to_tensor(image)
        
        # Convert to tensors after transformations
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        target = {}
        target['boxes'] = boxes
        target['labels'] = labels
        target['image_id'] = torch.tensor([idx])
        target['area'] = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]) if len(boxes) > 0 else torch.tensor([])
        target['iscrowd'] = torch.zeros((len(boxes),), dtype=torch.int64)
        
        return image, target
    
    def parse_annotation(self, annotation_path):
        """Parse XML annotation file"""
        try:
            tree = ET.parse(annotation_path)
            root = tree.getroot()
            
            boxes = []
            labels = []
            
            # Get image size
            size = root.find('size')
            img_width = int(size.find('width').text)
            img_height = int(size.find('height').text)
            
            for obj in root.findall('object'):
                # LLVIP typically has 'person' as the main class
                label = 1  # 0 is background, 1 is person
                
                bbox = obj.find('bndbox')
                xmin = float(bbox.find('xmin').text)
                ymin = float(bbox.find('ymin').text)
                xmax = float(bbox.find('xmax').text)
                ymax = float(bbox.find('ymax').text)
                
                # Ensure coordinates are within image bounds
                xmin = max(0, xmin)
                ymin = max(0, ymin)
                xmax = min(img_width, xmax)
                ymax = min(img_height, ymax)
                
                # Skip invalid boxes
                if xmin >= xmax or ymin >= ymax:
                    continue
                    
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(label)
            
            return boxes, labels
        except Exception as e:
            print(f"Error parsing annotation {annotation_path}: {e}")
            return [], []


def collate_fn(batch):
    return tuple(zip(*batch))

# Model Creation
def create_model(num_classes=2, pretrained=True):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=pretrained)
    
    # Replace the classifier with a new one for num_classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes)
    
    return model

# Training Function
def train_model(model, train_loader, val_loader, num_epochs=10, device='cuda'):
    
    model.to(device)
    
    # Parameters
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    
    # Learning rate scheduler
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    
    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 50)
        
        # Training phase
        model.train()
        epoch_train_loss = 0
        batch_count = 0
        
        for batch_idx, (images, targets) in enumerate(train_loader):
            # Skip empty batches
            if len(images) == 0:
                continue
                
            images = [image.to(device) for image in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            # Check for empty targets and skip
            valid_batch = True
            for target in targets:
                if len(target['boxes']) == 0:
                    valid_batch = False
                    break
            
            if not valid_batch:
                continue
            
            try:
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                
                # Check for NaN losses
                if torch.isnan(losses):
                    print(f"NaN loss detected in batch {batch_idx}, skipping")
                    continue
                
                optimizer.zero_grad()
                losses.backward()
                optimizer.step()
                
                epoch_train_loss += losses.item()
                batch_count += 1
                
                if batch_count % 100 == 0:
                    print(f'Batch {batch_count}, Loss: {losses.item():.4f}')
                    
            except Exception as e:
                print(f"Error in batch {batch_idx}: {e}")
                continue
        
        if batch_count == 0:
            print("No valid batches in this epoch")
            continue
            
        avg_train_loss = epoch_train_loss / batch_count
        train_losses.append(avg_train_loss)
        
        # Validation phase - FIXED: Calculate validation loss properly
        model.train()  # Keep model in train mode to get losses
        epoch_val_loss = 0
        val_batch_count = 0
        
        with torch.no_grad():
            for batch_idx, (images, targets) in enumerate(val_loader):
                if len(images) == 0:
                    continue
                    
                images = [image.to(device) for image in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                
                # Skip batches with empty targets
                valid_batch = True
                for target in targets:
                    if len(target['boxes']) == 0:
                        valid_batch = False
                        break
                
                if not valid_batch:
                    continue
                
                try:
                    # In train mode, model returns loss_dict
                    loss_dict = model(images, targets)
                    losses = sum(loss for loss in loss_dict.values())
                    
                    if not torch.isnan(losses):
                        epoch_val_loss += losses.item()
                        val_batch_count += 1
                        
                except Exception as e:
                    print(f"Validation error in batch {batch_idx}: {e}")
                    continue
        
        if val_batch_count > 0:
            avg_val_loss = epoch_val_loss / val_batch_count
            val_losses.append(avg_val_loss)
        else:
            avg_val_loss = float('inf')
            val_losses.append(avg_val_loss)
        
        lr_scheduler.step()
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'faster_rcnn_llvip_ir_new.pth')
            print(f"Best model updated at epoch {epoch+1}")
        
        print(f'Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
        print()
    
    return train_losses, val_losses


def main():
    DATA_PATH = "/home/23ucs591/projects/LLVIP"  # Change this to your LLVIP dataset path
    NUM_EPOCHS = 40
    BATCH_SIZE = 4  # Reduced batch size to avoid memory issues
    NUM_CLASSES = 2  # background + person
    
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Using device: {device}")
    print("Loading datasets...")
    train_dataset = LLVIPDataset(
        root_dir=DATA_PATH,
        split='train',
        #transform=get_transform(train=True)
    )
    
    val_dataset = LLVIPDataset(
        root_dir=DATA_PATH,
        split='test',  # LLVIP uses 'test' for validation
        #transform=get_transform(train=False)
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=2
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=2
    )
    
    print("Creating model...")
    model = create_model(num_classes=NUM_CLASSES, pretrained=True)
    
    # Train model
    print("Starting training...")
    train_losses, val_losses = train_model(
        model, train_loader, val_loader, 
        num_epochs=NUM_EPOCHS, device=device
    )
    
    # Save model
    #torch.save(model.state_dict(), 'faster_rcnn_llvip_ir_new.pth')
    #print("Model saved as 'faster_rcnn_llvip_new.pth'")

if __name__ == "__main__":
    main()