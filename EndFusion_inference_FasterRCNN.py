import torch
import numpy as np
import cv2
import os
import xml.etree.ElementTree as ET
from torch.utils.data import Dataset, DataLoader
from torchvision.ops import box_iou, nms
from torchvision.transforms import functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2

from FasterRCNN_rgb_new import create_model

class LLVIPFusionDataset(Dataset):
    def __init__(self, root_dir, split='test', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        
        self.rgb_dir = os.path.join(root_dir, 'visible', split)
        self.ir_dir = os.path.join(root_dir, 'infrared', split)
        self.annotation_dir = os.path.join(root_dir, 'Annotations')
        
        self.image_files = [f for f in os.listdir(self.rgb_dir) if f.endswith('.jpg')]
        
        print(f"Found {len(self.image_files)} image pairs in {split} set")
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        rgb_path = os.path.join(self.rgb_dir, img_name)
        rgb_image = cv2.imread(rgb_path)
        if rgb_image is None:
            print(f"Could not load RGB image {rgb_path}")
            return None, None, None
        else:
            rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
        
        ir_path = os.path.join(self.ir_dir, img_name)
        ir_image = cv2.imread(ir_path)
        if ir_image is None:
            print(f"Could not load IR image {ir_path}")
            return None, None, None
        else:
            ir_image = cv2.cvtColor(ir_image, cv2.COLOR_BGR2RGB)
        
        annotation_name = img_name.replace('.jpg', '.xml')
        annotation_path = os.path.join(self.annotation_dir, annotation_name)
        
        boxes, labels = self.parse_annotation(annotation_path)
        
        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)
        
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        rgb_image = F.to_tensor(rgb_image)
        ir_image = F.to_tensor(ir_image)
        
        target = {}
        target['boxes'] = boxes
        target['labels'] = labels
        target['image_id'] = torch.tensor([idx])
        target['area'] = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]) if len(boxes) > 0 else torch.tensor([])
        target['iscrowd'] = torch.zeros((len(boxes),), dtype=torch.int64)
        
        return rgb_image, ir_image, target
    
    def parse_annotation(self, annotation_path):
        try:
            tree = ET.parse(annotation_path)
            root = tree.getroot()
            
            boxes = []
            labels = []
            
            size = root.find('size')
            img_width = int(size.find('width').text)
            img_height = int(size.find('height').text)
            
            for obj in root.findall('object'):
                label = 1                  
                bbox = obj.find('bndbox')
                xmin = float(bbox.find('xmin').text)
                ymin = float(bbox.find('ymin').text)
                xmax = float(bbox.find('xmax').text)
                ymax = float(bbox.find('ymax').text)
                
                xmin = max(0, xmin)
                ymin = max(0, ymin)
                xmax = min(img_width, xmax)
                ymax = min(img_height, ymax)
                
                if xmin >= xmax or ymin >= ymax:
                    continue
                    
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(label)
            
            return boxes, labels
        except Exception as e:
            print(f"Error parsing annotation {annotation_path}: {e}")
            return [], []

def late_fusion(rgb_predictions, ir_predictions, confidence_threshold=0.3):
    fused_predictions = []
    
    for rgb_pred, ir_pred in zip(rgb_predictions, ir_predictions):
        rgb_keep = rgb_pred['scores'] > confidence_threshold
        ir_keep = ir_pred['scores'] > confidence_threshold
        
        fused_boxes = torch.cat([rgb_pred['boxes'][rgb_keep], ir_pred['boxes'][ir_keep]])
        fused_scores = torch.cat([rgb_pred['scores'][rgb_keep], ir_pred['scores'][ir_keep]])
        fused_labels = torch.cat([rgb_pred['labels'][rgb_keep], ir_pred['labels'][ir_keep]])
        
        if len(fused_boxes) > 0:
            keep = nms(fused_boxes, fused_scores, iou_threshold=0.5)
        else:
            keep = torch.tensor([], dtype=torch.long)
        
        fused_pred = {
            'boxes': fused_boxes[keep] if len(keep) > 0 else torch.tensor([], dtype=torch.float32),
            'scores': fused_scores[keep] if len(keep) > 0 else torch.tensor([], dtype=torch.float32),
            'labels': fused_labels[keep] if len(keep) > 0 else torch.tensor([], dtype=torch.int64)
        }
        fused_predictions.append(fused_pred)
    
    return fused_predictions

def evaluate_late_fusion(rgb_model, ir_model, data_loader, device='cuda'):
    rgb_model.eval()
    ir_model.eval()
    rgb_model.to(device)
    ir_model.to(device)
    
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0
    
    precisions_50 = []
    precisions_95 = []
    
    print("Evaluating Late Fusion...")
    
    with torch.no_grad():
        for batch_idx, (rgb_images, ir_images, targets) in enumerate(data_loader):
            rgb_images = [img.to(device) for img in rgb_images]
            ir_images = [img.to(device) for img in ir_images]

            rgb_predictions = rgb_model(rgb_images)
            ir_predictions = ir_model(ir_images)

            fused_predictions = late_fusion(rgb_predictions, ir_predictions)

            for fused_pred, target in zip(fused_predictions, targets):
                keep = fused_pred['scores'] > 0.5
                pred_boxes = fused_pred['boxes'][keep]
                gt_boxes = target['boxes'].to(device)
                
                total_gt += len(gt_boxes)
                
                if len(pred_boxes) > 0 and len(gt_boxes) > 0:
                    iou_matrix = box_iou(pred_boxes, gt_boxes)
                    
                    # For mAP@0.5
                    tp_50 = 0
                    matched_50 = set()
                    for i in range(len(pred_boxes)):
                        max_iou, gt_idx = iou_matrix[i].max(0)
                        if max_iou > 0.5 and gt_idx not in matched_50:
                            tp_50 += 1
                            matched_50.add(gt_idx)
                    
                    fp_50 = len(pred_boxes) - tp_50
                    precision_50 = tp_50 / (tp_50 + fp_50) if (tp_50 + fp_50) > 0 else 0
                    precisions_50.append(precision_50)
                    
                    iou_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
                    image_precisions = []
                    
                    for iou_thresh in iou_thresholds:
                        tp = 0
                        matched = set()
                        for i in range(len(pred_boxes)):
                            max_iou, gt_idx = iou_matrix[i].max(0)
                            if max_iou > iou_thresh and gt_idx not in matched:
                                tp += 1
                                matched.add(gt_idx)
                        fp = len(pred_boxes) - tp
                        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
                        image_precisions.append(prec)
                    
                    precisions_95.append(np.mean(image_precisions))
                    
                    total_tp += tp_50
                    total_fp += fp_50
                    total_fn += len(gt_boxes) - len(matched_50)
                
                elif len(pred_boxes) == 0 and len(gt_boxes) > 0:
                    total_fn += len(gt_boxes)
                elif len(pred_boxes) > 0 and len(gt_boxes) == 0:
                    total_fp += len(pred_boxes)
            
            if batch_idx % 10 == 0:
                print(f"Processed {batch_idx} batches...")
    
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / total_gt if total_gt > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    map_50 = np.mean(precisions_50) if precisions_50 else 0
    map_95 = np.mean(precisions_95) if precisions_95 else 0
    
    return precision, recall, map_50, map_95, f1

def collate_fn(batch):
    return tuple(zip(*batch))

def main():
    DATA_PATH = "/home/23ucs591/projects/LLVIP"
    RGB_MODEL_PATH = "/home/23ucs591/projects/faster_rcnn_llvip_new.pth"  
    IR_MODEL_PATH = "/home/23ucs591/projects/faster_rcnn_llvip_ir_new.pth"  
    BATCH_SIZE = 4
    NUM_CLASSES = 2
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Using device: {DEVICE}")
    print("Loading fusion dataset...")
    fusion_dataset = LLVIPFusionDataset(
        root_dir=DATA_PATH,
        split='test'
    )
    
    fusion_loader = DataLoader(
        fusion_dataset, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn
    )
    
    print("Loading RGB model...")
    rgb_model = create_model(num_classes=NUM_CLASSES, pretrained=False)
    rgb_model.load_state_dict(torch.load(RGB_MODEL_PATH, map_location=DEVICE))
    rgb_model.to(DEVICE)
    
    print("Loading IR model...")
    ir_model = create_model(num_classes=NUM_CLASSES, pretrained=False)
    ir_model.load_state_dict(torch.load(IR_MODEL_PATH, map_location=DEVICE))
    ir_model.to(DEVICE)
    
    print("Evaluating Late Fusion...")
    precision, recall, map_50, map_95, f1 = evaluate_late_fusion(rgb_model, ir_model, fusion_loader, DEVICE)
    

    print("LATE FUSION RESULTS")
    print("="*50)
    print(f"Precision:    {precision:.4f}")
    print(f"Recall:       {recall:.4f}")
    print(f"mAP@0.5:      {map_50:.4f}")
    print(f"mAP@0.5:0.95: {map_95:.4f}")
    print(f"F1 Score:     {f1:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()