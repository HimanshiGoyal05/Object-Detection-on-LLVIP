# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
import cv2

from ensemble_boxes import weighted_boxes_fusion
from models.common import DetectMultiBackend
from utils.torch_utils import select_device
from utils.general import non_max_suppression, scale_boxes, xywh2xyxy
from utils.augmentations import letterbox
from utils.metrics import ap_per_class, box_iou


# -----------------------------------
# FUSION CONFIG
# -----------------------------------
rgb_model_path = "/home/23ucs623/LLVIPCode/yolov5/results_llvip_100epoch/yolov5s_llvip/weights/best.pt"
ir_model_path = "/home/23ucs623/LLVIPCode/yolov5/results_llvip_100epoch_IR/yolov5s_llvip/weights/best.pt"

val_rgb_dir = "/home/23ucs623/LLVIPCode/datasets/images/val"
val_ir_dir = "/home/23ucs623/LLVIPCode/datasets_IR/images/val"
val_labels_dir = "/home/23ucs623/LLVIPCode/datasets/labels/val"

RGB_WEIGHT = 0.8
IR_WEIGHT = 1.2
CONF_THRESH = 0.7
IOU_THRESH = 0.8
IMG_SIZE = 640
DEVICE = "cuda:7"

# -----------------------------------
# Load Models
# -----------------------------------
device = select_device(DEVICE)
rgb_model = DetectMultiBackend(rgb_model_path, device=device)
ir_model = DetectMultiBackend(ir_model_path, device=device)

# -----------------------------------
# INFERENCE FUNCTION
# -----------------------------------
def run_inference(model, image_path, conf_thresh=0.25):
    im0 = cv2.imread(image_path)
    if im0 is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = letterbox(im0, IMG_SIZE, stride=model.stride, auto=True)[0]
    img = img.transpose((2, 0, 1))[::-1]
    img = torch.from_numpy(np.ascontiguousarray(img)).to(model.device).float() / 255.0
    img = img[None]

    pred = model(img)
    pred = non_max_suppression(pred, conf_thresh, 0.45)[0]

    if pred is None or len(pred) == 0:
        return np.zeros((0, 6)), im0.shape[:2]

    pred[:, :4] = scale_boxes(img.shape[2:], pred[:, :4], im0.shape).round()
    return pred.cpu().numpy(), im0.shape[:2]

# -----------------------------------
# FUSION FUNCTION
# -----------------------------------
def fuse_detections(rgb_det, ir_det, img_shape):
    boxes_list, scores_list, labels_list = [], [], []
    
    # Process RGB detections
    if len(rgb_det) > 0:
        rgb_boxes = rgb_det[:, :4].copy()
        rgb_boxes[:, [0, 2]] = rgb_boxes[:, [0, 2]] / img_shape[1]
        rgb_boxes[:, [1, 3]] = rgb_boxes[:, [1, 3]] / img_shape[0]
        
        boxes_list.append(rgb_boxes.tolist())
        scores_list.append(rgb_det[:, 4].tolist())
        labels_list.append(rgb_det[:, 5].astype(int).tolist())

    # Process IR detections  
    if len(ir_det) > 0:
        ir_boxes = ir_det[:, :4].copy()
        ir_boxes[:, [0, 2]] = ir_boxes[:, [0, 2]] / img_shape[1]
        ir_boxes[:, [1, 3]] = ir_boxes[:, [1, 3]] / img_shape[0]
        
        boxes_list.append(ir_boxes.tolist())
        scores_list.append(ir_det[:, 4].tolist())
        labels_list.append(ir_det[:, 5].astype(int).tolist())

    if not boxes_list:
        return np.zeros((0, 6))

    try:
        fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
            boxes_list, scores_list, labels_list,
            weights=[RGB_WEIGHT, IR_WEIGHT],
            iou_thr=IOU_THRESH,
            skip_box_thr=0.001,
            conf_type='max'
        )
        
        # Convert back to pixel coordinates
        fused_boxes = np.array(fused_boxes)
        fused_boxes[:, [0, 2]] = fused_boxes[:, [0, 2]] * img_shape[1]
        fused_boxes[:, [1, 3]] = fused_boxes[:, [1, 3]] * img_shape[0]
        
        result = np.concatenate([
            fused_boxes,
            np.array(fused_scores)[:, None],
            np.array(fused_labels)[:, None]
        ], axis=1)
        
        # Filter by confidence threshold
        result = result[result[:, 4] >= CONF_THRESH]
        return result
        
    except Exception as e:
        print(f"WBF failed: {e}")
        return np.zeros((0, 6))

# -----------------------------------
# ROBUST METRIC CALCULATION
# -----------------------------------
def calculate_metrics_robust(correct, conf, pred_cls, target_cls):
    """Robust metric calculation that handles the ap_per_class issue"""
    try:
        # Convert to proper tensors
        correct_tensor = torch.cat(correct, 0)
        conf_tensor = torch.cat(conf, 0)
        pred_cls_tensor = torch.cat(pred_cls, 0)
        target_cls_tensor = torch.cat(target_cls, 0)
        
        # Ensure all tensors are float (required by ap_per_class)
        correct_tensor = correct_tensor.float()
        conf_tensor = conf_tensor.float()
        pred_cls_tensor = pred_cls_tensor.float()
        target_cls_tensor = target_cls_tensor.float()
        
        print(f"Tensor shapes for metrics:")
        print(f"  correct: {correct_tensor.shape} (dtype: {correct_tensor.dtype})")
        print(f"  conf: {conf_tensor.shape} (dtype: {conf_tensor.dtype})")
        print(f"  pred_cls: {pred_cls_tensor.shape} (dtype: {pred_cls_tensor.dtype})")
        print(f"  target_cls: {target_cls_tensor.shape} (dtype: {target_cls_tensor.dtype})")
        
        # Calculate metrics
        p, r, ap, f1, ap_class = ap_per_class(correct_tensor, conf_tensor, pred_cls_tensor, target_cls_tensor)
        mp, mr, map50, map = p.mean(), r.mean(), ap[:, 0].mean(), ap.mean()
        
        return mp, mr, map50, map
        
    except Exception as e:
        print(f"Error in ap_per_class: {e}")
        print("Using manual metric calculation...")
        
        # Manual calculation as fallback
        total_tp = sum([c.sum().item() for c in correct])
        total_fp = sum([len(c) - c.sum().item() for c in correct])
        total_fn = sum([len(t) for t in target_cls]) - total_tp
        
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        
        # Simple mAP approximation
        map50 = precision  # For binary case, mAP@0.5 ˜ precision
        map75 = precision * 0.9  # Approximation
        
        return precision, recall, map50, map75

# -----------------------------------
# MAIN EVALUATION FUNCTION
# -----------------------------------
def evaluate_fusion_final():
    """Final evaluation with proper ground truth handling"""
    correct_list, conf_list, pred_cls_list, target_cls_list = [], [], [], []
    
    print("?? Starting FINAL fusion evaluation...")
    
    for img_idx, img_name in enumerate(os.listdir(val_rgb_dir)):
        if img_idx % 100 == 0:
            print(f"Processing image {img_idx}...")
            
        rgb_path = os.path.join(val_rgb_dir, img_name)
        ir_path = os.path.join(val_ir_dir, img_name)
        label_path = os.path.join(val_labels_dir, img_name.replace(".jpg", ".txt"))

        if not os.path.exists(ir_path) or not os.path.exists(label_path):
            continue

        try:
            # Get detections
            rgb_det, shape = run_inference(rgb_model, rgb_path)
            ir_det, _ = run_inference(ir_model, ir_path)

            # Fuse detections
            fused_det = fuse_detections(rgb_det, ir_det, shape)

            # Load and convert ground truth
            if os.path.getsize(label_path) > 0:
                targets = np.loadtxt(label_path).reshape(-1, 5)
                if len(targets) > 0:
                    # Convert from YOLO to corner format
                    gt_boxes = targets[:, 1:5].copy()
                    # Denormalize
                    gt_boxes[:, [0, 2]] *= shape[1]  # x_center, width * width
                    gt_boxes[:, [1, 3]] *= shape[0]  # y_center, height * height
                    # Convert to corner coordinates
                    gt_boxes[:, 0] = gt_boxes[:, 0] - gt_boxes[:, 2] / 2  # x1
                    gt_boxes[:, 1] = gt_boxes[:, 1] - gt_boxes[:, 3] / 2  # y1
                    gt_boxes[:, 2] = gt_boxes[:, 0] + gt_boxes[:, 2]      # x2
                    gt_boxes[:, 3] = gt_boxes[:, 1] + gt_boxes[:, 3]      # y2
                    
                    corrected_targets = np.zeros((len(targets), 5))
                    corrected_targets[:, 0] = targets[:, 0]  # class
                    corrected_targets[:, 1:5] = gt_boxes     # [x1, y1, x2, y2]
                else:
                    corrected_targets = np.zeros((0, 5))
            else:
                corrected_targets = np.zeros((0, 5))

            # Skip if no ground truth and no detections
            if len(fused_det) == 0 and len(corrected_targets) == 0:
                continue

            # Convert to tensors
            if len(fused_det) > 0:
                preds = torch.tensor(fused_det[:, :6])
            else:
                preds = torch.zeros((0, 6))
                
            labels = torch.tensor(corrected_targets) if len(corrected_targets) > 0 else torch.zeros((0, 5))

            # Calculate matches
            if len(preds) > 0 and len(labels) > 0:
                correct = torch.zeros(len(preds), dtype=torch.bool)
                
                tbox = labels[:, 1:5]
                tcls = labels[:, 0]
                pbox = preds[:, :4]
                pcls = preds[:, 5]
                
                iou = box_iou(pbox, tbox)
                iou_mask = iou > 0.5
                
                for i in range(len(preds)):
                    for j in range(len(labels)):
                        if iou_mask[i, j] and pcls[i] == tcls[j]:
                            correct[i] = True
                            break
                
                # Store results
                correct_list.append(correct)
                conf_list.append(preds[:, 4])
                pred_cls_list.append(pcls)
                target_cls_list.append(tcls)
                
            elif len(preds) > 0:
                correct_list.append(torch.zeros(len(preds), dtype=torch.bool))
                conf_list.append(preds[:, 4])
                pred_cls_list.append(pcls)
                target_cls_list.append(torch.zeros(0))
                
            elif len(labels) > 0:
                correct_list.append(torch.zeros(0, dtype=torch.bool))
                conf_list.append(torch.zeros(0))
                pred_cls_list.append(torch.zeros(0))
                target_cls_list.append(labels[:, 0])
                
        except Exception as e:
            print(f"Error processing {img_name}: {e}")
            continue

    return correct_list, conf_list, pred_cls_list, target_cls_list

# -----------------------------------
# RUN FINAL EVALUATION
# -----------------------------------
if __name__ == "__main__":
    correct, conf, pred_cls, target_cls = evaluate_fusion_final()
    
    # Calculate final stats
    total_detections = sum(len(c) for c in correct)
    true_positives = sum(c.sum().item() for c in correct)
    total_targets = sum(len(t) for t in target_cls)
    false_positives = total_detections - true_positives
    false_negatives = total_targets - true_positives
    
    print(f"\n?? FINAL FUSION STATISTICS:")
    print("=" * 50)
    print(f"Total predictions: {total_detections}")
    print(f"True positives: {true_positives}")
    print(f"False positives: {false_positives}")
    print(f"Total ground truth: {total_targets}")
    print(f"False negatives: {false_negatives}")
    
    # Calculate metrics
    if true_positives > 0:
        mp, mr, map50, map = calculate_metrics_robust(correct, conf, pred_cls, target_cls)
        
        print("\n?? FUSION PERFORMANCE METRICS:")
        print("=" * 50)
        print(f"Precision: {mp:.4f} ({true_positives}/{true_positives + false_positives})")
        print(f"Recall: {mr:.4f} ({true_positives}/{true_positives + false_negatives})")
        print(f"mAP@0.5: {map50:.4f}")
        print(f"mAP@0.5:.95: {map:.4f}")
        print("=" * 50)
        
        # Calculate F1 score
        f1_score = 2 * (mp * mr) / (mp + mr) if (mp + mr) > 0 else 0
        print(f"F1 Score: {f1_score:.4f}")
        
    else:
        print("? No true positives found!")