# Object Detection on LLVIP using YOLOv5, Faster R-CNN and CSSA Fusion

This repository contains code for a B.Tech mini-project on multimodal pedestrian detection using the LLVIP dataset, combining RGB and infrared (IR) images with YOLOv5, Faster R-CNN, end-to-end late fusion, and a CSSA (Channel Switching and Spatial Attention) based fusion model. [attached_file:1]

## Project overview

- Dataset: LLVIP (paired low-light visible and IR frames, mainly pedestrians, 12025 train / 3463 test image pairs). 
- Models:
  - YOLOv5 on RGB and IR modalities.
  - Faster R-CNN with ResNet-50 FPN backbone on RGB and IR.
  - End fusion:
    - Weighted Boxes Fusion on YOLOv5 outputs.
    - Score/NMS-based voting on Faster R-CNN outputs.
  - CSSA-based multimodal detector with dual-branch backbone, fusion at multiple feature levels and FPN.

According to the experiments, YOLOv5 generally achieves higher accuracy and speed than Faster R-CNN on this dataset, while CSSA-based fusion improves robustness in low-light multimodal scenarios compared to single-modality baselines. 
