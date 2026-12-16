# VGGT-Z: VGGT Feature Replacement for All-in-One Medical Image Restoration

本仓库记录 VGGT 替换实验（VGGT-Z）：在 TAT（Task-Adaptive Transformer for All-in-One Medical Image Restoration）的基础上，仅替换任务表示 Z 的生成分支，其余结构保持不变，探索冻结的视觉基础模型特征能否为 All-in-One 医学图像复原带来增益。

## 方法

- 保留 TAT 原有的 8 层瓶颈 Transformer、解码器、复原路径与原始损失。
- 仅修改 Z 生成分支：灰度 LQ 复制为三通道，双线性放大至 518x518，送入冻结的 VGGT。
- 取 VGGT aggregator 第 23 层输出，移除 5 个特殊 token，得到 2048x37x37 特征。
- 自适应平均池化为 2048x16x16 的 Z，经 GAP 得到 2048 维向量，再经两层 GELU MLP 与 8 个核生成头生成动态卷积核。
- 每张图独立处理，sequence length = 1，无跨图交互。
- VGGT 在线提取特征，采用 eval、no_grad、BF16，不参与优化器与 EMA 更新；TAT 及损失使用 FP32。

## 训练设置

- 数据：All-in-One 医学图像复原数据，CT / MRI / PET 三个模态。
- 配对随机 128x128 训练裁剪。
- 每次更新 CT / MRI / PET 各 4 张，有效 batch = 12；TAT 前向 batch = 4，梯度累积 3 次。
- AdamW，lr = 2e-4，betas = (0.9, 0.99)，weight_decay = 0.01。
- 余弦调度 400,000 步，eta_min = 1e-7，seed = 42，EMA = 0.999。
- 每 1,000 步验证并保存检查点；按原 TAT 协议，以验证集最佳检查点（176,000 步）进行完整测试。

## 实验结果

完整测试结果（PSNR / SSIM / RMSE）：

| 方法 | CT | MRI | PET | 平均 PSNR / SSIM |
|---|---|---|---|---|
| TAT 原论文 | 33.80 / 0.9192 / 8.3642 | 32.10 / 0.9402 / 28.9145 | 37.28 / 0.9480 / 0.0856 | 34.39 / 0.9358 |
| TAT 复现 | 33.7867 / 0.919046 / 8.37143 | 32.0663 / 0.940135 / 28.9913 | 37.2519 / 0.948379 / 0.0860211 | 34.3683 / 0.935853 |
| VGGT 替换实验 | 33.7955 / 0.919148 / 8.3636 | 32.0705 / 0.940155 / 28.9649 | 37.2274 / 0.948260 / 0.08627 | 34.3645 / 0.935854 |

结论：VGGT 替换实验与 TAT 复现基本持平（平均 PSNR -0.0038 dB，SSIM +0.000001），无实质改进。可能原因包括 VGGT 特征空间分辨率较低（37x37），以及特征被压缩为全局动态核后内部几何信息大幅丢失。后续工作将探索特征上采样与逐像素动态滤波，保留空间信息。

测试集规模：CT 211 张，MRI 11,400 张，PET 2,044 张。平均为三模态等权平均；RMSE 量纲因模态而异，不做平均。

## 代码结构

- `train_vggt_z.py`：VGGT-Z 训练与完整测试入口，训练结束自动加载最佳检查点运行全量测试。
- `model/TAT_VGGT_Z.py`：VGGT 特征提取与 Z 生成分支。
- `model/TAT.py`：TAT 主干网络。
- `main_TAT.py`：原 TAT 训练入口（基线复现）。
- `loss/`：原始损失与自动加权损失。
- `evaluation/`：PSNR / SSIM / RMSE 评估。
- `third_party/vggt/`：VGGT 官方代码（权重未包含在仓库中）。

## 说明

- 数据集、模型权重与检查点未上传至本仓库，需按原始数据与 VGGT 官方权重自行准备。
- 本仓库仅包含已跑完的 VGGT 替换实验，不包含后续探索中的实验。

## 运行准备

```bash
pip install -r requirements.txt
```

- VGGT 权重默认放在 `third_party/vggt_ckpt/model.pt`，也可用 `--vggt-checkpoint` 指定其他路径。
- 数据根目录用 `--data-root` 指定（数据集未包含在本仓库中）。
- 训练入口为 `train_vggt_z.py`，完整参数见 `python train_vggt_z.py --help`；默认总步数 400,000。
- 注意：数据加载代码（`data/` 目录）未公开，克隆本仓库后入口暂时无法直接运行，需自行实现数据加载或联系作者获取。
