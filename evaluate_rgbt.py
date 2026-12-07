# MIT License

# Copyright (c) 2022 Intelligent Systems Lab Org

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# File author: Shariq Farooq Bhat

import argparse
from pprint import pprint

import torch
from zoedepth.utils.easydict import EasyDict as edict
from tqdm import tqdm
import numpy as np
import os
import json
from PIL import Image
import cv2
import torch.nn.functional as F
from zoedepth.data.data_mono import DepthDataLoader
from zoedepth.data.data_mono_thermal import ThermalDepthDataLoader
from zoedepth.data.data_thermal_rgbtd import RGBTDepthDataLoader
from zoedepth.models.builder import build_model
from zoedepth.utils.arg_utils import parse_unknown
from zoedepth.utils.config import change_dataset, get_config, ALL_EVAL_DATASETS, ALL_INDOOR, ALL_OUTDOOR
from zoedepth.utils.misc import (RunningAverageDict, colors, compute_metrics, compute_metrics_weighted, count_parameters)

from torch.nn.functional import grid_sample


def _to_uint8_vis(arr_2d: np.ndarray, mode="percentile", pmin=1, pmax=99, eps=1e-8):
    """
    arr_2d: (H,W) float
    returns: (H,W) uint8 [0,255]
    """
    x = arr_2d.astype(np.float32)

    if mode == "percentile":
        lo = np.percentile(x, pmin)
        hi = np.percentile(x, pmax)
    elif mode == "minmax":
        lo = float(x.min())
        hi = float(x.max())
    else:
        raise ValueError(f"Unknown mode: {mode}")

    x = (x - lo) / (hi - lo + eps)
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0).round().astype(np.uint8)

@torch.no_grad()
def save_feature_gradients(
    feat: torch.Tensor,
    save_dir: str,
    file_prefix: str,
    use_abs=False,
    vis_mode="percentile",
    pmin=1,
    pmax=99,
    eps=1e-8,
    save_components=True,
    out_size=(256, 640),   # ✅ (H,W)
):
    """
    feat:
      - [B, N, D] (token) where N=18*46=828, D=1024  -> internally reshaped to [B,D,18,46]
      - or [B,C,H,W] / [C,H,W] / [H,W]
    """

    os.makedirs(save_dir, exist_ok=True)

    # ✅ 1) token -> feature map (only when [B,N,D])
    if feat.ndim == 3:
        B, N, D = feat.shape
        if N == 18 * 46:  # token case
            feat = feat.permute(0, 2, 1).contiguous().view(B, D, 18, 46)  # [B,D,18,46]
        else:
            # 여기서 feat를 [C,H,W]로 해석할지 애매하니, 안전하게 에러 내거나
            # 너가 원하는 규칙이 있으면 맞춰주면 됨
            raise ValueError(f"3D feat detected but N != 828. Got shape={feat.shape}")

    # ---- 2) normalize to [B,C,H,W]
    if feat.ndim == 4:
        f = feat
    elif feat.ndim == 3:  # [C,H,W]
        f = feat.unsqueeze(0)
    elif feat.ndim == 2:  # [H,W]
        f = feat.unsqueeze(0).unsqueeze(0)
    else:
        raise ValueError(f"Unsupported feat shape: {feat.shape}")

    # batch 첫 장만 저장
    f0 = f[0].detach().float().cpu()  # [C,H,W] or [1,H,W]
    fmap = f0.mean(dim=0) if (f0.ndim == 3 and f0.shape[0] > 1) else f0.squeeze(0)  # [H,W]

    # ---- 3) gradients (on fmap)
    gx = fmap[:, 1:] - fmap[:, :-1]      # (H, W-1)
    gy = fmap[1:, :] - fmap[:-1, :]      # (H-1, W)

    if use_abs:
        gx = gx.abs()
        gy = gy.abs()

    gx_c = gx[:-1, :]   # (H-1, W-1)
    gy_c = gy[:, :-1]   # (H-1, W-1)
    mag = torch.sqrt(gx_c * gx_c + gy_c * gy_c + eps)  # (H-1, W-1)

    # ✅ 4) resize gx/gy/mag to out_size (256x640) for saving
    # interpolate expects [N,C,H,W]
    target_h, target_w = out_size

    gx_r  = F.interpolate(gx.unsqueeze(0).unsqueeze(0),  size=(target_h, target_w), mode="bilinear", align_corners=False).squeeze()
    gy_r  = F.interpolate(gy.unsqueeze(0).unsqueeze(0),  size=(target_h, target_w), mode="bilinear", align_corners=False).squeeze()
    mag_r = F.interpolate(mag.unsqueeze(0).unsqueeze(0), size=(target_h, target_w), mode="bilinear", align_corners=False).squeeze()

    # fmap도 같이 256x640으로 보고 싶으면 아래 주석 해제
    fmap_r = F.interpolate(fmap.unsqueeze(0).unsqueeze(0), size=(target_h, target_w), mode="bilinear", align_corners=False).squeeze()

    # ---- to uint8 images (resized maps 저장)
    fmap_u8 = _to_uint8_vis(fmap_r.numpy(), mode=vis_mode, pmin=pmin, pmax=pmax, eps=eps)
    mag_u8  = _to_uint8_vis(mag_r.numpy(),  mode=vis_mode, pmin=pmin, pmax=pmax, eps=eps)

    Image.fromarray(fmap_u8).save(os.path.join(save_dir, f"{file_prefix}_featmean_{target_h}x{target_w}.png"))
    Image.fromarray(mag_u8).save(os.path.join(save_dir, f"{file_prefix}_featgrad_mag_{target_h}x{target_w}.png"))

    if save_components:
        gx_u8 = _to_uint8_vis(gx_r.numpy(), mode=vis_mode, pmin=pmin, pmax=pmax, eps=eps)
        gy_u8 = _to_uint8_vis(gy_r.numpy(), mode=vis_mode, pmin=pmin, pmax=pmax, eps=eps)
        Image.fromarray(gx_u8).save(os.path.join(save_dir, f"{file_prefix}_featgrad_x_{target_h}x{target_w}.png"))
        Image.fromarray(gy_u8).save(os.path.join(save_dir, f"{file_prefix}_featgrad_y_{target_h}x{target_w}.png"))
        
        
        

def thermal_edge_scharr_clahe(img_u8: np.ndarray,
                              clahe_clip=3.0, clahe_grid=(8,8),
                              blur_ksize=3,
                              thr_mode="otsu", thr=25) -> np.ndarray:
    """
    img_u8: uint8 [H,W] or [H,W,3]
    returns: uint8 edge map [H,W] (0/255)
    """
    if img_u8.ndim == 3:
        gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_u8

    # 1) local contrast boost
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
    g = clahe.apply(gray)

    # 2) denoise a bit (optional)
    if blur_ksize and blur_ksize > 1:
        g = cv2.GaussianBlur(g, (blur_ksize, blur_ksize), 0)

    # 3) Scharr gradient (stronger than Sobel for tiny changes)
    gx = cv2.Scharr(g, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(g, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)

    # 4) normalize to 0~255
    mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 5) threshold -> binary edges
    if thr_mode == "otsu":
        _, edge = cv2.threshold(mag_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, edge = cv2.threshold(mag_u8, thr, 255, cv2.THRESH_BINARY)

    return edge

def to_uint8_img(x: torch.Tensor) -> np.ndarray:
    """
    x: torch tensor, shape [C,H,W] or [H,W], value range arbitrary
    returns: uint8 numpy image, shape [H,W] or [H,W,3]
    """
    x = x.detach().cpu()
    if x.ndim == 3:
        # [C,H,W] -> [H,W,C]
        x = x.permute(1, 2, 0).contiguous()
    x = x.numpy()

    # normalize to 0-255 for stable edge detection
    x_min, x_max = np.nanmin(x), np.nanmax(x)
    if x_max - x_min < 1e-8:
        x_norm = np.zeros_like(x, dtype=np.uint8)
    else:
        x_norm = (x - x_min) / (x_max - x_min)
        x_norm = (x_norm * 255.0).clip(0, 255).astype(np.uint8)
    return x_norm

def canny_edge_from_uint8(img_u8: np.ndarray, low=50, high=150) -> np.ndarray:
    """
    img_u8: uint8, [H,W] or [H,W,3]
    returns: uint8 edge map [H,W] (0/255)
    """
    if img_u8.ndim == 3:
        gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_u8
    # slight blur to reduce noise
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, low, high)
    return edges

def pred_depth_edge_sobel(depth: torch.Tensor, ksize=3, thr=0.15) -> np.ndarray:
    """
    depth: torch tensor, shape [H,W] (prediction depth)
    returns: uint8 edge map [H,W] (0/255)
    """
    d = depth.detach().cpu().numpy().astype(np.float32)
    d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)

    d_blur = cv2.GaussianBlur(d, (3, 3), 0)
    gx = cv2.Sobel(d_blur, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(d_blur, cv2.CV_32F, 0, 1, ksize=ksize)
    mag = np.sqrt(gx * gx + gy * gy)

    m_max = mag.max()
    mag_n = mag / (m_max + 1e-8) if m_max > 1e-8 else np.zeros_like(mag, dtype=np.float32)

    edge = (mag_n > thr).astype(np.uint8) * 255
    return edge

def save_depth_gradients_and_cosine_mask(
    depth_map_rgb,
    depth_map_thr,
    save_dir,
    file_prefix="sample",
    eps=1e-8,
    grad_vis_hw=(64, 160),
    mask_hw=(18, 30),
    gamma=1.0,
):
    """
    depth_map_rgb: torch.Tensor, shape [B,1,H,W] or [1,H,W] or [H,W]
    depth_map_thr: torch.Tensor, shape [B,1,H,W] or [1,H,W] or [H,W]
    save_dir: 저장 폴더
    file_prefix: 파일명 prefix (예: "0")
    
    저장되는 파일:
      - {file_prefix}_rgb_grad_x_abs.png
      - {file_prefix}_rgb_grad_y_abs.png
      - {file_prefix}_thr_grad_x_abs.png
      - {file_prefix}_thr_grad_y_abs.png
      - {file_prefix}_grad_cosine_mask_18x46.png
    """
    

    os.makedirs(save_dir, exist_ok=True)

    def _ensure_4d(x):
        if x.ndim == 2:
            x = x.unsqueeze(0).unsqueeze(0)   # [H,W] -> [1,1,H,W]
        elif x.ndim == 3:
            x = x.unsqueeze(0)                # [1,H,W] -> [1,1,H,W]
        return x.detach()

    def _compute_gradients(depth_map):
        # x / y gradient
        grad_x = depth_map[..., 1:] - depth_map[..., :-1]           # [B,1,H,W-1]
        grad_y = depth_map[:, :, 1:, :] - depth_map[:, :, :-1, :]   # [B,1,H-1,W]

        # pad to original size
        grad_x = F.pad(grad_x, (0, 1, 0, 0))  # right pad
        grad_y = F.pad(grad_y, (0, 0, 0, 1))  # bottom pad

        grad_x_abs = grad_x.abs()
        grad_y_abs = grad_y.abs()

        return grad_x, grad_y, grad_x_abs, grad_y_abs

    def _to_uint8_abs(t):
        # t: [B,1,H,W]
        t = t[0, 0].detach().cpu()
        t = t - t.min()
        if t.max() > 0:
            t = t / t.max()
            t = t.pow(0.5)   # 약한 gradient도 조금 더 보이게
        return (t * 255.0).clamp(0, 255).byte().numpy()

    def _to_uint8_mask(t, gamma=1.0):
        # t: [B,1,H,W], expected in [0,1]
        t = t[0, 0].detach().cpu().clamp(0, 1)
        if gamma != 1.0:
            t = t.pow(gamma)
        return (t * 255.0).clamp(0, 255).byte().numpy()
    
    def _to_blue_mask(t, gamma=1.0):
        
        t = t[0, 0].detach().cpu().clamp(0, 1)

        if gamma != 1.0:
            t = t.pow(gamma)

 
        r = (230 * (1 - t) + 0   * t)
        g = (240 * (1 - t) + 60  * t)
        b = (255 * (1 - t) + 200 * t)

        blue_img = torch.stack([r, g, b], dim=-1)  # [H,W,3]
        return blue_img.clamp(0, 255).byte().numpy()


    depth_map_rgb = _ensure_4d(depth_map_rgb)
    depth_map_thr = _ensure_4d(depth_map_thr)

    # --------------------------------------------------
    # 2) 각 depth map의 gradient 계산
    # --------------------------------------------------
    rgb_grad_x, rgb_grad_y, rgb_grad_x_abs, rgb_grad_y_abs = _compute_gradients(depth_map_rgb)
    thr_grad_x, thr_grad_y, thr_grad_x_abs, thr_grad_y_abs = _compute_gradients(depth_map_thr)

    # --------------------------------------------------
    # 3) gradient 시각화용 저장 (64,160)
    # --------------------------------------------------
    rgb_grad_x_abs_vis = F.interpolate(rgb_grad_x_abs, size=grad_vis_hw, mode="bilinear", align_corners=False)
    rgb_grad_y_abs_vis = F.interpolate(rgb_grad_y_abs, size=grad_vis_hw, mode="bilinear", align_corners=False)
    thr_grad_x_abs_vis = F.interpolate(thr_grad_x_abs, size=grad_vis_hw, mode="bilinear", align_corners=False)
    thr_grad_y_abs_vis = F.interpolate(thr_grad_y_abs, size=grad_vis_hw, mode="bilinear", align_corners=False)

    # Image.fromarray(_to_uint8_abs(rgb_grad_x_abs_vis), mode="L").save(
    #     os.path.join(save_dir, f"{file_prefix}_rgb_grad_x_abs.png")
    # )
    # Image.fromarray(_to_uint8_abs(rgb_grad_y_abs_vis), mode="L").save(
    #     os.path.join(save_dir, f"{file_prefix}_rgb_grad_y_abs.png")
    # )
    # Image.fromarray(_to_uint8_abs(thr_grad_x_abs_vis), mode="L").save(
    #     os.path.join(save_dir, f"{file_prefix}_thr_grad_x_abs.png")
    # )
    # Image.fromarray(_to_uint8_abs(thr_grad_y_abs_vis), mode="L").save(
    #     os.path.join(save_dir, f"{file_prefix}_thr_grad_y_abs.png")
    # )

    # --------------------------------------------------
    # 4) cosine similarity mask 계산용으로 18x46으로 다운샘플
    #    x,y gradient concat -> channel dim=1
    # --------------------------------------------------
    rgb_grad_x_small = F.interpolate(rgb_grad_x, size=mask_hw, mode="bilinear", align_corners=False)
    rgb_grad_y_small = F.interpolate(rgb_grad_y, size=mask_hw, mode="bilinear", align_corners=False)
    thr_grad_x_small = F.interpolate(thr_grad_x, size=mask_hw, mode="bilinear", align_corners=False)
    thr_grad_y_small = F.interpolate(thr_grad_y, size=mask_hw, mode="bilinear", align_corners=False)

    rgb_grad_cat = torch.cat([rgb_grad_x_small, rgb_grad_y_small], dim=1)  # [B,2,18,46]
    thr_grad_cat = torch.cat([thr_grad_x_small, thr_grad_y_small], dim=1)  # [B,2,18,46]

    # --------------------------------------------------
    # 5) cosine similarity
    #    채널(dim=1) 기준 cosine -> [B,1,18,46]
    # --------------------------------------------------
    dot = (rgb_grad_cat * thr_grad_cat).sum(dim=1, keepdim=True)  # [B,1,H,W]
    rgb_norm = torch.sqrt((rgb_grad_cat ** 2).sum(dim=1, keepdim=True) + eps)
    thr_norm = torch.sqrt((thr_grad_cat ** 2).sum(dim=1, keepdim=True) + eps)

    cos_sim = dot / (rgb_norm * thr_norm + eps)   # [-1, 1] roughly
    cos_sim = cos_sim.clamp(-1.0, 1.0)
    # hard_cut = 0.2
    # cos_mask = torch.where(cos_sim < hard_cut, torch.zeros_like(cos_sim), cos_sim)

    # --------------------------------------------------
    # 6) [0,1] 변환
    #    -1 -> 0, 0 -> 0.5, 1 -> 1
    # --------------------------------------------------
    # cos_mask = (cos_sim + 1.0) * 0.5
    # cos_mask = cos_mask.clamp(0.0, 1.0)

    # 필요하면 더 contrast 주고 싶을 때 gamma < 1.0 (예: 0.7)
    #mask_u8 = _to_uint8_mask(cos_mask, gamma=gamma)
    mask_blue = _to_blue_mask(cos_sim, gamma=gamma)

    # grayscale 저장 (검정~흰색)
    Image.fromarray(mask_blue,mode="RGB").save(
        os.path.join(save_dir, f"{file_prefix}_grad_cosine_mask_.png")
    )

    return 

def save_depth_gradients(depth_map, save_dir, file_prefix, eps=1e-8):
    """
    depth_map: torch.Tensor, shape [B, 1, H, W] 또는 [1, H, W]
    save_dir: 저장 폴더
    file_prefix: 파일명 prefix (예: "0_pred", "0_pred_rgb")
    """

    os.makedirs(save_dir, exist_ok=True)

    if depth_map.ndim == 3:
        depth_map = depth_map.unsqueeze(0)  # [1, 1, H, W] 맞추기
    elif depth_map.ndim == 2:
        depth_map = depth_map.unsqueeze(0).unsqueeze(0)

    depth_map = depth_map.detach()

    # x / y gradient
    grad_x = depth_map[..., 1:] - depth_map[..., :-1]          # [B,1,H,W-1]
    grad_y = depth_map[:, :, 1:, :] - depth_map[:, :, :-1, :]  # [B,1,H-1,W]

    # 원래 해상도로 pad
    grad_x = F.pad(grad_x, (0, 1, 0, 0))  # right pad
    grad_y = F.pad(grad_y, (0, 0, 0, 1))  # bottom pad

    # abs / magnitude
    grad_x_abs = grad_x.abs()
    grad_y_abs = grad_y.abs()
    grad_x_abs = torch.where(grad_x_abs >= 0, grad_x_abs, torch.zeros_like(grad_x_abs))
    grad_y_abs = torch.where(grad_y_abs >= 0, grad_y_abs, torch.zeros_like(grad_y_abs))
    grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + eps)

    def to_uint8_signed(t):
        t = t[0, 0].cpu()
        t_min, t_max = t.min(), t.max()
        if (t_max - t_min) > 0:
            t = (t - t_min) / (t_max - t_min)
        else:
            t = torch.zeros_like(t)
        return (t * 255.0).clamp(0, 255).byte().numpy()

    def to_uint8_abs(t):
        t = t[0, 0].cpu()
        t = t - t.min()
        if t.max() > 0:
            t = t / t.max()
            t = t.pow(0.5)
        return (t * 255.0).clamp(0, 255).byte().numpy()
    
    grad_x_abs = F.interpolate(grad_x_abs, size=(64,160), mode="bilinear", align_corners=False)
    grad_y_abs = F.interpolate(grad_y_abs, size=(64,160), mode="bilinear", align_corners=False)


    Image.fromarray(to_uint8_abs(grad_x_abs)).save(
        os.path.join(save_dir, f"{file_prefix}_grad_x_abs.png")
    )
    Image.fromarray(to_uint8_abs(grad_y_abs)).save(
        os.path.join(save_dir, f"{file_prefix}_grad_y_abs.png")
    )
    
    
def depth_gradient_cosine_similarity_mask(
  
        a: torch.Tensor,
        b: torch.Tensor,
        valid: torch.Tensor = None,
        out_hw=(18, 46),
        eps: float = 1e-8,
        to_01: bool = True,
        save_dir: str = None,
        file_prefix: str = "sample",):

        B, C, H, W = a.shape
        out_hw=(20, 50)
 
        device = a.device

        if valid is None:
            valid = torch.ones((B, 1, H, W), device=device, dtype=torch.bool)
        else:
            if valid.ndim == 3:
                valid = valid.unsqueeze(1)
            valid = valid.to(device=device, dtype=torch.bool)
            
        a_s = F.interpolate(a, size=out_hw, mode="bilinear", align_corners=False)
        b_s = F.interpolate(b, size=out_hw, mode="bilinear", align_corners=False)

        def dx(t): return t[:, :, :, 1:] - t[:, :, :, :-1]
        def dy(t): return t[:, :, 1:, :] - t[:, :, :-1, :]

        a_dx = F.pad(dx(a_s), (0, 1, 0, 0))  
        b_dx = F.pad(dx(b_s), (0, 1, 0, 0))
        a_dy = F.pad(dy(a_s), (0, 0, 0, 1))  
        b_dy = F.pad(dy(b_s), (0, 0, 0, 1))

        ga = torch.cat([a_dx, a_dy], dim=1)  
        gb = torch.cat([b_dx, b_dy], dim=1)
        cos = F.cosine_similarity(ga, gb, dim=1, eps=eps).unsqueeze(1)
        cos = ((cos + 1.0) * 0.5).clamp(0.0, 1.0)
        # t = 0.5
        # s = 30.0
        # cos = torch.sigmoid((cos - t) * s) 
        
        valid_s = F.interpolate(valid.float(), size=out_hw, mode="nearest")
        cos = cos * valid_s
        
        os.makedirs(save_dir, exist_ok=True)

        def to_blue_white_image(mask_01: torch.Tensor):
            """
            mask_01: [1,1,H,W] or [B,1,H,W], 값 범위 [0,1]
            낮은 값 -> 진한 파랑
            높은 값 -> 흰색
            return: uint8 RGB image [H,W,3]
            """
            t = mask_01[0, 0].detach().cpu().clamp(0, 1)

            # low  (유사도 낮음): 진한 파랑
            # high (유사도 높음): 흰색
            low_rgb  = torch.tensor([0.0, 40.0, 180.0])   # dark blue
            high_rgb = torch.tensor([255.0, 255.0, 255.0]) # white

            r = low_rgb[0] * (1.0 - t) + high_rgb[0] * t
            g = low_rgb[1] * (1.0 - t) + high_rgb[1] * t
            b = low_rgb[2] * (1.0 - t) + high_rgb[2] * t

            img = torch.stack([r, g, b], dim=-1)  # [H,W,3]
            return img.clamp(0, 255).byte().numpy()


        blue_img = to_blue_white_image(cos)
        Image.fromarray(blue_img, mode="RGB").save(
            os.path.join(save_dir, f"{file_prefix}_grad_cosine_mask_blue.png")
        )

        return cos

@torch.no_grad()
def infer(model, images, rgbs_warpped_from_t, **kwargs):
    """Inference with flip augmentation"""
    # images.shape = N, C, H, W
    def get_depth_from_prediction(pred):
        if isinstance(pred, torch.Tensor):
            pred = pred  # pass
        elif isinstance(pred, (list, tuple)):
            pred = pred[-1]
        elif isinstance(pred, dict):
            pred = pred['metric_depth'] if 'metric_depth' in pred else pred['out']
        else:
            raise NotImplementedError(f"Unknown output type {type(pred)}")
        return pred

    pred1,pred2= model( rgbs_warpped_from_t.clone(),images, **kwargs)
    pred1 = get_depth_from_prediction(pred1)
    pred2 = get_depth_from_prediction(pred2)
    #pred1_rgb = get_depth_from_prediction(pred1_rgb)

    # pred2, pred2_rgb = model(torch.flip(images.clone(), [3]), torch.flip(rgbs_warpped_from_t.clone(), [3]), **kwargs)
    # pred2 = get_depth_from_prediction(pred2)
    # pred2 = torch.flip(pred2, [3])
    # pred2_rgb = get_depth_from_prediction(pred2_rgb)
    # pred2_rgb = torch.flip(pred2_rgb, [3])
    # mean_pred = 0.5 * (pred1 + pred2)
    # mean_pred_rgb = 0.5 * (pred1_rgb + pred2_rgb)

    mean_pred = pred1
   # mean_pred_rgb = pred1_rgb

    return pred1,pred2

def backproject(depth: torch.Tensor, invK: torch.Tensor):

        B, _, H, W = depth.shape
        device, dtype = depth.device, depth.dtype

        y, x = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij")
        x = x.reshape(1, -1).repeat(B, 1)  # (B,N)
        y = y.reshape(1, -1).repeat(B, 1)
        ones = torch.ones_like(x)

        pix = torch.stack([x, y, ones], dim=1)  # (B,3,N)
        cam = invK @ pix                        # (B,3,N)
        cam = cam * depth.reshape(B, 1, -1)     # scale by depth
        return cam

def project(points: torch.Tensor, K: torch.Tensor, T: torch.Tensor, H: int, W: int, align_corners=True):
    
        B, _, N = points.shape
        device, dtype = points.device, points.dtype

        ones = torch.ones((B, 1, N), device=device, dtype=dtype)
        pts_h = torch.cat([points, ones], dim=1)        # (B,4,N)
        pts_s = (T @ pts_h)[:, :3, :]                   # (B,3,N)

        X = pts_s[:, 0, :]
        Y = pts_s[:, 1, :]
        Z = pts_s[:, 2, :].clamp(min=1e-6)

        u = (K[:, 0, 0].unsqueeze(-1) * (X / Z) + K[:, 0, 2].unsqueeze(-1))
        v = (K[:, 1, 1].unsqueeze(-1) * (Y / Z) + K[:, 1, 2].unsqueeze(-1))

        if align_corners:
            u_norm = 2.0 * (u / (W - 1)) - 1.0
            v_norm = 2.0 * (v / (H - 1)) - 1.0
        else:
            u_norm = 2.0 * ((u + 0.5) / W) - 1.0
            v_norm = 2.0 * ((v + 0.5) / H) - 1.0

        grid = torch.stack([u_norm, v_norm], dim=-1)   # (B,N,2)
        grid = grid.view(B, H, W, 2)
        return grid

  
def warp_rgb_depth_to_thermal_backward(
      
        depth_rgb: torch.Tensor,     # (B,1,Hr,Wr)  source 값(샘플링할 것)
        depth_thr: torch.Tensor,     # (B,1,Ht,Wt)  target depth (필수)
        K_rgb: torch.Tensor,         # (B,3,3)
        K_thr: torch.Tensor,         # (B,3,3)
        T_thr2rgb: torch.Tensor,     # (B,4,4) thermal -> rgb
        padding_mode="zeros",
        align_corners=True,):
   
        B, _, Ht, Wt = depth_thr.shape
        invK_thr = torch.inverse(K_thr)

        cam_points_thr = backproject(depth_thr, invK_thr)  # (B,3,Ht*Wt)

        grid_rgb = project(cam_points_thr, K_rgb, T_thr2rgb, Ht, Wt, align_corners=align_corners)

        depth_rgb_on_thr = F.grid_sample(
            depth_rgb, grid_rgb,
            mode="bilinear",
            padding_mode=padding_mode,
            align_corners=align_corners)
        mask = (grid_rgb[..., 0] >= -1) & (grid_rgb[..., 0] <= 1) & \
               (grid_rgb[..., 1] >= -1) & (grid_rgb[..., 1] <= 1)
        mask = mask.unsqueeze(1)
        return depth_rgb_on_thr,mask

def save_overlay_mask_on_rgb(rgb_img_tensor, mask_tensor, save_path, alpha=0.45):
    """
    rgb_img_tensor: [B,3,H,W], torch.Tensor
        값 범위가 [0,1]이라고 가정
    mask_tensor: [B,1,h,w], torch.Tensor
        값 범위 [0,1]
    save_path: 저장 경로
    alpha: 마스크 강도
    """

    # 1) 첫 번째 샘플만 사용
    rgb = rgb_img_tensor[0:1]   # [1,3,H,W]
    mask = mask_tensor[0:1]     # [1,1,h,w]

    _, _, H, W = rgb.shape

    # 2) mask를 원본 이미지 크기로 업샘플
    mask_up = F.interpolate(mask, size=(H, W), mode="bilinear", align_corners=False)
    mask_up = mask_up.clamp(0, 1)  # [1,1,H,W]

    # 3) RGB 이미지 uint8 변환
    rgb_vis = rgb[0].detach().cpu().clamp(0, 1)           # [3,H,W]
    rgb_vis = (rgb_vis.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)  # [H,W,3]

    # 4) 마스크를 컬러맵으로 변환
    #    낮은 값: 진한 파랑, 높은 값: 흰색
    t = mask_up[0, 0].detach().cpu().numpy()  # [H,W], 0~1

    low_rgb  = np.array([0.0, 40.0, 180.0], dtype=np.float32)    # dark blue
    high_rgb = np.array([255.0, 255.0, 255.0], dtype=np.float32) # white

    mask_color = low_rgb[None, None, :] * (1.0 - t[..., None]) + high_rgb[None, None, :] * t[..., None]
    mask_color = np.clip(mask_color, 0, 255).astype(np.uint8)  # [H,W,3]

    # 5) alpha blending
    rgb_f = rgb_vis.astype(np.float32)
    mask_f = mask_color.astype(np.float32)

    overlay = (1.0 - alpha) * rgb_f + alpha * mask_f
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # 6) 저장
    Image.fromarray(overlay).save(save_path)

@torch.no_grad()
def evaluate(model, test_loader, config, round_vals=True, round_precision=5):
    model.eval()
    metrics = RunningAverageDict()
    metrics_rgb = RunningAverageDict()
    weighted_metrics = RunningAverageDict()
    weighted_metrics_rgb = RunningAverageDict()
    for i, sample in tqdm(enumerate(test_loader), total=len(test_loader)):
        if 'has_valid_depth' in sample:
            if not sample['has_valid_depth']:
                continue
        # Thermal images
      
        thermal_intrinsics = sample['intrinsics'].cuda() if 'intrinsics' in sample else sample['proj_matrix'].cuda()
        rgb_intrinsics = sample['rgb_intrinsics'].cuda() if 'rgb_intrinsics' in sample else sample['rgb_proj_matrix'].cuda()
        pose_t2rgb = sample['pose_t2rgb'].cuda()
        
        image, depth = sample['image'], sample['depth']
        image, depth = image.cuda(), depth.cuda()
        b, c, h, w = image.size()
        depth = depth.squeeze().unsqueeze(0).unsqueeze(0)
        focal = sample.get('focal', torch.Tensor(
            [715.0873]).cuda())  # This magic number (focal) is only used for evaluating BTS model
        # RGB images
        image_rgb, depth_rgb = sample['rgb_image'], sample['rgb_depth']
        image_rgb, depth_rgb = image_rgb.cuda(), depth_rgb.cuda()
        


        pred_rgb,pred = infer(model, image, image_rgb, dataset=sample['dataset'][0]) # focal=focal
        rgb2thermal,mask_depth = warp_rgb_depth_to_thermal_backward(pred_rgb, pred ,rgb_intrinsics, thermal_intrinsics, pose_t2rgb )
        feat_mask = depth_gradient_cosine_similarity_mask(rgb2thermal , pred ,mask_depth,(18, 46),1e-8,True,"/SSD1/dayeon/mask2/day/2",f"{i}_mask.png")
        rgb2thermal_img,_ = warp_rgb_depth_to_thermal_backward(image_rgb, pred ,rgb_intrinsics, thermal_intrinsics, pose_t2rgb )

        # Save image, depth, pred for visualization
        if "save_images" in config and config.save_images:
            import os
            # print("Saving images ...")
            from PIL import Image
            import torchvision.transforms as transforms
            from zoedepth.utils.misc import colorize

            os.makedirs(config.save_images, exist_ok=True)
        
            # save_feature_gradients(
            #     feat=feat_rgb[-1][0],
            #     save_dir=config.save_images,
            #     file_prefix=f"{i}_rgb",
            #     use_abs=True,              # edge 강도 강조
            #     vis_mode="percentile",     # outlier 덜 민감
            #     pmin=1, pmax=99,
            #     save_components=True)

            # save_feature_gradients(
            #     feat=feat_thr[-1][0],
            #     save_dir=config.save_images,
            #     file_prefix=f"{i}_thr",
            #     use_abs=True,
            #     vis_mode="percentile",
            #     pmin=1, pmax=99,
            #     save_components=True)
            # def save_image(img, path):
          #  rgb_u8 = to_uint8_img(image_rgb.squeeze())          # [H,W,3] uint8
         #   rgb_edge = canny_edge_from_uint8(rgb_u8, 50, 150)
          #  Image.fromarray(rgb_edge).save(os.path.join(config.save_images, f"{i}_edge_img_rgb.png"))
         #   thr_u8 = to_uint8_img(image.squeeze())              # could be [H,W] or [H,W,3]
         #   thr_edge = canny_edge_from_uint8(thr_u8, 50, 150)
        #    Image.fromarray(thr_edge).save(os.path.join(config.save_images, f"{i}_edge_img_thr.png"))
          #  d = colorize(depth.squeeze().cpu().numpy(), config.min_depth_eval, config.max_depth_eval, cmap='Spectral_r')
            p = colorize(pred.squeeze().cpu().numpy(), config.min_depth_eval, config.max_depth_eval, cmap='Spectral_r')
            im = transforms.ToPILImage()(image.squeeze().cpu())
            im.save(os.path.join(config.save_images, f"{i}_img_thr.png"))
           # Image.fromarray(d).save(os.path.join(config.save_images, f"{i}_depth_thr.png"))
            Image.fromarray(p).save(os.path.join(config.save_images, f"{i}_pred_thr.png"))

            im_rgb = transforms.ToPILImage()(rgb2thermal_img.squeeze().cpu())
            im_rgb.save(os.path.join(config.save_images, f"{i}_img_rgb.png"))
            d_rgb = colorize(depth_rgb.squeeze().cpu().numpy(), config.min_depth_eval, config.max_depth_eval, cmap='Spectral_r')
            p_rgb = colorize(rgb2thermal.squeeze().cpu().numpy(), config.min_depth_eval, config.max_depth_eval, cmap='Spectral_r')
          #  Image.fromarray(d_rgb).save(os.path.join(config.save_images, f"{i}_depth_rgb.png"))
            Image.fromarray(p_rgb).save(os.path.join(config.save_images, f"{i}_pred_rgb.png"))
            save_overlay_mask_on_rgb(
                rgb_img_tensor=rgb2thermal_img,
                mask_tensor=feat_mask,
                save_path=os.path.join(config.save_images, f"{i}_img_rgb_featmask_overlay.png"),
                alpha=0.45,)
            
            # save_depth_gradients(pred, config.save_images, f"{i}_pred")
            # save_depth_gradients(pred_rgb, config.save_images, f"{i}_pred_rgb")
            # save_depth_gradients_and_cosine_mask(
            #     depth_map_rgb=pred_rgb,
            #     depth_map_thr=pred,
            #     save_dir=config.save_images,
            #     file_prefix=f"{i}",
            #     grad_vis_hw=(64, 160),
            #     mask_hw=(20, 38),
            #     gamma=1.0,
            #         )
            # pred_rgb_edge = pred_depth_edge_sobel(pred_rgb.squeeze(), ksize=3, thr=0.15)
            # Image.fromarray(pred_rgb_edge).save(os.path.join(config.save_images, f"{i}_edge_pred_rgb.png"))

            # pred_thr_edge = pred_depth_edge_sobel(pred.squeeze(), ksize=3, thr=0.15)
            # Image.fromarray(pred_thr_edge).save(os.path.join(config.save_images, f"{i}_edge_pred_thr.png"))

        # print(depth.shape, pred.shape)
      #  metrics.update(compute_metrics(depth, pred, config=config))
        # weighted_metrics.update(compute_metrics_weighted(depth, pred, config=config))

        ### Update the thermal metrics
        metrics_result = compute_metrics(depth_rgb, pred_rgb, config=config)
        if np.isnan(metrics_result['abs_rel'])  or np.isnan(metrics_result['a1']): # or np.isnan(metrics_result['silog'])
            print("============= Warning, the metrics contains Nan! ===================")
            print(sample['image_path'])
            print(metrics_result)
            print("Predicted depth contains Nan: ", torch.isnan(pred).any())
        else:
            metrics.update(metrics_result)

        # weighted_metrics_result = compute_metrics_weighted(depth, pred, config=config)
        # if np.isnan(weighted_metrics_result['abs_rel']) or np.isnan(weighted_metrics_result['a1']): # or np.isnan(weighted_metrics_result['silog'])
        #     print("============= Warning, the weighted metrics contains Nan! ===================")
        #     print(sample['image_path'])
        #     print(weighted_metrics_result)
        #     print("Predicted depth contains Nan: ", torch.isnan(pred).any())
        # else:
        #     weighted_metrics.update(weighted_metrics_result)

       # metrics_rgb.update(compute_metrics(depth_rgb, pred_rgb, config=config))
        # weighted_metrics_rgb.update(compute_metrics_weighted(depth_rgb, pred_rgb, config=config))

        ### Update the RGB metrics
        # metrics_result_rgb = compute_metrics(depth_rgb, pred_rgb, config=config)
        # if np.isnan(metrics_result_rgb['abs_rel']) or np.isnan(metrics_result_rgb['a1']): # np.isnan(metrics_result['silog'])
        #     print("============= Warning, the metrics contains Nan! ===================")
        #     print(sample['image_path'])
        #     print(metrics_result_rgb)
        #     print("Predicted rgb depth contains Nan: ", torch.isnan(pred_rgb).any())
        # else:
        #     metrics_rgb.update(metrics_result_rgb)

        # weighted_metrics_result_rgb = compute_metrics_weighted(depth_rgb, pred_rgb, config=config)
        # if np.isnan(weighted_metrics_result_rgb['abs_rel']) or np.isnan(weighted_metrics_result_rgb['a1']):
        #     print("============= Warning, the weighted metrics contains Nan! ===================")
        #     print(sample['image_path'])
        #     print(weighted_metrics_result_rgb)
        #     print("Predicted rgb depth contains Nan: ", torch.isnan(pred_rgb).any())
        # else:
        #     weighted_metrics_rgb.update(weighted_metrics_result_rgb)

    if round_vals:
        def r(m): return round(m, round_precision)
    else:
        def r(m): return m
    metrics = {k: r(v) for k, v in metrics.get_value().items()}
  #  metrics_rgb = {k: r(v) for k, v in metrics_rgb.get_value().items()}
  #  weighted_metrics = {k: r(v) for k, v in weighted_metrics.get_value().items()}
   # weighted_metrics_rgb = {k: r(v) for k, v in weighted_metrics_rgb.get_value().items()}
    return metrics  #, metrics_rgb, weighted_metrics, weighted_metrics_rgb

def main(config, mode='test'):
    model = build_model(config)
    if config.dataloader_type == 0:
        test_loader = DepthDataLoader(config, 'online_eval').data
    elif config.dataloader_type == 1:
        test_loader = ThermalDepthDataLoader(config, mode, modality=config.modality).data
    elif config.dataloader_type == 2:
        test_loader = RGBTDepthDataLoader(config, mode, modality=config.modality).data
    else:
        raise ValueError("Invalid dataloader_type")

    model = model.cuda()
    metrics = evaluate(model, test_loader, config)

    print(f"{colors.fg.green}")
    print(metrics)
    print(" | ".join([f"{metric}" for metric, value in metrics.items()]))
    print(" | ".join([f"{value:.5f}" for metric, value in metrics.items()]))
    print(f"{colors.reset}")
    metrics['#params'] = f"{round(count_parameters(model, include_all=True)/1e6, 2)}M"

    # print(f"{colors.fg.blue}")
    # print(metrics_rgb)
    # print(" | ".join([f"{metric}" for metric, value in metrics_rgb.items()]))
    # print(" | ".join([f"{value:.3f}" for metric, value in metrics_rgb.items()]))
    # print(f"{colors.reset}")
    # metrics_rgb['#params'] = f"{round(count_parameters(model, include_all=True)/1e6, 2)}M"

    # print(f"{colors.fg.yellow}")
    # print(metrics_weighted)
    # print(" | ".join([f"{metric}" for metric, value in metrics_weighted.items()]))
    # print(" | ".join([f"{value:.3f}" for metric, value in metrics_weighted.items()]))
    # print(f"{colors.reset}")
    # metrics_weighted['#params'] = f"{round(count_parameters(model, include_all=True)/1e6, 2)}M"


    # print(f"{colors.fg.yellow}")
    # print(metrics_rgb_weighted)
    # print(" | ".join([f"{metric}" for metric, value in metrics_rgb_weighted.items()]))
    # print(" | ".join([f"{value:.3f}" for metric, value in metrics_rgb_weighted.items()]))
    # print(f"{colors.reset}")
    # metrics_rgb_weighted['#params'] = f"{round(count_parameters(model, include_all=True)/1e6, 2)}M"


    ### Write the metrics in a txt file.
    if "save_images" in config and config.save_images:
        result_savepath = os.path.join(config.save_images, "evaluation_results.txt")
    else:
        result_savepath = "evaluation_results.txt"

    metrics_str = json.dumps(metrics)
    # metrics_weighted_str = json.dumps(metrics_weighted)
    # metrics_rgb_str = json.dumps(metrics_rgb)
    # metrics_rgb_weighted_str = json.dumps(metrics_rgb_weighted)
    with open(result_savepath, 'a') as file:
        file.write('metrics: \n')
        file.write(metrics_str + '\n')
        file.write('metrics_weighted: \n')
       # file.write(metrics_weighted_str + '\n')
        file.write('metrics_rgb: \n')
       # file.write(metrics_rgb_str + '\n')
        file.write('metrics_rgb_weighted: \n')
        #file.write(metrics_rgb_weighted_str + '\n')

    return metrics  #, metrics_rgb


def eval_model(model_name, pretrained_resource, dataset='nyu', mode='test', **kwargs):

    # Load default pretrained resource defined in config if not set
    overwrite = {**kwargs, "pretrained_resource": pretrained_resource} if pretrained_resource else kwargs
    config = get_config(model_name, "eval", dataset, **overwrite)
    # config = change_dataset(config, dataset)  # change the dataset
    pprint(config)
    print(f"Evaluating {model_name} on {dataset}, mode {mode}...")
    metrics = main(config, mode=mode)
    return metrics  #, metrics_rgb


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", type=str,
                        required=True, help="Name of the model to evaluate")
    parser.add_argument("-p", "--pretrained_resource", type=str,
                        required=False, default="", help="Pretrained resource to use for fetching weights. If not set, default resource from model config is used,  Refer models.model_io.load_state_from_resource for more details.")
    parser.add_argument("-d", "--dataset", type=str, required=False,
                        default='nyu', help="Dataset to evaluate on")
    parser.add_argument("--testmode", type=str, required=True,
                        default='test')

    args, unknown_args = parser.parse_known_args()
    overwrite_kwargs = parse_unknown(unknown_args)

    if "ALL_INDOOR" in args.dataset:
        datasets = ALL_INDOOR
    elif "ALL_OUTDOOR" in args.dataset:
        datasets = ALL_OUTDOOR
    elif "ALL" in args.dataset:
        datasets = ALL_EVAL_DATASETS
    elif "," in args.dataset:
        datasets = args.dataset.split(",")
    else:
        datasets = [args.dataset]
    
    for dataset in datasets:
        eval_model(args.model, pretrained_resource=args.pretrained_resource,
                    dataset=dataset, mode=args.testmode, **overwrite_kwargs)