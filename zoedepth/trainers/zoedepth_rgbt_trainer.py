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

import torch
import torch.cuda.amp as amp
import torch.nn as nn

import torch.nn.functional as F
from torch.nn.functional import grid_sample

from zoedepth.trainers.loss import GradL1Loss, SILogLoss, L1Loss, L1Loss_window, get_disparity_smooth_loss, Nll_loss
from zoedepth.utils.config import DATASETS_CONFIG
from zoedepth.utils.misc import compute_metrics
from zoedepth.data.preprocess import get_black_border
from zoedepth.utils.depth_utils import util_add_row,colored_depthmap, remap_pixel_coordinates, generate_depth_map_with_occlusion

from .base_trainer import BaseTrainer
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt

class Trainer(BaseTrainer):
    def __init__(self, config, model, train_loader, test_loader=None, device=None):
        super().__init__(config, model, train_loader,
                         test_loader=test_loader, device=device)
        self.device = device
        self.silog_loss = SILogLoss()
        self.grad_loss = GradL1Loss()
        self.l1_loss = L1Loss()
        self.l1_loss_window = L1Loss_window()
        self.nll_loss = Nll_loss()
        self.scaler = amp.GradScaler(enabled=self.config.use_amp)
        self.global_step = 0
        
    def get_gradient_loss(self, disp, img):

        grad_disp_x = torch.abs(disp[:, :, :, :-1] - disp[:, :, :, 1:])
        grad_disp_y = torch.abs(disp[:, :, :-1, :] - disp[:, :, 1:, :])

        grad_img_x = torch.mean(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]), 1, keepdim=True)
        grad_img_y = torch.mean(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]), 1, keepdim=True)
        
        m_x1 = grad_disp_x.mean(dim=(2,3), keepdim=True).detach()
        m_y1 = grad_disp_y.mean(dim=(2,3), keepdim=True).detach()
        m_x2 = grad_img_x.mean(dim=(2,3), keepdim=True).detach()
        m_y2 = grad_img_y.mean(dim=(2,3), keepdim=True).detach()
        eps=1e-8
        grad_disp_x = grad_disp_x / (m_x1 + eps)
        grad_disp_y = grad_disp_y / (m_y1 + eps)
        grad_img_x = grad_img_x / (m_x2 + eps)
        grad_img_y = grad_img_y / (m_y2 + eps)

        loss = (grad_disp_x - grad_img_x).abs().mean() + (grad_disp_y - grad_img_y).abs().mean()

        return loss

    def get_mask_gradient_loss(self, disp, img, valid=None, eps=1e-8):

        grad_disp_x = (disp[:, :, :, :-1] - disp[:, :, :, 1:]).abs()   
        grad_disp_y = (disp[:, :, :-1, :] - disp[:, :, 1:, :]).abs()   

        grad_img_x  = (img[:, :, :, :-1]  - img[:, :, :, 1:]).abs()   
        grad_img_y  = (img[:, :, :-1, :]  - img[:, :, 1:, :]).abs()    

        mask_x = valid[:, :, :, :-1] & valid[:, :, :, 1:]
        mask_y = valid[:, :, :-1, :] & valid[:, :, 1:, :]

        def masked_mean(x, m):
            x = x * m.float()
            denom = m.float().sum(dim=(2,3), keepdim=True).clamp_min(1.0)
            return x.sum(dim=(2,3), keepdim=True) / denom

        m_x1 = masked_mean(grad_disp_x, mask_x).detach()
        m_y1 = masked_mean(grad_disp_y, mask_y).detach()
        m_x2 = masked_mean(grad_img_x,  mask_x).detach()
        m_y2 = masked_mean(grad_img_y,  mask_y).detach()

        grad_disp_x = grad_disp_x / (m_x1 + eps)
        grad_disp_y = grad_disp_y / (m_y1 + eps)
        grad_img_x  = grad_img_x  / (m_x2 + eps)
        grad_img_y  = grad_img_y  / (m_y2 + eps)

        loss_x = masked_mean((grad_disp_x - grad_img_x).abs(), mask_x)
        loss_y = masked_mean((grad_disp_y - grad_img_y).abs(), mask_y)

        return (loss_x + loss_y).mean()
    
    def depth_gradient_cosine_similarity_mask(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        valid: torch.Tensor = None,
        out_hw=(18, 46),
        eps: float = 1e-8,
        to_01: bool = True):

        B, C, H, W = a.shape
        out_hw=(18, 46)
 
        device = a.device

        if valid is None:
            valid = torch.ones((B, 1, H, W), device=device, dtype=torch.bool)
        else:
            if valid.ndim == 3:
                valid = valid.unsqueeze(1)
            valid = valid.to(device=device)
            if valid.dtype != torch.bool:
                 valid = valid > 0
            
        a_s = F.interpolate(a, size=out_hw, mode="bilinear", align_corners=False)
        b_s = F.interpolate(b, size=out_hw, mode="bilinear", align_corners=False)

        def dx(t): return t[:, :, :, 1:] - t[:, :, :, :-1]
        def dy(t): return t[:, :, 1:, :] - t[:, :, :-1, :]

        a_dx = F.pad(dx(a_s), (0, 1, 0, 0))  # -> [B,C,h,w]
        b_dx = F.pad(dx(b_s), (0, 1, 0, 0))
        a_dy = F.pad(dy(a_s), (0, 0, 0, 1))  # -> [B,C,h,w]
        b_dy = F.pad(dy(b_s), (0, 0, 0, 1))

        ga = torch.cat([a_dx, a_dy], dim=1)  # [B,2C,h,w]
        gb = torch.cat([b_dx, b_dy], dim=1)
        cos = F.cosine_similarity(ga, gb, dim=1, eps=eps).unsqueeze(1)
        cos = ((cos + 1.0) * 0.5).clamp(0.0, 1.0)
        
        t = 0.5
        s = 30.0
        cos = torch.sigmoid((cos - t) * s) 
        
        valid_s = F.interpolate(valid.float(), size=out_hw, mode="nearest")
       
        cos = cos * valid_s
    
        return cos


    def grad_cosine_map_same_shape(
            self,
        feat1: torch.Tensor,
        feat2: torch.Tensor,
        eps: float = 1e-8,  # "replicate" | "constant"
        pad_value: float = 0.0  ):

        B, _,_= feat1.shape
        feat1 = feat1.view(B, 1024, 18, 46)

        g1x = feat1[..., 1:] - feat1[..., :-1]              # (B,C,H,W-1)
        g2x = feat2[..., 1:] - feat2[..., :-1]

        g1y = feat1[:, :, 1:, :] - feat1[:, :, :-1, :]      # (B,C,H-1,W)
        g2y = feat2[:, :, 1:, :] - feat2[:, :, :-1, :]

        cos_x = F.cosine_similarity(g1x, g2x, dim=1, eps=eps)  # (B,H,W-1)
        cos_y = F.cosine_similarity(g1y, g2y, dim=1, eps=eps)  # (B,H-1,W)
        cos_x_pad = F.pad(cos_x, (0, 1, 0, 0), mode="constant", value=pad_value)
        cos_y_pad = F.pad(cos_y, (0, 0, 0, 1), mode="constant", value=pad_value)
        cos_map = 0.5 * (cos_x_pad + cos_y_pad)
        return cos_map, cos_x_pad, cos_y_pad
    


    def cos_loss(self, stu_feat, tea_feat, mask, weight=None, eps=1e-8, clamp_weight_min=0.0):

        B, _,_= stu_feat.shape
        stu_feat = stu_feat.view(B, 1024, 18, 46)
        B,C,H,W = stu_feat.shape

        x = stu_feat.permute(0, 2, 3, 1).reshape(B, H * W, C)
        y = tea_feat.permute(0, 2, 3, 1).reshape(B, H * W, C)
        cos_sim = F.cosine_similarity(x, y, dim=-1, eps=eps)
        per_patch = 1.0 - cos_sim

        if mask.dim() == 4:  
            m = mask[:, 0]
        elif mask.dim() == 3:  
            m = mask
        else:
            raise ValueError(f"mask dim must be 3 or 4, got {mask.dim()}")
        m = m.reshape(B, H * W).float()

        if weight is not None:
            if weight.dim() == 4:  
                w = weight[:, 0]
            elif weight.dim() == 3:  
                w = weight
            else:
                raise ValueError(f"weight dim must be 3 or 4, got {weight.dim()}")

            w = w.reshape(B, H * W).float()

            mw = m * w
            denom = mw.sum().clamp_min(1.0)
            return (per_patch * mw).sum() / denom

        denom = m.sum().clamp_min(1.0)
        return (per_patch * m).sum() / denom
    

    def grad_cosine_similarity_masked(
        self,
        feat_s: torch.Tensor,   # (B,C,H,W)
        feat_t: torch.Tensor,   # (B,C,H,W)
        mask: torch.Tensor,     # (B,1,H,W) or (B,H,W) or (B,H,W) bool/0-1
        eps: float = 1e-8):

        B, _,_= feat_s.shape
        feat_s = feat_s.view(B, 1024, 18, 46)

        if mask.ndim == 4:
            mask_hw = mask[:, 0]
        elif mask.ndim == 3:
            mask_hw = mask
        else:
            raise ValueError(f"mask dim must be 3 or 4, got {mask.ndim}")
        mask_hw = mask_hw > 0 

        gsx = feat_s[..., 1:] - feat_s[..., :-1]
        gtx = feat_t[..., 1:] - feat_t[..., :-1]
        gsy = feat_s[:, :, 1:, :] - feat_s[:, :, :-1, :]
        gty = feat_t[:, :, 1:, :] - feat_t[:, :, :-1, :]

        cos_x = F.cosine_similarity(gsx, gtx, dim=1, eps=eps)
        cos_y = F.cosine_similarity(gsy, gty, dim=1, eps=eps)

        cos_x = F.pad(cos_x, (0, 1, 0, 0), mode="constant", value=0.0)  # (B,H,W)
        cos_y = F.pad(cos_y, (0, 0, 0, 1), mode="constant", value=0.0)  # (B,H,W)

        sim_map = 0.5 * (cos_x + cos_y)  # (B,H,W), in [-1,1]

        valid = mask_hw & torch.isfinite(sim_map)
        valid_f = valid.float()

        denom = valid_f.sum().clamp_min(1.0)   
        sim_mean = (sim_map * valid_f).sum() / denom

        loss = 1.0 - sim_mean  
        return loss

    def grad_cosine_similarity_masked_with_conf_pad(self, feat_s, feat_t, mask, conf, eps=1e-8):

        B, _,_= feat_s.shape
        feat_s = feat_s.view(B, 1024, 18, 46)
        B, C, H, W = feat_s.shape

        if mask.ndim == 4:   # (B,1,H,W)
            mask_hw = mask[:, 0]
        elif mask.ndim == 3: # (B,H,W)
            mask_hw = mask
        mask_hw = (mask_hw > 0)

        if conf.ndim == 4:
            conf_hw = conf[:, 0]
        elif conf.ndim == 3:
            conf_hw = conf
        conf_hw = conf_hw.float().clamp(0.0, 1.0)

        gsx = feat_s[..., 1:] - feat_s[..., :-1]         
        gtx = feat_t[..., 1:] - feat_t[..., :-1]
        gsy = feat_s[:, :, 1:, :] - feat_s[:, :, :-1, :]  
        gty = feat_t[:, :, 1:, :] - feat_t[:, :, :-1, :]

        cos_x = F.cosine_similarity(gsx, gtx, dim=1, eps=eps)  
        cos_y = F.cosine_similarity(gsy, gty, dim=1, eps=eps)  

        mask_x = mask_hw[:, :, 1:] & mask_hw[:, :, :-1]   
        finite_x = torch.isfinite(cos_x)                      
        valid_x = mask_x & finite_x 
        w_x = torch.minimum(conf_hw[:, :, 1:], conf_hw[:, :, :-1])  # (B,H,W-1)
        w_x = w_x * valid_x.float() 
        cos_x = cos_x * valid_x.float()
        cos_x = F.pad(cos_x, (0, 1, 0, 0), value=0.0)                # (B,H,W)
        w_x   = F.pad(w_x,   (0, 1, 0, 0), value=0.0)   

        mask_y = mask_hw[:, 1:, :] & mask_hw[:, :-1, :]   
        finite_y = torch.isfinite(cos_y)                        # (B,H-1,W)
        valid_y = mask_y & finite_y
        w_y = torch.minimum(conf_hw[:, 1:, :], conf_hw[:, :-1, :])   # (B,H-1,W)
        w_y = w_y * valid_y.float()
        cos_y = cos_y * valid_y.float()
        
        cos_y = F.pad(cos_y, (0, 0, 0, 1), value=0.0)           # (B,H,W)
        w_y   = F.pad(w_y,   (0, 0, 0, 1), value=0.0)  

        sim_map = 0.5 * (cos_x + cos_y)                 
        w_map   = 0.5 * (w_x   + w_y)                   
        denom = w_map.sum().clamp_min(1.0)
        sim_mean = (sim_map * w_map).sum() / denom

        loss = 1.0 - sim_mean
        return loss

    def depth_cosine_map(
        self,
        d1: torch.Tensor,
        d2: torch.Tensor,
        valid: torch.Tensor = None,
        eps: float = 1e-8
        ) -> torch.Tensor:
  
        B, _, H, W = d1.shape
        device = d1.device
        
        out_hw=(18,46)

        if valid.ndim == 3: 
            valid = valid.unsqueeze(1)
  
        valid = valid.to(device=device)
        if valid.dtype != torch.bool:
            valid = valid > 0
            
        d1 = F.interpolate(d1, size=out_hw, mode="bilinear", align_corners=False)
        d2 = F.interpolate(d2, size=out_hw, mode="bilinear", align_corners=False)
        vs  = F.interpolate(valid.float(), size=out_hw, mode="nearest")

        cos = F.cosine_similarity(d1, d2, dim=1, eps=eps).unsqueeze(1)
        w = ((cos + 1.0) * 0.5).clamp(0.0, 1.0)
        w = w * vs

        return w


    def train_on_batch(self, batch, train_step):
        """
        Expects a batch of images and depth as input
        batch["image"].shape : batch_size, c, h, w; thermal image
        batch["depth"].shape : batch_size, 1, h, w; thermal depth
        batch["rgb_image"].shape : batch_size, c, h, w; rgb image
        batch["depth_image"].shape : batch_size, 1, h, w; thermal image
        batch["tpix_in_rgb"].shape : batch_size, 2, h, w; the coordinates of thermal pixels in rgb image
        """

        images, depths_gt = batch['image'].to(self.device), batch['depth'].to(self.device) # thermal image and its depth
        dataset = batch['dataset'][0]

        images_rgb, depths_gt_rgb = batch['rgb_image'].to(self.device), batch['rgb_depth'].to(self.device) # rgb image

        b, c, h, w = images_rgb.size() # The images sizes are not resized yet.
        mask = batch["mask"].to(self.device).to(torch.bool)
        mask_rgb = batch["rgb_mask"].to(self.device).to(torch.bool)
        losses = {}


        model_return_probs = False

        if self.config.w_rgbt_kld > 0:
            model_return_probs = True

        bcompute_nll_loss = self.config.w_rgbt_nll > 0

        with ((amp.autocast(enabled=self.config.use_amp))):
            
            thermal_intrinsics = batch['intrinsics'].to(self.device) if 'intrinsics' in batch else batch[
                    'proj_matrix'].to(self.device)
            rgb_intrinsics = batch['rgb_intrinsics'].to(self.device) if 'rgb_intrinsics' in batch else batch[
                    'rgb_proj_matrix'].to(self.device)
            pose_t2rgb = batch['pose_t2rgb'].to(self.device)
           
            
            output, output_thr, rgb2thr,valid,dino_features, dino_feat_thr = self.model(images_rgb, images, return_probs=model_return_probs, nll_loss=bcompute_nll_loss, intrinsics_x=thermal_intrinsics, intrinsics_y=rgb_intrinsics, extrinsincs_x2y=pose_t2rgb)

            pred_depths = output['metric_depth'] # (B, 1, H, W)
            pred_depths_thr = output_thr['metric_depth']
        
            # for i in range(4):
            #     thr = dino_feat_thr[i][0]
            #     mask2 = dino_feat_thr[i][1]
            #     rgb = dino_features[i][0]
            #     rgb = rgb.transpose(1,2).contiguous()
            #     rgb = rgb.view(1, 1024, 18, 46)
            #     patch_cos_map, channel_cos,_ = self.cosine_patchwise_and_channelwise(rgb,thr,mask2)
            #     self.save_similarity_map_blue(patch_cos_map,mask2,i,self.global_step)
            #     print(i)
            #     print(torch.mean(patch_cos_map))
            #     print(torch.mean(channel_cos))
            


        #     pred = output_thr['metric_depth']

            import os
        #     from PIL import Image
        #     import torchvision.transforms as transforms
        #     from zoedepth.utils.misc import colorize

        #     step = self.global_step
        #     i = f"{step:08d}"
        #     save_dir = "/SSD2/dayeon/visualization"
        #     rgb2thr = rgb2thr.detach().squeeze().cpu().numpy()
       
      
        #     depth_np_masked = rgb2thr.copy()
            
     

        #     os.makedirs(save_dir, exist_ok=True)
        #     # def save_image(img, path):
        #     d = colorize(depths_gt.squeeze().cpu().numpy(), DATASETS_CONFIG[dataset]['min_depth'],DATASETS_CONFIG[dataset]['max_depth'], cmap='Spectral_r')
        #     prgb = colorize(pred_depths.squeeze().detach().cpu().numpy(), DATASETS_CONFIG[dataset]['min_depth'], DATASETS_CONFIG[dataset]['max_depth'], cmap='Spectral_r')
        #     pthr = colorize(pred.squeeze().detach().cpu().numpy(), DATASETS_CONFIG[dataset]['min_depth'], DATASETS_CONFIG[dataset]['max_depth'], cmap='Spectral_r')
        #  #   pr = colorize(pred_rgb.squeeze().cpu().numpy(), DATASETS_CONFIG[dataset]['min_depth'], DATASETS_CONFIG[dataset]['max_depth'], cmap='Spectral_r')
        #     w = colorize(depth_np_masked.squeeze(), DATASETS_CONFIG[dataset]['min_depth'], DATASETS_CONFIG[dataset]['max_depth'], cmap='Spectral_r')
            # save_dir = "/SSD2/dayeon/ori"
            # os.makedirs(save_dir, exist_ok=True)
            # im1 = transforms.ToPILImage()(images.squeeze().cpu())
            # im2 = transforms.ToPILImage()(images_rgb.squeeze().cpu())
            # im1.save(os.path.join(save_dir, f"{self.global_step}_thr_img.png"))
            # im2.save(os.path.join(save_dir, f"{self.global_step}_rgb_img.png"))
        #     Image.fromarray(prgb).save(os.path.join(save_dir, f"{i}_rgb_pred.png"))
        #     Image.fromarray(pthr).save(os.path.join(save_dir, f"{i}_thr_pred.png"))
            
        #     Image.fromarray(w).save(os.path.join(save_dir, f"{i}_rgb_w_pred.png"))
        
        #    self.global_step +=1
            pred_w, pred_h = pred_depths.shape[-1], pred_depths.shape[-2]

            loss = 0.0
            pred_depths_rgb_intp = None
            pred_depths_intp = None
            if self.config.w_si > 0: # RGB depth prediction loss
                l_si_rgb, pred_depths_rgb_intp = self.silog_loss(
                    pred_depths, depths_gt_rgb, mask=mask_rgb, interpolate=True, return_interpolated=True, bexlude_top20=True) # Loss for the rgb depth prediction
                loss = loss + self.config.w_si * l_si_rgb
                losses[self.silog_loss.name+"_rgb"] = l_si_rgb
            # if self.config.w_si_thermal == 1: # Thermal depth prediction loss
            #     l_si_thr, pred_depths_thr_intp = self.silog_loss(
            #         pred_depths, depths_gt, mask=mask, interpolate=True, return_interpolated=True, bexlude_top20=True) # Loss for the rgb depth prediction
            #     loss = loss + self.config.w_si_thermal * l_si_thr
            #     losses[self.silog_loss.name+"_thermal"] = l_si_thr

   
            # Smooth loss
            # if self.config.w_depth_smooth > 0:
            #     # print("------------------- pred_depths_rgb_intp.shape, images.shape: ", pred_depths_rgb_intp.shape, images.shape)
            #     #if pred_depths_intp is None:
            #     #    pred_depths_intp = nn.functional.interpolate(pred_depths, images.shape[-2:], mode='bilinear', align_corners=True)
            #     #smooth_loss = get_disparity_smooth_loss(pred_depths_intp, images, bexlude_top20=True)
                
            #     smooth_loss = 0.0
            #     if pred_depths_rgb_intp is None:
            #         pred_depths_rgb_intp = nn.functional.interpolate(pred_depths_rgb, images_rgb.shape[-2:], mode='bilinear', align_corners=True)
            #     smooth_loss = smooth_loss + get_disparity_smooth_loss(pred_depths_rgb_intp, images_rgb, bexlude_top20=True)

            #     loss = loss + self.config.w_depth_smooth * smooth_loss
            #     losses['depth_smooth_loss'] = smooth_loss


            # if self.config.w_grad > 0:
            #     l_grad = self.grad_loss(pred_depths_rgb_intp, depths_gt_rgb, mask=mask)
            #     loss = loss + self.config.w_grad * l_grad
            #     losses[self.grad_loss.name] = l_grad
   
            
            # kd = self.get_mask_gradient_loss(rgb2thr , pred_depths_thr.detach(),valid)*1e-2 #self.get_gradient_loss(pred_depths , thr2rgb_depth)*1e-1
            # loss = loss + kd
            # losses['kd_gradient_loss'] = kd # 내가 보기에는 둘의 매칭이 안돼서 잘 안되는 듯?``
            # sim1,_,_ = self.grad_cosine_map_same_shape(dino_features[0][0], dino_feat_thr[0][0])
            # sim2,_,_ = self.grad_cosine_map_same_shape(dino_features[1][0], dino_feat_thr[1][0])
            # sim3,_,_ = self.grad_cosine_map_same_shape(dino_features[2][0], dino_feat_thr[2][0])
            # sim4,_,_ = self.grad_cosine_map_same_shape(dino_features[3][0], dino_feat_thr[3][0])
            # sim = (sim1+sim2+sim3+sim4)/4

            # w = (sim + 1.0) * 0.5
            # w = w.clamp(0.0, 1.0)
            # w = 1- w

            # kd = self.get_mask_gradient_loss(rgb2thr , pred_depths_thr.detach(),valid)*1e-2 #self.get_gradient_loss(pred_depths , thr2rgb_depth)*1e-1
            # loss = loss + kd
            # losses['kd_gradient_loss'] = kd 
            
            feat_mask = self.depth_gradient_cosine_similarity_mask(rgb2thr , pred_depths_thr.detach(),valid)
            #feat_mask = self.depth_cosine_map(rgb2thr , pred_depths_thr.detach(),valid)

            cos = self.grad_cosine_similarity_masked_with_conf_pad(dino_features[3][0],dino_feat_thr[3][0].detach(),dino_feat_thr[3][1], feat_mask)*1e-2
            loss = loss+cos
            losses['cosine_loss_mask'] = cos

            # cos_loss = self.grad_cosine_similarity_masked(dino_features[3][0],dino_feat_thr[3][0],dino_feat_thr[3][1],mask,1e-8)*2/1000
            # loss = loss+cos_loss
            # losses['cosine_loss'] = cos_loss



        self.scaler.scale(loss).backward()

        if self.config.clip_grad > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.clip_grad)

        self.scaler.step(self.optimizer)

        if self.should_log and (self.step % int(self.config.log_images_every * self.iters_per_epoch)) == 0:
            # -99 is treated as invalid depth in the log_images function and is colored grey.
            depths_gt[torch.logical_not(mask)] = -99
            depths_gt_rgb[torch.logical_not(mask_rgb)] = -99
         
            self.log_images(rgb={"Input_RGB": images_rgb[0, ...]}, depth={"GT_RGB": depths_gt_rgb[0], "PredictedRGB": pred_depths[0], "GT": depths_gt[0]},
                                prefix="Train", min_depth=DATASETS_CONFIG[dataset]['min_depth'], max_depth=DATASETS_CONFIG[dataset]['max_depth'])

            if self.config.get("log_rel", False):
                self.log_images(
                    scalar_field={"RelPred": output["relative_depth"][0]}, prefix="TrainRel")

        self.scaler.update()
        self.optimizer.zero_grad()
        
        if hasattr(self, "writer") and self.writer is not None:

          for k, v in losses.items():
            try:
               self.writer.add_scalar(f"train/{k}", v.item(), self.global_step)
            except:
               pass  
    

          self.writer.add_scalar("train/total_loss", loss.item(), self.global_step)

        self.global_step += 1

        return losses
    
    
    @torch.no_grad()
    def eval_infer(self, x,y):
        with amp.autocast(enabled=self.config.use_amp):
            m = self.model.module if self.config.multigpu else self.model
            out,out_thr = m(y,x)
            pred_depths = out['metric_depth']
            pred_depths_extra = out_thr['metric_depth']
  
        return pred_depths, pred_depths_extra

    @torch.no_grad()
    def crop_aware_infer(self, x):
        # if we are not avoiding the black border, we can just use the normal inference
        if not self.config.get("avoid_boundary", False):
            return self.eval_infer(x)
        
        # otherwise, we need to crop the image to avoid the black border
        # For now, this may be a bit slow due to converting to numpy and back
        # We assume no normalization is done on the input image

        # get the black border
        assert x.shape[0] == 1, "Only batch size 1 is supported for now"
        x_pil = transforms.ToPILImage()(x[0].cpu())
        x_np = np.array(x_pil, dtype=np.uint8)
        black_border_params = get_black_border(x_np)
        top, bottom, left, right = black_border_params.top, black_border_params.bottom, black_border_params.left, black_border_params.right
        x_np_cropped = x_np[top:bottom, left:right, :]
        x_cropped = transforms.ToTensor()(Image.fromarray(x_np_cropped))

        # run inference on the cropped image
        pred_depths_cropped = self.eval_infer(x_cropped.unsqueeze(0).to(self.device))

        # resize the prediction to x_np_cropped's size
        pred_depths_cropped = nn.functional.interpolate(
            pred_depths_cropped, size=(x_np_cropped.shape[0], x_np_cropped.shape[1]), mode="bilinear", align_corners=False)
        

        # pad the prediction back to the original size
        pred_depths = torch.zeros((1, 1, x_np.shape[0], x_np.shape[1]), device=pred_depths_cropped.device, dtype=pred_depths_cropped.dtype)
        pred_depths[:, :, top:bottom, left:right] = pred_depths_cropped

        return pred_depths

    def validate_on_batch(self, batch, val_step):
        images = batch['image'].to(self.device) # Thermal images
        depths_gt = batch['depth'].to(self.device)
        dataset = batch['dataset'][0]
        mask = batch["mask"].to(self.device)
        if 'has_valid_depth' in batch:
            if not batch['has_valid_depth'][0]:
                return None, None
        depths_gt = depths_gt.squeeze().unsqueeze(0).unsqueeze(0)
        mask = mask.squeeze().unsqueeze(0).unsqueeze(0)
        
        images_rgb = batch['rgb_image'].to(self.device)  # rgb image
        depths_gt_rgb = batch['rgb_depth'].to(self.device)  # rgb depth
        mask_rgb = batch["rgb_mask"].to(self.device).to(torch.bool)
        depths_gt_rgb = depths_gt_rgb.squeeze().unsqueeze(0).unsqueeze(0)
        mask_rgb = mask_rgb.squeeze().unsqueeze(0).unsqueeze(0)
        
        b, c, h, w = images_rgb.size()

        if dataset == 'nyu':
            # pred_depths = self.crop_aware_infer(images)
            raise NotImplementedError("NYU dataset is not supported for rgbt_trainer......")
        else:
            pred_depths,pred_depths_thr = self.eval_infer(images,images_rgb)
        pred_depths = pred_depths.squeeze().unsqueeze(0).unsqueeze(0) 
        pred_depths_thr = pred_depths_thr.squeeze().unsqueeze(0).unsqueeze(0) 
       

        with amp.autocast(enabled=self.config.use_amp):
            l_depth = self.silog_loss(
                pred_depths, depths_gt_rgb, mask=mask_rgb.to(torch.bool), interpolate=True)

        metrics = compute_metrics(depths_gt_rgb, pred_depths, **self.config)
        losses = {f"{self.silog_loss.name}": l_depth.item()}

        if val_step == 1 and self.should_log:
            depths_gt[torch.logical_not(mask)] = -99
            depths_gt_rgb[torch.logical_not(mask_rgb)] = -99
            self.log_images(rgb={"Input_RGB": images_rgb[0, ...]}, depth={"GT_RGB": depths_gt_rgb[0], "PredictedRGB": pred_depths[0]}, prefix="Test",
                            min_depth=DATASETS_CONFIG[dataset]['min_depth'], max_depth=DATASETS_CONFIG[dataset]['max_depth'])
        

        return metrics, losses
