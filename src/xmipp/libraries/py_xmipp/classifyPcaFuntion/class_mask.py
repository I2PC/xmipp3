#!/usr/bin/env python3
"""/***************************************************************************
 *
 * Authors:    Erney Ramirez-Aportela
 *
  ***************************************************************************/
"""

import math
import torch
import torch.nn.functional as F
# from xmippPyModules.classifyPcaFuntion.bnb_gpu import BnBgpu


class ClassMask:
    """
    Genera máscaras blandas para los averages de las clases.

    Entrada:
        imgs: (N, H, W)
        sampling: muestreo en Å/pixel
        rel: fiabilidad opcional por clase

    Salida:
        masks: (N, H, W), valores entre 0 y 1.
    """

    def __init__(
        self,
        gaussian_lowpass_filter,
        particle_contrast=1.0,
    ):
        self.gaussian_lowpass_filter = gaussian_lowpass_filter
        self.particle_contrast = particle_contrast

    # ------------------------------------------------------------------
    # Utilidades de máscara
    # ------------------------------------------------------------------

    @staticmethod
    def _gblur(x, sigma):
        """Desenfoque gaussiano separable de x: (N,H,W)."""
        if sigma <= 0:
            return x
        r = max(1, int(round(3 * sigma)))
        t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
        k = torch.exp(-0.5 * (t / sigma) ** 2)
        k = k / k.sum()
        y = x.unsqueeze(1)
        y = F.conv2d(F.pad(y, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1))
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1))
        return y.squeeze(1)

    @staticmethod
    def _disc_t(H, W, radius_frac, device):
        """Disco centrado (H,W) bool de radio radius_frac * (H//2)."""
        c = H // 2
        yy = torch.arange(H, device=device).view(H, 1) - c
        xx = torch.arange(W, device=device).view(1, W) - c
        return (xx * xx + yy * yy).float() <= (radius_frac * c) ** 2

    @staticmethod
    def _row_quantile(v, q):
        """Cuantil por fila de v: (N,M)."""
        srt, _ = v.sort(dim=1)
        return srt[:, int(round(q * (v.shape[1] - 1)))]

    @staticmethod
    def _grow(seed, allowed):
        """
        Reconstrucción geodésica con conectividad 4: crece `seed` dentro de `allowed`. Equivale a quedarse con la
        componente conexa que contiene la semilla (sustituye a scipy.ndimage.label). seed, allowed: (N,1,H,W) bool.
        """
        a = allowed.float()
        r = seed.float() * a
        for it in range(r.shape[-1] + r.shape[-2]):
            n = torch.maximum(F.max_pool2d(r, (1, 3), 1, (0, 1)), F.max_pool2d(r, (3, 1), 1, (1, 0))) * a
            if it % 4 == 3 and bool((n == r).all()):
                break
            r = n
        return r > 0.5

    @staticmethod
    def _fill_holes(m):
        """Rellena huecos: lo que no es fondo conectado con el borde pertenece al objeto. m: (N,1,H,W) bool."""
        border = torch.zeros_like(m)
        border[..., 0, :] = True
        border[..., -1, :] = True
        border[..., :, 0] = True
        border[..., :, -1] = True

        return ~ClassMask._grow(border & ~m, ~m)

    @staticmethod
    def _soft_dilate(m, d, s):
        """
        Rampa lineal 1 -> 0 entre d y d+s px del objeto,
        con suavizado gaussiano.
        """
        K = max(2, int(s))
        R = int(math.ceil(d + s))
        ys, xs = torch.meshgrid(torch.arange(-R, R + 1, device=m.device),
                                torch.arange(-R, R + 1, device=m.device), indexing='ij')
        d2 = (xs * xs + ys * ys).float()
        ker = torch.stack([(d2 <= (d + s * j / K) ** 2).float() for j in range(1, K + 1)]).unsqueeze(1)
        cov = F.conv2d(m.float(), ker, padding=R) > 0.5                      # (N,K,H,W)          

        return ClassMask._gblur(cov.float().mean(dim=1), 1.0).clamp(0.0, 1.0)
    
    @staticmethod
    def _dilate_disk(m, r):
        """Dilatación con un disco de radio r (px). m: (N,1,H,W) bool."""
        R = int(math.ceil(r))
        ys, xs = torch.meshgrid(torch.arange(-R, R + 1, device=m.device),
                                torch.arange(-R, R + 1, device=m.device), indexing='ij')
        ker = ((xs * xs + ys * ys).float() <= r * r).float().view(1, 1, 2 * R + 1, 2 * R + 1)
        return F.conv2d(m.float(), ker, padding=R) > 0.5

    @staticmethod
    def _main_body_mask_t_old(
        g,
        frac=0.5,
        dilate_px=6,
        soft_px=4,
        radius_frac=0.95,
        min_area_frac=0.01,
    ):

        N, H, W = g.shape
        disc = ClassMask._disc_t(H, W, radius_frac, g.device)
        bg = ClassMask._row_quantile(g[:, disc], 0.5).view(N, 1, 1)
        sig = (g - bg).clamp_min(0.0) * disc
        peak = ClassMask._row_quantile(sig[:, disc], 0.99).view(N, 1, 1)
        hard = ((sig > frac * peak) & disc & (peak > 0)).unsqueeze(1)                    # (N,1,H,W)
        seed = torch.zeros(N, H * W, dtype=torch.bool, device=g.device)
        seed[torch.arange(N, device=g.device), sig.reshape(N, -1).argmax(dim=1)] = True
        comp = ClassMask._fill_holes(ClassMask._grow(seed.view(N, 1, H, W) & hard, hard))
        ok = comp.flatten(1).sum(dim=1) >= min_area_frac * H * W

        return ClassMask._soft_dilate(
            comp, dilate_px, soft_px
        ), ok
        
        
    @staticmethod
    def _main_body_mask_t(g, frac=0.25, gap_px=12.0, dilate_px=6, soft_px=4,
                          radius_frac=0.95, min_area_frac=0.01):
        N, H, W = g.shape
        disc = ClassMask._disc_t(H, W, radius_frac, g.device)
        bg = ClassMask._row_quantile(g[:, disc], 0.5).view(N, 1, 1)
        sig = (g - bg).clamp_min(0.0) * disc
        peak = ClassMask._row_quantile(sig[:, disc], 0.99).view(N, 1, 1)
        hard = ((sig > frac * peak) & disc & (peak > 0)).unsqueeze(1)
        seed = torch.zeros(N, H * W, dtype=torch.bool, device=g.device)
        seed[torch.arange(N, device=g.device), sig.reshape(N, -1).argmax(dim=1)] = True
        seed = seed.view(N, 1, H, W) & hard
        near = ClassMask._dilate_disk(hard, gap_px / 2.0) if gap_px >= 2.0 else hard
        comp = ClassMask._fill_holes(ClassMask._grow(seed, near) & hard)
        ok = comp.flatten(1).sum(dim=1) >= min_area_frac * H * W
        return ClassMask._soft_dilate(comp, dilate_px, soft_px), ok

    # ------------------------------------------------------------------
    # Máscara principal: salida pública
    # ------------------------------------------------------------------

    @torch.no_grad()
    def __call__(
        self,
        imgs,
        sampling,
        rel=None,
        lowpass=20.0,
        frac=0.25,
        gap_frac=0.10,
        # frac_core=0.50,       # CAMBIO: antes frac=0.5
        # frac_grow=0.10,       # CAMBIO: nuevo umbral de crecimiento
        dilate_frac=0.06,
        soft_frac=0.04,
        min_rel=0.5,
        chunk=64,
    ):
        """
        Genera una máscara por average.

        imgs: (N,H,W)
        rel: fiabilidad opcional por clase.

        Devuelve:
            out: (N,H,W), máscara en [0,1].
        """
        # bnb = BnBgpu(1)
        N, H, W = imgs.shape

        # res = torch.full(
        #     (N,),
        #     float(lowpass),
        #     device=imgs.device
        # )
        #
        # lp = bnb.gaussian_lowpass_filter(
        #     imgs,
        #     res,
        #     sampling,
        #     normalize=True
        # ).float()
        lp = self.gaussian_lowpass_filter

        lp = lp * float(self.particle_contrast)

        d = float(max(1, round(dilate_frac * H)))
        sft = float(max(1, round(soft_frac * H)))

        out = torch.ones(
            (N, H, W),
            device=imgs.device
        )
        
        gap = float(gap_frac * H)
        
        for a in range(0, N, chunk):
            b = min(N, a + chunk)

            soft, ok = self._main_body_mask_t(
                lp[a:b],
                frac=frac,
                gap_px=gap,
                # frac_core=frac_core,
                # frac_grow=frac_grow,
                dilate_px=d,
                soft_px=sft
            )

            if rel is not None:
                ok = ok & (rel[a:b].to(ok.device) >= min_rel)

            out[a:b] = torch.where(
                ok.view(-1, 1, 1),
                soft,
                out[a:b]
            )

        return out
    
    
    