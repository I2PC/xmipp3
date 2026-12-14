#!/usr/bin/env python3
"""/***************************************************************************
 *
 * Authors:    Erney Ramirez-Aportela
 *
  ***************************************************************************/
"""
import numpy as np
import torch
import torch.nn.functional as F
import kornia
import random
import math
from xmippPyModules.classifyPcaFuntion.class_postprocess import ClassPostprocess
from xmippPyModules.classifyPcaFuntion.clusterer import Clusterer
from xmippPyModules.classifyPcaFuntion.split import Split
from xmippPyModules.classifyPcaFuntion.class_mask import ClassMask
import mrcfile
import numpy as np



class BnBgpu(Split):
    
    def __init__(self, nBand):

        self.nBand = nBand 
        
        torch.cuda.is_available()
        torch.cuda.current_device()
        self.cuda = torch.device('cuda:0')  
        
    def save_images(self, data, voxel, outfilename):
        data = data.astype('float32')
        
        if data.ndim == 2:
            data = np.expand_dims(data, axis=0)
            
        with mrcfile.new(outfilename, overwrite=True) as mrc:
            mrc.set_data(data)
            mrc.voxel_size = (voxel, voxel, 1)
            mrc.update_header_stats()
    
    
    #the angle is a triplet
    def setRotAndShift(self, angle, shift):
        
        self.vectorRot = [0]
        for rot in np.arange(*angle):
            if rot < 0:
                rot = 360 + rot
            if rot != 0:
                self.vectorRot.append(rot)
         
        self.vectorShift = [[0,0]]                   
        for tx in np.arange(*shift):
            for ty in np.arange(*shift):
                if (tx or ty != 0):
                    self.vectorShift.append( [float(tx),float(ty)] )                  

        return self.vectorRot, self.vectorShift
    
    
    @torch.no_grad()
    def precShiftBand(self, ft, freq_band, grid_flat, coef, shift):
        fourier_band = self.selectFourierBands(ft, freq_band, coef)
        nRef = fourier_band[0].size(0)
        nShift = shift.size(0)
    
        band_shifted = [torch.zeros((nRef*nShift, coef[n]), device=self.cuda) for n in range(self.nBand)]
        ONE = torch.tensor(1, dtype=torch.float32, device=self.cuda)
    
        for n in range(self.nBand):
            # --- Filtro de fase ---
            angles = shift @ grid_flat[n]           # (nShift, coef[n])
            filter = torch.polar(ONE, angles)      # (nShift, coef[n])
    
            band_shifted_complex = fourier_band[n][None, :, :] * filter[:, None, :]  # (nShift, nRef, coef[n])
    
            # --- Concatenar real e imaginario ---
            band_shifted_flat = torch.cat(
                (band_shifted_complex.real, band_shifted_complex.imag), dim=2
            )  
            band_shifted_flat = band_shifted_flat.transpose(0, 1)
    
            band_shifted[n] = band_shifted_flat.reshape(nShift*nRef, coef[n])  # (nShift*nRef, 2*coef[n])
    
        return band_shifted

    
    @torch.no_grad()
    def selectFourierBands(self, ft, freq_band, coef):

        dimFreq = freq_band.shape[1]

        fourier_band = [torch.zeros(int(coef[n]/2), dtype = ft.dtype, device = self.cuda) for n in range(self.nBand)]
        
        freq_band = freq_band.expand(ft.size(dim=0) ,freq_band.size(dim=0), freq_band.size(dim=1))
           
        for n in range(self.nBand):
            fourier_band[n] = ft[:,:,:dimFreq][freq_band == n]
            fourier_band[n] = fourier_band[n].reshape(ft.size(dim=0),int(coef[n]/2)) 
                      
        return fourier_band  
          
            
    @torch.no_grad()
    def selectBandsRefs(self, ft, freq_band, coef): 
    
        dimfreq = freq_band.size(dim=1)
        batch_size = ft.size(dim=0)
   
        freq_band = freq_band.to(self.cuda)
        band = [torch.zeros(batch_size, coef[n], device = self.cuda) for n in range(self.nBand)]    
        
        freq_band = freq_band.expand(ft.size(dim=0) ,freq_band.size(dim=0), freq_band.size(dim=1))
        for n in range(self.nBand): 
        
            band_real = ft[:,:,:dimfreq][freq_band == n].real
            band_imag = ft[:,:,:dimfreq][freq_band == n].imag
            band_real = band_real.reshape(batch_size,int(coef[n]/2))
            band_imag = band_imag.reshape(batch_size,int(coef[n]/2))
            band[n] =  torch.cat((band_real, band_imag), dim=1)
    
        return band
    
    
    def phiProjRefs(self, band, vecs):
      
        proj = [torch.matmul(band[n], vecs[n]) for n in range(self.nBand)]
        return proj
        
       
    #Applying rotation and shift    
    @torch.no_grad()
    def precalculate_projection(self, prjTensorCpu, freqBn, grid_flat, coef, cvecs, rot_tensor, shift):
        device = self.cuda
        prj = prjTensorCpu.to(device, dtype=torch.float32, non_blocking=True)
        N, H, W = prj.shape
    
        rot_tensor = torch.as_tensor(rot_tensor, device=device, dtype=torch.float32).flatten()
        num_angles = rot_tensor.numel()
    
        prj_exp = prj.unsqueeze(0).repeat(num_angles, 1, 1, 1)  # (num_angles, N, H, W)
        prj_exp = prj_exp.view(-1, 1, H, W)                     # (N*num_angles, 1, H, W)
    
        # Rotation matrix
        theta = rot_tensor * math.pi / 180.0  # convertir a radianes
        c = torch.cos(theta)
        s = torch.sin(theta)
        A = torch.zeros((num_angles, 2, 3), device=device)
        A[:,0,0] = c
        A[:,0,1] = -s
        A[:,1,0] = s
        A[:,1,1] = c
    
        A_exp = A.unsqueeze(1).repeat(1, N, 1, 1).view(-1, 2, 3)  # (N*num_angles, 2, 3)
    
        # Grid sampling
        grid = F.affine_grid(A_exp, prj_exp.size(), align_corners=False)
        prj_rot = F.grid_sample(prj_exp, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        prj_rot = prj_rot.squeeze(1)
    
        del prj_exp, A_exp, grid
    
        # FFT y shift
        rotFFT = torch.fft.rfft2(prj_rot, norm="forward")
        shift_tensor = torch.as_tensor(shift, device=device, dtype=torch.float32)
        band_shifted = self.precShiftBand(rotFFT, freqBn, grid_flat, coef, shift_tensor)
        projBatch = self.phiProjRefs(band_shifted, cvecs)
    
        del prj_rot, rotFFT, band_shifted
        return projBatch
    
    
    @torch.no_grad()
    def create_batchExp(self, Texp, freqBn, coef, vecs):
             
        self.batch_projExp = [torch.zeros((Texp.size(dim=0), vecs[n].size(dim=1)), device = self.cuda) for n in range(self.nBand)]
        expFFT = torch.fft.rfft2(Texp, norm="forward")
        del(Texp)
        bandExp = self.selectBandsRefs(expFFT, freqBn, coef)
        self.batch_projExp = self.phiProjRefs(bandExp, vecs)
        del(expFFT , bandExp)
        
        torch.cuda.empty_cache()
        return(self.batch_projExp)
    
    
    @torch.no_grad()
    def match_batch(self, batchExp, batchRef, initBatch, matches, rot, nShift):
    
        nExp = batchExp[0].size(0)
        nShift = int(nShift)
    
        for n in range(self.nBand):
            ################################
            batchRef[n] = batchRef[n] / (torch.linalg.norm(batchRef[n], dim=1, keepdim=True) + 1e-8)
            batchExp[n] = batchExp[n] / (torch.linalg.norm(batchExp[n], dim=1, keepdim=True) + 1e-8)
            ################################
            score = torch.cdist(batchRef[n], batchExp[n])
    
        min_score, ref = score.min(dim=0)
        del score
    
        target = matches[initBatch:initBatch + nExp]
        improved = min_score < target[:, 2]
    
        if improved.any():
            br = ref[improved]
    
            target[improved, 2] = min_score[improved]
            target[improved, 1] = br.div(nShift, rounding_mode='floor').to(target.dtype)
            target[improved, 4] = br.remainder(nShift).to(target.dtype)
            target[improved, 3] = rot
    
        exp_idx = torch.arange(
            initBatch, initBatch + nExp,
            device=target.device,
            dtype=target.dtype
        )
        target[improved, 0] = exp_idx[improved]
    
        return matches
    
    
    @torch.no_grad()
    def batchExpToCpu(self, Timage, freqBn, coef, cvecs):        

        self.create_batchExp(Timage, freqBn, coef, cvecs)        
        self.batch_projExp = torch.stack(self.batch_projExp)
        batch_projExp_cpu = self.batch_projExp.to("cpu")
        
        return(batch_projExp_cpu)
    
    
    @torch.no_grad()
    def init_ramdon_classes(self, classes, mmap, initSubset):
        
        cl = torch.zeros((classes, mmap.data.shape[1], mmap.data.shape[2]), device = self.cuda) 
 
        #create initial classes 
        div = int(initSubset/classes)
        resto = int(initSubset%classes)
    
        expBatchSizeClas = div+resto 
        
        count = 0
        for initBatch in range(0, initSubset, expBatchSizeClas):
            expImages = mmap.data[initBatch:initBatch+expBatchSizeClas].astype(np.float32)
            Texp = torch.from_numpy(expImages).float().to(self.cuda)
            Texp = Texp * self.create_circular_mask(Texp)
    
            #Averages classes
            cl[count] = torch.mean(Texp, 0)
            count+=1
            del(Texp) 
        return(cl)
        
    
    @torch.no_grad()
    def get_robust_zscore_thresholds(self, classes, matches, threshold=2.0, bins=200):
        
        thr_low = torch.full((classes,), float('-inf'), device=matches.device)
        thr_high = torch.full((classes,), float('inf'), device=matches.device)
    
        for n in range(classes):
            class_scores = matches[matches[:, 1] == n, 2]
            if class_scores.numel() > 2:
                vals = class_scores.cpu().numpy()
                hist, edges = np.histogram(vals, bins=bins)
                mode_idx = hist.argmax()
    
                # valores dentro del bin de la moda
                bin_mask = (vals >= edges[mode_idx]) & (vals < edges[mode_idx + 1])
                bin_values = class_scores[torch.tensor(bin_mask, device=class_scores.device)]
    
                # centro = mediana dentro del bin de la moda
                if len(bin_values) > 0:
                    center = bin_values.median()
                else:
                    center = torch.tensor((edges[mode_idx] + edges[mode_idx+1]) / 2.0, device=class_scores.device)
    
                # MAD simétrica
                mad = torch.median(torch.abs(class_scores - center)) + 1e-8
    
                thr_low[n] = center - threshold * mad
                thr_high[n] = center + threshold * mad
    
        return thr_low, thr_high
    
    
    @torch.no_grad()
    def create_classes(self, mmap, tMatrix, iter, nExp, expBatchSize, matches, vectorshift,
                       classes, final_classes, freqBn, coef, cvecs, mask, sigma, sampling,
                       cycles, last_iter=17):
 
        # ---- calendario original: 18 iteraciones (0-17) ----
        # etapas: 0-3, 4-6, 7-9, 10-12, 13-17 (las mismas que en determine_ROTandSHIFT)
        iterSplit = 7 #9                   # primera iteración SIN splits (originalmente 7)
        st = [0, 4, 7, 10, 13]          # inicio de cada etapa
        split_every = 1         # 1 = dividir en cada iteración; 2 = una sí y otra no (entre medias se refina)
 
        # ---- parámetros de la estrategia ----
        junk_iters = (3, st[3])     # iteraciones en las que se marcan partículas malas
        junk_max_frac = None        # tope de clases basura (fracción de final_classes); None = sin tope
        junk_class_size = 100       # partículas que se buscan por clase basura al rellenar huecos
        junk_top_max = 0.35         # fracción máxima del subconjunto que se puede extraer como peores partículas
        pool_cap = 20000            # máximo de partículas malas que se guardan en GPU
        fill_to_final = False       # relleno por población (duplica clases): desactivado. Los huecos se
                                    # completan con clases basura
        min_child = 100             # mínimo de partículas por clase hija en ese relleno
        split_max_sim = 0.93        # un split solo se acepta si la similitud entre sus hijas es menor que esto
                                    # (misma medida que el cluster; None = sin filtro)
 
        is_split_iter = 2 <= iter < iterSplit and (iter - 2) % split_every == 0
        fill_iter = max(i for i in range(2, iterSplit) if (i - 2) % split_every == 0)   # última con huecos
 
        if iter == 2:
            split = max(0, (final_classes - classes) * 60 // 100)
        elif 3 <= iter < iterSplit and is_split_iter and final_classes > classes:
            split = final_classes - classes
        else:
            split = 0
 
        # ---- clases basura de la iteración anterior (alineadas con cl) ----
        prev_junk = getattr(self, 'junk_cls', None)
        if prev_junk is None or prev_junk.numel() != classes:
            prev_junk = torch.zeros(classes, dtype=torch.bool, device=self.cuda)
        use_junk = junk_iters[0] <= iter < junk_iters[1]
 
        pool_imgs, pool_proj, pool_n, n_flag = [], [], 0, 0
 
        # ---- cuántas "peores partículas" extraer en esta iteración ----
        # En fill_iter hay que llenar TODOS los huecos con clases basura (los de ahora más los que libere el
        # cluster, que se estiman con lo fusionado en la iteración anterior). En las siguientes, mantener pobladas
        # las clases basura que ya existen. Se toma la fracción de peores partículas que hace falta, sin umbral.
        top_frac = None
        if use_junk:
            if iter == fill_iter:
                holes_est = max(0, final_classes - classes) + int(getattr(self, 'last_merged', 0))
            else:
                holes_est = int(prev_junk.sum())
            if holes_est > 0:
                top_frac = min(junk_top_max, 1.2 * holes_est * junk_class_size / nExp)
 
        total_slots = classes + split
        newCL = [[] for i in range(total_slots)]
        newProj = [[] for i in range(total_slots)]
 
        step = int(np.ceil(nExp / expBatchSize))
        batch_projExp_cpu = [0 for i in range(step)]
 
        # rotaciones y traslaciones
        rotBatch = -matches[:, 3].view(nExp, 1)
        shift_idx = matches[:, 4].long().tolist()
        translations = torch.tensor([vectorshift[i] for i in shift_idx], device=self.cuda).view(nExp, 2)
 
        centerIm = mmap.data.shape[1] / 2
        centerxy = torch.tensor([centerIm, centerIm], device=self.cuda)
 
        count = 0
        for initBatch in range(0, nExp, expBatchSize):
 
            endBatch = min(initBatch + expBatchSize, nExp)
 
            transforIm, tMatrix[initBatch:endBatch] = self.center_particles_inverse_save_matrix(
                mmap.data[initBatch:endBatch], tMatrix[initBatch:endBatch],
                rotBatch[initBatch:endBatch], translations[initBatch:endBatch], centerxy)
 
            # if iter < 10:
            #     sigma_i = 32
            # else:
            #     sigma_i = sigma 
            sigma_i = sigma
 
            if mask:
                # sigma_gauss = (0.75 * sigma_i) if (iter < st[3] and iter % 2 == 1) else sigma_i
                sigma_gauss = (0.5 * sigma_i) if (iter < st[4] and iter % 2 == 1) else 1.25 * sigma_i
                transforIm = transforIm * self.create_gaussian_mask(transforIm, sigma_gauss)
            else:
                transforIm = transforIm * self.create_circular_mask(transforIm)
 
            proj_batch = self.batchExpToCpu(transforIm, freqBn, coef, cvecs)
            batch_projExp_cpu[count] = proj_batch
            count += 1
 
            batch_class_indices = matches[initBatch:endBatch, 1].to(self.cuda, non_blocking=True).long()
            batch_scores = matches[initBatch:endBatch, 2].to(self.cuda, non_blocking=True)
            projs_gpu = proj_batch.to(self.cuda, non_blocking=True)[0]
 
            # ---------- partículas malas ----------
            if use_junk:
                in_junk = prev_junk[batch_class_indices]            # ya estaban en una clase basura
                flag = self.flag_junk_particles(batch_scores, projs_gpu, ref_mask=~in_junk, top_frac=top_frac)
                to_junk = flag | in_junk                            # todo lo basura va al pool
                n_flag += int(flag.sum())
 
                if to_junk.any() and pool_n < pool_cap:
                    jidx = torch.where(to_junk)[0][: pool_cap - pool_n]
                    pool_imgs.append(transforIm[jidx])
                    pool_proj.append(projs_gpu[jidx])
                    pool_n += jidx.numel()
 
                valid_mask = ~to_junk
            else:
                valid_mask = torch.ones_like(batch_scores, dtype=torch.bool)
 
            if valid_mask.sum() == 0:
                del transforIm
                continue
 
            transforIm = transforIm[valid_mask]
            batch_class_indices = batch_class_indices[valid_mask]
            projs_gpu = projs_gpu[valid_mask]
 
            order = torch.argsort(batch_class_indices)
            imgs_sorted = transforIm[order]
            projs_sorted = projs_gpu[order]
            lbls_sorted = batch_class_indices[order]
 
            counts = torch.bincount(lbls_sorted, minlength=classes).tolist()
 
            start = 0
            for n, c in enumerate(counts):
                if c > 0:
                    newCL[n].append(imgs_sorted[start:start + c])
                    newProj[n].append(projs_sorted[start:start + c])
                start += c
 
            del transforIm
 
        # concatenación global
        _, H, W = mmap.data.shape
        newCL = [torch.cat(l, dim=0) if len(l) > 0 else torch.empty((0, H, W), device=self.cuda) for l in newCL]
        newProj = [torch.cat(l, dim=0) if len(l) > 0 else None for l in newProj]
 
        if use_junk:
            print(f"iter {iter}: partículas marcadas {n_flag}/{nExp} | pool {pool_n} | "
                  f"clases basura previas {int(prev_junk.sum())}"
                  f"{f' | peores {100 * top_frac:.1f}%' if top_frac is not None else ''}", flush=True)
 
        # ---- banderas por clase ----
        fresh_mask = torch.zeros(total_slots, dtype=torch.bool, device=self.cuda)
        junk_flags = torch.zeros(total_slots, dtype=torch.bool, device=self.cuda)
        if not use_junk:
            junk_flags[:classes] = prev_junk           # sin recomputar: se conservan
 
        # ---- huecos: para dividir y para clases basura ----
        free_slots = list(range(classes, total_slots))
        max_junk = None if junk_max_frac is None else max(1, round(junk_max_frac * final_classes))
        room = None if max_junk is None else max(0, max_junk - int(prev_junk.sum()))   # None = sin tope
        split_slots = list(free_slots)  # todos los huecos son para dividir; lo que sobre se decide después
 
        # ---- split de clases buenas por exceso de varianza ----
        split_done = []
        n_slots_split = len(split_slots)
        n_big = sum(1 for P in newProj[:classes]
                    if P is not None and P.shape[0] >= 3 * min(P.shape[1], self.split_dims))
        n_pos, max_score, no_cut, n_rejected, sims_log = 0, 0.0, 0, 0, []
 
        if is_split_iter:
            # el score se evalúa siempre (da información aunque no queden huecos); solo se divide si hay huecos
            scores, axes = self.split_score(newProj)
            if scores is not None:
                scores[:classes] = scores[:classes].masked_fill(prev_junk, 0.0)   # basura no se divide
                n_pos = int((scores[:classes] > 0).sum())
                max_score = float(scores[:classes].max())
 
                # con el filtro de consistencia hay que mirar más candidatas que huecos
                mult = 3 if split_max_sim is not None else 1
                k_top = min(n_pos, classes, mult * len(split_slots))
                if k_top > 0:
                    top_sc, top_idx = torch.topk(scores[:classes], k_top)
                else:
                    top_sc, top_idx = scores.new_zeros(0), scores.new_zeros(0, dtype=torch.long)
 
                cand = []                                   # [score, clase, labels, similitud entre hijas]
                for sc, n in zip(top_sc.tolist(), top_idx.tolist()):
                    if sc <= 0:
                        break
                    # print(newProj[n].shape)
                    # exit()
                    labels = self._split_labels(newProj[n][:, :5])
                    if labels is None:
                        no_cut += 1
                        continue
                    cand.append([sc, n, labels, None])
 
                # filtro de consistencia: un split solo se acepta si sus hijas son distinguibles con la misma
                # medida (invariante a giro y shift) que luego usa el cluster; si no, el cluster lo deshará
                if split_max_sim is not None and cand:
                    sims = self.split_children_similarity([(newCL[c[1]], c[2]) for c in cand], sampling)
                    for c, sm in zip(cand, sims.tolist()):
                        c[3] = sm
                    sims_log = [round(c[3], 2) for c in cand[:12]]
                    n_rejected = sum(1 for c in cand if c[3] >= split_max_sim)
                    cand = [c for c in cand if c[3] < split_max_sim]
 
                for sc, n, labels, sm in cand:
                    if not split_slots:
                        break
                    dst = split_slots.pop(0)
                    imgs, Pn = newCL[n], newProj[n]
                    newCL[dst], newProj[dst] = imgs[labels == 1], Pn[labels == 1]
                    newCL[n], newProj[n] = imgs[labels == 0], Pn[labels == 0]
                    fresh_mask[n] = True
                    fresh_mask[dst] = True
                    split_done.append((n, dst, sc, int((labels == 0).sum()), int((labels == 1).sum()), sm))
 
        if self.verbose and is_split_iter:
            print(f"[split] iter {iter}: huecos {n_slots_split} | clases con partículas suficientes {n_big}"
                  f" | con exceso de varianza {n_pos} (score máx {max_score:.1f}) | divididas {len(split_done)}"
                  f"{' | sin corte válido ' + str(no_cut) if no_cut else ''}"
                  f"{' | descartadas por hijas casi iguales ' + str(n_rejected) if n_rejected else ''}", flush=True)
            if sims_log:
                print(f"        similitud entre hijas de las candidatas (umbral {split_max_sim}): {sims_log}", flush=True)
            for n, dst, sc, a, b, sm in split_done[:10]:
                tail = f" | sim hijas {sm:.2f}" if sm is not None else ""
                print(f"        clase {n} ({a + b} part.) -> {a} + {b} (nueva en {dst}) | score {sc:.1f}{tail}", flush=True)
 
        # ---- cuándo se hace el cluster de averages ----
        # - antes de una iteración de split (los huecos que libere se rellenan con splits; las clases recién
        #   divididas están protegidas para no deshacer el split en la misma iteración), y
        # - en la última iteración con huecos (at_fill): cluster de TODO, sin proteger las del split.
        #   Los huecos que queden (los que sobraron más los que libera el cluster) se rellenan con basura.
        at_fill = (iter == fill_iter)
        merge_now = at_fill or (iter >= 2 and (iter + 1) < iterSplit and (iter + 1 - 2) % split_every == 0)
 
        # ---- clases basura ----
        # Antes de at_fill las partículas malas solo se excluyen de los averages (el pool se descarta).
        # En at_fill las clases basura se crean DESPUÉS del cluster (más abajo), con los huecos que queden.
        # Después de at_fill, las clases basura existentes se reconstruyen cada iteración con lo que les llega.
        # Desde st[3] (use_junk False) no se marca nada: cada partícula va a la clase que elige el matching.
        if use_junk:
            prev_idx = torch.where(prev_junk)[0].tolist()       # sus partículas ya están en el pool
            used = self.seed_junk_classes(newCL, pool_imgs, pool_proj, cvecs, prev_idx) if prev_idx else []
            if used:
                junk_flags[used] = True
            if self.verbose and prev_idx:
                print(f"[junk] iter {iter}: pool {pool_n} | clases basura reconstruidas {len(used)}"
                      f" de {len(prev_idx)} | tamaños {[int(newCL[s].shape[0]) for s in used]}", flush=True)
 
        # ---- averages ----
        if iter == last_iter:
            clk, self.S1, self.S2, self.n1, self.n2 = self.averages_createClasses(
                mmap, iter, newCL, return_halves=True)
        else:
            clk = self.averages_createClasses(mmap, iter, newCL)
        # clk, self.S1, self.S2, self.n1, self.n2 = self.averages_createClasses(
        #         mmap, iter, newCL, return_halves=True)
        
        # rel = self.split_half_reliability(self.S1, self.S2, self.n1, self.n2)
        # print(rel)
            
         #MASK    
        # if (1 < iter < st[2] and iter % 2 == 0) or iter in (st[3], st[4]): 
        # if (1 < iter < st[2] and iter % 2 == 0) or iter == st[3]:
        # if (1 < iter < st[3] and iter % 2 == 0):
        # if (2 < iter < st[3] and iter % 2 != 0):
        # #
        # #     clk = clk * self.contrast_dominant_mask(clk, window=3, contrast_percentile=80,
        # #                                             intensity_percentile=80, smooth_sigma=1.0)
        #
        #     mask_class, _ = self.coherence_masks(newCL)
        #     # valid_classes = rel > 0.3
        #     # mask_class = torch.where(valid_classes[:, None, None], mask_class, torch.ones_like(mask_class))
        #
        # # #     N, H, W = clk.shape
        # # #     res = torch.full((N,), float(20), device=clk.device)
        # # #     low_pass = self.gaussian_lowpass_filter_2D_adaptive(clk, res, sampling)
        # # #     self.class_mask = ClassMask(gaussian_lowpass_filter=low_pass)
        # # #
        # # #     mask_class = self.class_mask(clk, sampling)
        # #
        # #
        #     file_avg = "avg_%s.mrcs"%(iter+1)
        #     self.save_images(clk.cpu().detach().numpy(), sampling, file_avg)
        #
        #     clk = clk * mask_class
        #     clk = torch.relu(clk)
        #     file_mask = "maskkk_%s.mrcs"%(iter+1)
        #     self.save_images(mask_class.cpu().detach().numpy(), sampling, file_mask)
        #     del mask_class
            
 
        if iter > 1:
            cut = 50
            cut_res = 50
            res_classes = self.frc_resolution_tensor(newCL, sampling, fallback_res=cut_res, rcut=cut)
            clk = self.gaussian_lowpass_filter_2D_adaptive(clk, res_classes, sampling)
 
            boost = None
            clk = self.highpass_cosine_sharpen(clk, res_classes, sampling, factorR=boost)
        
 
        if iter < max(iterSplit + 3, st[3]):  # eliminar vacías y ordenar por tamaño (también durante la ventana de basura)
 
            lengths = torch.tensor([len(cls) for cls in newCL], device=clk.device)
            valid_mask = lengths > 0
            sizes = lengths[valid_mask]
            clk = clk[valid_mask]
 
            order = torch.argsort(sizes, descending=True)
            clk = clk[order]
            sizes = sizes[order]
            fresh = fresh_mask[valid_mask][order]
            junk_flags = junk_flags[valid_mask][order]
            slot_of = torch.where(valid_mask)[0][order]      # fila de clk -> hueco de newCL / newProj
 
        # if iter in (st[3], st[4]):
        #     clk = clk * self.contrast_dominant_mask(clk, window=3, contrast_percentile=80,
        #                                             intensity_percentile=50, smooth_sigma=1.0)
        #
        # if 1 < iter < st[2] and iter % 2 == 0:
        #     clk = clk * self.contrast_dominant_mask(clk, window=3, contrast_percentile=80,
        #                                             intensity_percentile=50, smooth_sigma=1.0)
        
        # if (1 < iter < st[2] and iter % 2 == 0) or iter in (st[3], st[4]): 
        #
        #
        #     mask_class = self.contrast_dominant_mask(clk, window=5, contrast_percentile=90, intensity_percentile=90, smooth_sigma=1.0)

            # clk = clk * mask_class
            
            # N, H, W = clk.shape
            # res = torch.full((N,), float(20), device=clk.device)
            # low_pass = self.gaussian_lowpass_filter_2D_adaptive(clk, res, sampling)
            # self.class_mask = ClassMask(gaussian_lowpass_filter=low_pass)
            #
            # mask_class = self.class_mask(clk, sampling)
        
            # file_avg = "avg_%s.mrcs"%(iter+1)
            # self.save_images(clk.cpu().detach().numpy(), sampling, file_avg)
            #
            # clk = clk * mask_class
            # file_mask = "maskkk_%s.mrcs"%(iter+1)
            # self.save_images(mask_class.cpu().detach().numpy(), sampling, file_mask)
        
 
        # ---- cluster de averages iguales (referencias de la siguiente iteración) ----
        n_before_merge = clk.shape[0]
        if merge_now:
            # en at_fill se agrupa TODO (las clases del split no se protegen); antes, las recién divididas sí
            protect = junk_flags if at_fill else (fresh | junk_flags)
            keep = self.select_distinct_averages(clk, sizes, sampling, protect=protect)
            clk = clk[keep]
            sizes = sizes[keep]
            junk_flags = junk_flags[keep]
            slot_of = slot_of[keep]
        n_merged = n_before_merge - clk.shape[0]
 
        # ---- at_fill: los huecos (los que sobraron más los que libera el cluster) se rellenan con basura ----
        n_junk_new = 0
        if use_junk and at_fill and pool_imgs:
            n_holes = max(0, final_classes - clk.shape[0])
            n_new = n_holes if room is None else min(n_holes, room)
            if n_new > 0:
                j_avg, j_size = self.make_junk_classes(pool_imgs, pool_proj, cvecs, n_new, sampling)
                if j_avg is not None:
                    clk = torch.cat([clk, j_avg])
                    sizes = torch.cat([sizes, j_size.to(sizes.dtype)])
                    junk_flags = torch.cat([junk_flags, torch.ones(j_avg.shape[0], dtype=torch.bool,
                                                                   device=junk_flags.device)])
                    slot_of = torch.cat([slot_of, torch.full((j_avg.shape[0],), -1, dtype=slot_of.dtype,
                                                             device=slot_of.device)])
                    n_junk_new = j_avg.shape[0]
            if self.verbose:
                print(f"[junk] iter {iter}: huecos tras el cluster {n_holes} | pool {pool_n}"
                      f" (se buscaban ~{n_new * junk_class_size}) | clases basura creadas {n_junk_new}"
                      f" (tope {'sin tope' if max_junk is None else max_junk})"
                      f" | tamaños {[int(s) for s in sizes[clk.shape[0] - n_junk_new:]] if n_junk_new else []}",
                      flush=True)
                if n_junk_new < n_new:
                    print(f"        faltan {n_new - n_junk_new} clases basura: el pool es pequeño. "
                          f"Sube junk_top_max o pool_cap.", flush=True)
 
        # ---- at_fill: si aún faltan clases para final_classes, dividir las más pobladas ----
        n_pop = 0
        if at_fill and fill_to_final:
            n_left = max(0, final_classes - clk.shape[0])
            if n_left > 0:
                clk, sizes, junk_flags, slot_of, n_pop = self.fill_by_population(
                    clk, sizes, junk_flags, slot_of, newCL, newProj, n_left, sampling, min_child=min_child)
            if self.verbose:
                msg = f"[fill] iter {iter}: huecos tras cluster y basura {n_left} | clases divididas por población {n_pop}"
                if clk.shape[0] < final_classes:
                    msg += f" | NO se alcanza final_classes ({clk.shape[0]}/{final_classes})"
                print(msg, flush=True)
        del pool_imgs, pool_proj
 
        if self.verbose:
            print(f"[iter {iter:2d}] clases {classes} -> {clk.shape[0]} | divididas {len(split_done)}"
                  f" | fusionadas {n_merged} | clases basura {int(junk_flags.sum())}"
                  f" (nuevas {n_junk_new}) | rellenadas {n_pop} | partículas en pool {pool_n}", flush=True)
 
        # Desde st[3] no se reordena ni se eliminan clases. Una clase que se queda sin partículas conservaría
        # una imagen de ceros, y con la distancia normalizada una referencia cero queda siempre a distancia 1
        # de toda partícula (coseno 0.5). Se mantiene su último average.
        # n_restored = 0
        # if iter >= max(iterSplit + 1, st[3]):
        #     empty = torch.tensor([len(c) for c in newCL], device=clk.device) == 0
        #     prev = getattr(self, 'prev_clk', None)
        #     if prev is not None and prev.shape == clk.shape and bool(empty.any()):
        #         clk[empty] = prev[empty]
        #         n_restored = int(empty.sum())
        #         if self.verbose:
        #             print(f"[vacías] iter {iter}: {n_restored} clases sin partículas conservan su último average", flush=True)
        # self.prev_clk = clk.detach().clone()
 
        self.last_merged = n_merged         # para estimar los huecos que dejará el cluster
        self.junk_cls = junk_flags          # alineado con el cl que se devuelve
        
        if 2 < iter < st[3] + 2:
            for _ in range(2):
                clk = self.center_by_com(clk)
 
        clk = clk * self.create_circular_mask(clk)
        
        return (clk, tMatrix, batch_projExp_cpu)
    
    
    def align_particles_to_classes(self, data, cl, tMatrix, iter, expBatchSize, matches, vectorshift, classes, freqBn, coef, cvecs, mask, sigma, sampling):
        
        # print("----------align-to-classes-------------")
                
        #rotate and translations
        rotBatch = -matches[:,3].view(expBatchSize,1)
        translations = list(map(lambda i: vectorshift[i], matches[:, 4].int()))
        translations = torch.tensor(translations, device = self.cuda).view(expBatchSize,2)
        
        centerIm = data.shape[1]/2 
        centerxy = torch.tensor([centerIm,centerIm], device = self.cuda)
                            
        transforIm, tMatrix = self.center_particles_inverse_save_matrix(data, tMatrix, 
                                                                         rotBatch, translations, centerxy)
                
        del rotBatch,translations, centerxy 
        
        if mask:
            transforIm = transforIm * self.create_gaussian_mask(transforIm, sigma)
        else: 
            transforIm = transforIm * self.create_circular_mask(transforIm)
                               
    
        
        batch_projExp_cpu = self.create_batchExp(transforIm, freqBn, coef, cvecs)
        
        if iter == 2:
            
              # inicialización perezosa (por ejemplo si se usa --ref y no hubo fase de creación)
            if not hasattr(self, 'S1'):
                K, H, W = cl.shape
                self.S1 = torch.zeros((K, H, W), device=cl.device)
                self.S2 = torch.zeros((K, H, W), device=cl.device)
                self.n1 = torch.zeros(K, device=cl.device)
                self.n2 = torch.zeros(K, device=cl.device)

            labels = matches[:, 1].long()
            half = torch.rand(labels.shape[0], device=transforIm.device) < 0.5

            for S, nn, sel in ((self.S1, self.n1, half), (self.S2, self.n2, ~half)):
                S.index_add_(0, labels[sel], transforIm[sel])
                nn += torch.bincount(labels[sel], minlength=classes).to(nn.dtype)

        del(transforIm)
        clk = cl

        return (clk, tMatrix, batch_projExp_cpu) 
    
    @torch.no_grad()
    def finalize_classes_from_sums(self, sampling):
        n1 = self.n1.clamp(min=1).view(-1, 1, 1)
        n2 = self.n2.clamp(min=1).view(-1, 1, 1)

        avg  = (self.S1 + self.S2) / (self.n1 + self.n2).clamp(min=1).view(-1, 1, 1)
        avg1 = self.S1 / n1
        avg2 = self.S2 / n2

        res = self.frc_resolution_from_halves(avg1, avg2, self.n1, self.n2, sampling)

        clk = self.gaussian_lowpass_filter_2D_adaptive(avg, res, sampling)
        clk = self.highpass_cosine_sharpen(clk, res, sampling)
        clk = clk * self.create_circular_mask(clk)
        return clk
    
    # ------------------------------------------------------------------
    # Cluster de averages parecidos
    # ------------------------------------------------------------------
    @torch.no_grad()
    def select_distinct_averages(self, clk, sizes, sampling, protect=None,
                                 threshold=0.93, min_n=10, lowpass=14):

 
        K = clk.shape[0]
        if protect is None:
            protect = torch.zeros(K, dtype=torch.bool, device=clk.device)
 
        ok = torch.where((sizes >= min_n) & ~protect)[0]
        if ok.numel() < 3:
            return torch.arange(K, device=clk.device)
 
        clusterer = Clusterer(threshold=threshold, device=clk.device,
                                              apix=sampling, lowpass=lowpass)
        clusterer.fit(clk[ok])
 
        keep = [torch.where((sizes < min_n) | protect)[0]]      # pequeñas y protegidas: se dejan
        groups = []
        for members in clusterer.clusters_:
            idx = ok[torch.as_tensor(members, device=ok.device)]
            best = idx[sizes[idx].argmax()]                     # el más poblado del cluster
            keep.append(best.view(1))
            if idx.numel() > 1:
                groups.append((int(best), [int(i) for i in idx if int(i) != int(best)]))
 
        keep = torch.cat(keep)
 
        if self.verbose:
            sim = torch.from_numpy(clusterer.similarity_)
            pairs = clusterer.get_top_pairs(sim, top_k=5) if ok.numel() >= 2 else []
            print(f"[merge] {K} clases -> {keep.numel()} | candidatas {ok.numel()}"
                  f" (protegidas {int(protect.sum())}, pequeñas {int((sizes < min_n).sum())})"
                  f" | umbral {threshold} | grupos fusionados {len(groups)}", flush=True)
            for best, dropped in groups[:10]:
                print(f"        se queda {best} (n={int(sizes[best])}) y absorbe {dropped}", flush=True)
            print("        pares más similares (i, j, sim):",
                  [(int(ok[i]), int(ok[j]), round(s, 3)) for i, j, s in pairs], flush=True)
 
        return keep[torch.argsort(sizes[keep], descending=True)]
            
            
   
    
    
    def align_particles_to_classes_ok(self, data, cl, tMatrix, iter, expBatchSize, matches, vectorshift, classes, freqBn, coef, cvecs, mask, sigma, sampling):
        
        # print("----------align-to-classes-------------")
                
        #rotate and translations
        rotBatch = -matches[:,3].view(expBatchSize,1)
        translations = list(map(lambda i: vectorshift[i], matches[:, 4].int()))
        translations = torch.tensor(translations, device = self.cuda).view(expBatchSize,2)
        
        centerIm = data.shape[1]/2 
        centerxy = torch.tensor([centerIm,centerIm], device = self.cuda)
                            
        transforIm, tMatrix = self.center_particles_inverse_save_matrix(data, tMatrix, 
                                                                         rotBatch, translations, centerxy)
                
        del rotBatch,translations, centerxy 
        
        if mask:
            transforIm = transforIm * self.create_gaussian_mask(transforIm, sigma)
        else: 
            transforIm = transforIm * self.create_circular_mask(transforIm)
                               
    
        
        batch_projExp_cpu = self.create_batchExp(transforIm, freqBn, coef, cvecs)
        
        if iter == 2:
            newCL = [[] for i in range(classes)]              
            
            for n in range(classes):
                class_images = transforIm[matches[:, 1] == n]
                newCL[n].append(class_images)
            
            del(transforIm)
            torch.cuda.empty_cache()
            
            newCL = [torch.cat(class_images_list, dim=0) for class_images_list in newCL] 
            clk = self.averages(data, newCL, classes)          
            
            
            res_classes = self.frc_resolution_tensor(newCL, sampling)
            
            clk = self.gaussian_lowpass_filter_2D_adaptive(clk, res_classes, sampling)
            
            clk = self.highpass_cosine_sharpen(clk, res_classes, sampling)   
            
            
            # processor = ClassPostprocess(sampling=sampling, device=self.cuda, cut=100, cut_res=100,)
            #
            # clk = torch.empty_like(cl)
            #
            # for n in range(classes):
            #     class_images = transforIm[matches[:, 1] == n]
            #
            #     if class_images.shape[0] == 0:
            #         clk[n] = cl[n]
            #         continue
            #
            #     average, resolution = processor.process(class_images)
            #     clk[n] = average
            #
            # del transforIm
            
            file_avg = "classInt.mrcs"
            self.save_images(clk.cpu().detach().numpy(), sampling, file_avg)
        
            if not hasattr(self, 'grad_squared'):
                self.grad_squared = torch.zeros_like(cl)
            clk, self.grad_squared = self.update_classes_rmsprop(cl, clk, 0.001, 0.9, 1e-8, self.grad_squared)        
                      
            clk = clk * self.create_circular_mask(clk)
      
        else: 
            del(transforIm)
            # torch.cuda.empty_cache()
            clk = cl  
            
        return (clk, tMatrix, batch_projExp_cpu) 
    
           
    @torch.no_grad()
    def center_particles_inverse_save_matrix(self, data, tMatrix, update_rot, update_shifts, centerxy):
          
        batchsize, H, W = data.shape
            
        rotBatch = update_rot.view(-1)

        scale = torch.tensor([[1.0, 1.0]], device=self.cuda).expand(batchsize, -1)      
        
        translations = update_shifts.view(batchsize,2,1)
        
        translation_matrix = torch.eye(3, device=self.cuda).unsqueeze(0).repeat(batchsize, 1, 1)
        translation_matrix[:, :2, 2] = translations.squeeze(-1)

        rotation_matrix = kornia.geometry.get_rotation_matrix2d(centerxy.expand(batchsize, -1), rotBatch, scale)
        del(scale)
        
        M = torch.matmul(rotation_matrix, translation_matrix)
        del(rotation_matrix, translation_matrix)       
        
        M = torch.cat((M, torch.zeros((batchsize, 1, 3), device=self.cuda)), dim=1)
        M[:, 2, 2] = 1.0      

                         
        #combined matrix
        tMatrixLocal = torch.cat((tMatrix, torch.zeros((batchsize, 1, 3), device=self.cuda)), dim=1)
        tMatrixLocal[:, 2, 2] = 1.0
        
        M = torch.matmul(M, tMatrixLocal)
        M = M[:, :2, :] 
        del(tMatrixLocal)  
        
        # -------- load data ----------
        Texp = torch.from_numpy(data.astype(np.float32)).to(self.cuda).unsqueeze(1)

        transforIm = kornia.geometry.warp_affine(Texp, M, dsize=(H, W), mode='bilinear', padding_mode='zeros')
        transforIm = transforIm.view(batchsize, H, W)
        del(Texp)
        
        return(transforIm, M)
    
    
    @torch.no_grad()
    def averages_createClasses_ok(self, mmap, iter, newCL): 
        
        classes = len(newCL)       
  
        clk = []
        for n in range(classes):
            if len(newCL[n]) > 0:
                clk.append(torch.mean(newCL[n], dim=0))
            else:
                clk.append(torch.zeros((mmap.data.shape[1], mmap.data.shape[2]), device=newCL[0].device))
        clk = torch.stack(clk)
        return clk
    
    @torch.no_grad()
    def averages_createClasses(self, mmap, iter, newCL, return_halves=False):

        classes = len(newCL)
        _, H, W = mmap.data.shape
        device = newCL[0].device

        S1 = torch.zeros((classes, H, W), device=device)
        S2 = torch.zeros((classes, H, W), device=device)
        n1 = torch.zeros(classes, device=device)
        n2 = torch.zeros(classes, device=device)

        for n in range(classes):
            x = newCL[n]
            c = x.shape[0]
            if c == 0:
                continue
            h = torch.rand(c, device=device) < 0.5          # mitad aleatoria
            S1[n] = x[h].sum(dim=0)
            S2[n] = x[~h].sum(dim=0)
            n1[n] = h.sum()
            n2[n] = c - h.sum()

        clk = (S1 + S2) / (n1 + n2).clamp(min=1).view(-1, 1, 1)

        if return_halves:
            return clk, S1, S2, n1, n2
        return clk
    
    @torch.no_grad()
    def averages_createClasses_robust(self, mmap, iter, newCL, return_halves=False,
                               huber_delta=2.5, n_iters=4, eps=1e-6):
    
        classes = len(newCL)
        _, H, W = mmap.data.shape
    
        device = newCL[0].device
    
        clk = torch.zeros((classes, H, W), device=device)
        S1 = torch.zeros_like(clk)
        S2 = torch.zeros_like(clk)
    
        n1 = torch.zeros(classes, device=device)
        n2 = torch.zeros(classes, device=device)
    
        def robust_average(X):
            """Media robusta Huber por píxel."""
            if X.shape[0] == 0:
                return torch.zeros((H, W), device=device)
    
            X = X.float()
    
            # Estimación inicial robusta
            center = X.median(dim=0).values
    
            # Escala robusta por píxel (MAD)
            mad = (X - center.unsqueeze(0)).abs().median(dim=0).values
            scale = 1.4826 * mad
    
            # Evita escalas prácticamente nulas en regiones uniformes
            scale_floor = scale.median().clamp_min(eps)
            scale = scale.clamp_min(scale_floor)
    
            delta = huber_delta * scale
    
            # Iteraciones IRLS con pesos Huber
            for _ in range(n_iters):
                residual = X - center.unsqueeze(0)
    
                weights = (
                    delta.unsqueeze(0) /
                    residual.abs().clamp_min(eps)
                ).clamp(max=1.0)
    
                center = (
                    (weights * X).sum(dim=0) /
                    weights.sum(dim=0).clamp_min(eps)
                )
    
            return center
    
        for n in range(classes):
    
            x = newCL[n]
            c = x.shape[0]
    
            if c == 0:
                continue
    
            # División aleatoria en dos mitades
            h = torch.rand(c, device=device) < 0.5
    
            x1 = x[h]
            x2 = x[~h]
    
            n1[n] = x1.shape[0]
            n2[n] = x2.shape[0]
    
            # Averages robustos
            S1[n] = robust_average(x1)
            S2[n] = robust_average(x2)
    
            # Average robusto de todas las partículas
            clk[n] = robust_average(x)
    
        if return_halves:
            return clk, S1, S2, n1, n2
    
        return clk
    
    
    @torch.no_grad()
    def averages(self, data, newCL, classes): 
        
        clk = []
        for n in range(classes):
            if len(newCL[n]) > 0:
                clk.append(torch.mean(newCL[n], dim=0))
            else:
                clk.append(torch.zeros((data.shape[1], data.shape[2]), device=newCL[0].device))
        clk = torch.stack(clk)
        return clk
    
    
    @torch.no_grad()
    def create_gaussian_mask(self, images, sigma):
        dim = images.size(dim=1)
        center = dim // 2
        y, x = torch.meshgrid(torch.arange(dim) - center, torch.arange(dim) - center, indexing='ij')
        dist = torch.sqrt(x**2 + y**2).float().to(images.device)  
        
        sigma2 = sigma**2
        K = 1. / (torch.sqrt(2 * torch.tensor(np.pi)) * sigma)**2
    
        mask = K * torch.exp(-0.5 * (dist**2 / sigma2))
        mask = mask / mask[center, center].clone()
        
        return mask  
    
    
    @torch.no_grad()
    def create_circular_mask(self, images):
        dim = images.size(dim=1)
        center = dim // 2
        y, x = torch.meshgrid(torch.arange(dim) - center, torch.arange(dim) - center, indexing='ij')
        dist = torch.sqrt(x**2 + y**2).float().to(images.device)
        
        # Creamos una máscara circular
        circular_mask = torch.zeros_like(dist)
        circular_mask[dist <= center] = 1.0
        
        return circular_mask
    
    
    @torch.no_grad()
    def center_by_com(self, batch: torch.Tensor, use_abs: bool = True, eps: float = 1e-8):
        B, H, W = batch.shape
        device = batch.device
    
        weights = batch.abs() if use_abs else batch
        weights = weights.unsqueeze(1)
    
        y = torch.arange(H, device=device) - H // 2
        x = torch.arange(W, device=device) - W // 2
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        xx = xx[None, None, ...].float()
        yy = yy[None, None, ...].float()
    
        mass = weights.sum(dim=(2, 3), keepdim=True) + eps
        x_com = (weights * xx).sum(dim=(2, 3), keepdim=True) / mass
        y_com = (weights * yy).sum(dim=(2, 3), keepdim=True) / mass
    
        shift = torch.cat([-x_com, -y_com], dim=1).squeeze(-1).squeeze(-1)
        batch_input = batch.unsqueeze(1)
        centered = kornia.geometry.transform.translate(batch_input, shift, mode='bilinear', padding_mode='zeros', align_corners=True)
    
        return centered.squeeze(1)
         
    
    
    @torch.no_grad()
    def gaussian_lowpass_filter_2D_adaptive(self, imgs, res_angstrom, pixel_size,
                                            floor_res=100.0, clamp_exp=80.0,
                                            hard_cut=False, nyquist_margin=0.95, normalize = True):
        B, H, W = imgs.shape
        device, eps = imgs.device, 1e-8
    
        # === Limitar resolución efectiva según Nyquist
        nyquist_res = 2.0 * pixel_size           
        safe_res = nyquist_res / nyquist_margin  
    
        res_eff = torch.nan_to_num(res_angstrom, nan=floor_res,
                                   posinf=floor_res, neginf=floor_res)
        res_eff = torch.minimum(res_eff, torch.full_like(res_eff, floor_res))
        res_eff = torch.clamp(res_eff, min=safe_res)  # Prevenimos aliasing
    
        # === Coordenadas de frecuencia
        fy, fx = (torch.fft.fftfreq(H, d=pixel_size, device=device),
                  torch.fft.fftfreq(W, d=pixel_size, device=device))
        gy, gx = torch.meshgrid(fy, fx, indexing='ij')
        freq2  = (gx**2 + gy**2).unsqueeze(0)  # [1, H, W]
        
        del fy, fx, gy, gx
    
        # === Filtro Gaussiano adaptativo
        ln2    = torch.log(torch.tensor(2.0, device=device))
        D0     = (1.0 / res_eff).view(B,1,1)                            
        sigma2 = (D0 / torch.sqrt(2*ln2))**2 
        
        # scale_factor = torch.tensor(H/128, device=device)  # referencia 128px
        # sigma2 = ((D0 / torch.sqrt(2*ln2)) * scale_factor)**2            
    
        exponent = (-freq2) / (2*sigma2 + eps)
        
        filt = torch.exp(exponent.clamp(max=clamp_exp))
    
        if hard_cut:
            filt = torch.where(freq2 > D0**2, 0.0, filt)
        
        del sigma2, exponent, freq2, D0
    
        # === Aplicar filtro y transformar inversa
        img_filt = torch.fft.ifft2(torch.fft.fft2(imgs, norm="forward") * filt, norm="forward").real
        img_filt = torch.nan_to_num(img_filt)
        del filt
    
        # === Restaurar contraste original
        if normalize:
            mean0 = imgs.mean(dim=(1,2), keepdim=True)
            std0  = imgs.std (dim=(1,2), keepdim=True)
            
            mean_f = img_filt.mean(dim=(1,2), keepdim=True)
            std_f  = img_filt.std (dim=(1,2), keepdim=True)
            valid  = std_f > 1e-6
            img_filt = torch.where(valid,
                                   (img_filt - mean_f)/(std_f+eps)*std0 + mean0,
                                   imgs)
            del mean0, std0, mean_f, std_f, valid
    
        return img_filt

    

    def update_classes_rmsprop(self, cl, clk, learning_rate, decay_rate, epsilon, grad_squared):
        
        grad = clk - cl
        
        grad_squared = decay_rate * grad_squared + (1 - decay_rate) * grad**2        
        update = learning_rate * grad / (torch.sqrt(grad_squared) + epsilon)
        cl = torch.add(cl, update)

        return cl, grad_squared
    
    
    def _gblur(self, x, sigma):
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
     
     
    @torch.no_grad()
    def coherence_parts(self, x, d, chunk=512):
        """
        x: (n,H,W) partículas alineadas de UNA clase.
        Devuelve (num, den), ambos (H,W):
            num = media sobre 4 desplazamientos de <x_p><x_q>
            den = media sobre 4 desplazamientos de <x_p x_q>
        """
        n, H, W = x.shape
        shifts = ((d, 0), (-d, 0), (0, d), (0, -d))
        m = x.float().mean(dim=0)
        den = torch.zeros(H, W, device=x.device, dtype=torch.float32)
        for a in range(0, n, chunk):                              # por trozos: no se materializa (n,H,W) de productos
            xb = x[a:a + chunk].float()
            for dy, dx in shifts:
                den += (xb * torch.roll(xb, (dy, dx), dims=(1, 2))).sum(dim=0)
        den = den / (n * len(shifts))
        num = sum(m * torch.roll(m, (dy, dx), dims=(0, 1)) for dy, dx in shifts) / len(shifts)
        return num, den
     
     
    @torch.no_grad()
    def coherence_weight(self, num, den, sw, c_lo=0.5, c_hi=0.85, gate_frac=0.03):
        """
        Peso en [0,1] por píxel: 0 si la estructura está en <= c_lo de las partículas, 1 si en >= c_hi. Donde no hay señal
        (den pequeño frente a su percentil 99.5) el peso es 0, porque ahí el cociente es solo ruido.
        Devuelve (peso, coherencia c).
        """
        num = self._gblur(num.unsqueeze(0), sw)[0]
        den = self._gblur(den.unsqueeze(0), sw)[0]
        c = num / (den + 1e-12)
        gate = den > gate_frac * torch.quantile(den.flatten(), 0.995)
        w = ((c - c_lo) / (c_hi - c_lo)).clamp(0.0, 1.0) * gate
        return w, c
     
     
    @torch.no_grad()
    def coherence_masks(self, stacks, d=4, sw=1.5, min_n=50, **kw):
        """
        stacks: lista de K tensores (n_k,H,W): las partículas alineadas de cada clase (los newCL).
        Devuelve (pesos (K,H,W), coherencia (K,H,W)). Las clases con menos de min_n partículas (o vacías) devuelven peso 1.
        d y sw están en PÍXELES, no en fracción de la caja: los límites de d son la correlación del ruido (en píxeles) y
        la anchura de las estructuras finas (en píxeles). En simulación, d=4 y sw=1.5 fueron óptimos o empatados para
        paredes de 4 y 8 px y ruido correlacionado 1 y 2 px; con d=8 la máscara empeora y deja pasar al vecino.
        Sube d solo si tus estructuras finas son mucho más gruesas que ~10 px o el ruido está muy correlacionado.
        """
        ref = next(s for s in stacks if s.shape[0] > 0)
        H, W = ref.shape[-2:]
        d, sw = int(d), float(sw)
        K = len(stacks)
        wts = torch.ones((K, H, W), device=ref.device)
        coh = torch.ones((K, H, W), device=ref.device)
        for k, s in enumerate(stacks):
            if s.shape[0] < min_n:
                continue
            num, den = self.coherence_parts(s, d)
            wts[k], coh[k] = self.coherence_weight(num, den, sw, **kw)
        return wts, coh
        
    
    def contrast_dominant_mask(self, imgs,
                            window=3,
                            contrast_percentile=80,
                            intensity_percentile=50,
                            smooth_sigma=1.0):
        N, H, W = imgs.shape
        imgs = imgs.float().unsqueeze(1)  # [N, 1, H, W]
        
        mean_local = F.avg_pool2d(imgs, window, stride=1, padding=window // 2)
        mean_sq_local = F.avg_pool2d(imgs**2, window, stride=1, padding=window // 2)
        std_local = torch.sqrt((mean_sq_local - mean_local**2).clamp(min=0))  # [N, 1, H, W]
    
        contrast_thresh = torch.quantile(std_local.view(N, -1), contrast_percentile / 100.0, dim=1).view(N, 1, 1, 1)
        intensity_thresh = torch.quantile(imgs.view(N, -1), intensity_percentile / 100.0, dim=1).view(N, 1, 1, 1)
    
        mask = ((std_local > contrast_thresh) & (imgs > intensity_thresh)).float()  # [N, 1, H, W]
    
        # === Suavizado con gaussiana ===
        if smooth_sigma > 0:
            kernel_size = int(2 * round(2 * smooth_sigma) + 1)
            padding = kernel_size // 2
    
            x = torch.arange(-padding, padding + 1, device=imgs.device).float()
            gauss = torch.exp(-0.5 * (x / smooth_sigma)**2)
            gauss = gauss / gauss.sum()
    
            gauss_2d = gauss[:, None] * gauss[None, :]
            gauss_2d = gauss_2d.unsqueeze(0).unsqueeze(0)  # [1, 1, K, K]
    
            mask = F.conv2d(mask, gauss_2d, padding=padding, groups=1)
    
        return mask.squeeze(1)  # [N, H, W]
    
    @torch.no_grad()
    # def contrast_dominant_mask_global(self, imgs, contrast_percentile=80, intensity_percentile=80, smooth_sigma=1.0):
    def contrast_dominant_mask_global(self, imgs, smooth_sigma=1.0):
        
        N, H, W = imgs.shape
        imgs = imgs.float().unsqueeze(1)
    
        # === 1. Estadísticas globales ===
        mean_global = imgs.mean(dim=(2, 3), keepdim=True)
        std_global = imgs.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    
        # === 2. Contraste global normalizado ===
        # contrast_score = ((imgs - mean_global).abs() / std_global)
        # === 3. Intensidad global normalizada ===
        intensity_score = ((imgs - mean_global) / std_global)
        mask = (intensity_score > 1.5).float()
    
        # contrast_thresh = torch.quantile(contrast_score.reshape(N, -1), contrast_percentile / 100.0, dim=1).view(N, 1, 1, 1)
        # intensity_thresh = torch.quantile(intensity_score.reshape(N, -1), intensity_percentile / 100.0, dim=1 ).view(N, 1, 1, 1)
        
        # contrast_thresh = self.robust_threshold(contrast_score.reshape(N, -1), k=2.5).view(N, 1, 1, 1)

        # intensity_thresh = self.robust_threshold(intensity_score.reshape(N, -1), k=3.0).view(N, 1, 1, 1)
        # intensity_thresh = self.otsu_threshold(intensity_score.reshape(N, -1)).view(N, 1, 1, 1)
    
        # === 4. Máscara ===
        # mask = ((contrast_score > contrast_thresh) & (intensity_score > intensity_thresh)).float()
        # mask = (intensity_score > intensity_thresh).float()
    
        # === 5. Suavizado gaussiano ===
        if smooth_sigma > 0:
            kernel_size = int(2 * round(2 * smooth_sigma) + 1)
            padding = kernel_size // 2
    
            x = torch.arange(
                -padding, padding + 1,
                device=imgs.device,
                dtype=imgs.dtype
            )
    
            gauss = torch.exp(
                -0.5 * (x / smooth_sigma)**2
            )
            gauss = gauss / gauss.sum()
    
            gauss_2d = gauss[:, None] * gauss[None, :]
            gauss_2d = gauss_2d.unsqueeze(0).unsqueeze(0)
    
            mask = F.conv2d(
                mask, gauss_2d, padding=padding
            )
    
        return mask.squeeze(1)
    
    @staticmethod
    def robust_threshold(x, k=2.5):
        med = x.median(dim=1, keepdim=True).values
        mad = (x - med).abs().median(dim=1, keepdim=True).values
        return med + k * 1.4826 * mad
    
    @staticmethod
    def otsu_threshold(x, bins=256):
        """
        x: [N, H*W]
        Devuelve un umbral Otsu por imagen: [N, 1]
        """
        N = x.shape[0]
        device = x.device
    
        xmin = x.min(dim=1, keepdim=True).values
        xmax = x.max(dim=1, keepdim=True).values
    
        span = (xmax - xmin).clamp_min(1e-8)
    
        # Histograma por imagen
        z = ((x - xmin) / span * (bins - 1)).long()
        z = z.clamp(0, bins - 1)
    
        hist = torch.zeros(N, bins, device=device, dtype=x.dtype)
        hist.scatter_add_(1, z, torch.ones_like(x))
    
        prob = hist / hist.sum(dim=1, keepdim=True).clamp_min(1)
    
        centers = torch.arange(
            bins, device=device, dtype=x.dtype
        ).unsqueeze(0)
    
        omega = prob.cumsum(dim=1)
        mu = (prob * centers).cumsum(dim=1)
        mu_total = mu[:, -1:]
    
        # Varianza entre clases
        denom = (omega * (1.0 - omega)).clamp_min(1e-12)
        sigma_b = (mu_total * omega - mu).square() / denom
    
        # Evitar los extremos, donde una clase queda vacía
        sigma_b[:, 0] = 0
        sigma_b[:, -1] = 0
    
        idx = sigma_b.argmax(dim=1, keepdim=True)
    
        threshold = xmin + (idx.to(x.dtype) / (bins - 1)) * span
    
        return threshold
    
    
    @torch.no_grad()
    def confidence_masks_classes(
        self,
        newCL,
        gaussian_mask,
        strength=1.0,
        power=2.0,
        min_weight=0.2,
        eps=1e-8,
    ):
        masks = []
        variances = []
    
        G = gaussian_mask.float()
    
        # Evitar amplificar excesivamente el ruido en los bordes
        valid = G > 0.3
    
        for X in newCL:
            N, H, W = X.shape
    
            if N < 2:
                masks.append(torch.ones((H, W), device=X.device))
                variances.append(torch.zeros((H, W), device=X.device))
                continue
    
            X = X.float()
    
            variance = X.var(dim=0, unbiased=False)
    
            # Compensar el efecto de la máscara gaussiana
            variance_corrected = torch.zeros_like(variance)
    
            variance_corrected[valid] = (
                variance[valid] / G[valid].square().clamp_min(eps)
            )
    
            # Estimación de la escala de variabilidad
            scale = torch.quantile(
                variance_corrected[valid], 0.90
            ).clamp_min(eps)
    
            relative = variance_corrected / scale
    
            confidence = 1.0 / (
                1.0 + strength * relative.pow(power)
            )
    
            confidence = (
                min_weight + (1.0 - min_weight) * confidence
            )
    
            # No aplicar corrección fuera de la región válida
            confidence[~valid] = 1.0
    
            masks.append(confidence)
            variances.append(variance_corrected)
    
        return torch.stack(masks)
    
    @torch.no_grad()
    def contrast_histogram_mask(
        self,
        imgs,
        gaussian_mask=None,
        window=3,
        bins=256,
        smooth_sigma=1.0,
        gaussian_floor=0.3,
    ):
        """
        imgs: [N, H, W]
    
        gaussian_mask:
            Máscara gaussiana utilizada previamente para multiplicar imgs.
            Puede tener forma [H, W] o [1, H, W].
            Si imgs no están enmascaradas, usar None.
        """
    
        N, H, W = imgs.shape
        imgs = imgs.float().unsqueeze(1)
    
        # 1. Contraste local
        mean_local = F.avg_pool2d(
            imgs, window, stride=1, padding=window // 2
        )
        mean_sq_local = F.avg_pool2d(
            imgs.square(), window, stride=1, padding=window // 2
        )
    
        std_local = torch.sqrt(
            (mean_sq_local - mean_local.square()).clamp_min(0)
        )
    
        std_local = std_local[:, 0]  # [N, H, W]
    
        # 2. Corregir el efecto de la gaussiana
        if gaussian_mask is not None:
            G = gaussian_mask.to(
                device=imgs.device,
                dtype=imgs.dtype
            )
    
            if G.ndim == 3:
                G = G.squeeze(0)
    
            G = G.clamp_min(gaussian_floor)
    
            std_local = std_local / G.unsqueeze(0)
    
        # 3. Histograma y umbral de Otsu por imagen
        masks = []
        thresholds = []
    
        for i in range(N):
            values = std_local[i].flatten()
    
            vmin = values.min()
            vmax = values.max()
    
            if (vmax - vmin) < 1e-8:
                masks.append(torch.zeros_like(std_local[i]))
                thresholds.append(vmax)
                continue
    
            hist = torch.histc(
                values,
                bins=bins,
                min=vmin.item(),
                max=vmax.item()
            )
    
            # Centros de los intervalos del histograma
            bin_width = (vmax - vmin) / bins
            centers = vmin + (
                torch.arange(bins, device=imgs.device, dtype=imgs.dtype) + 0.5
            ) * bin_width
    
            prob = hist / hist.sum().clamp_min(1)
            omega = prob.cumsum(0)
            mu = (prob * centers).cumsum(0)
            mu_total = mu[-1]
    
            denominator = omega * (1.0 - omega)
    
            between = (
                (mu_total * omega - mu).square()
                / denominator.clamp_min(1e-8)
            )
    
            valid = (omega > 0.01) & (omega < 0.99)
            between[~valid] = 0
    
            idx = between.argmax()
            threshold = centers[idx]
    
            mask = (std_local[i] > threshold).float()
    
            # 4. Suavizar máscara
            if smooth_sigma > 0:
                k = int(2 * round(2 * smooth_sigma) + 1)
                p = k // 2
    
                x = torch.arange(
                    -p, p + 1,
                    device=imgs.device,
                    dtype=imgs.dtype
                )
    
                g = torch.exp(-0.5 * (x / smooth_sigma).square())
                g = g / g.sum()
    
                kernel = (g[:, None] * g[None, :])[None, None]
    
                mask = F.conv2d(
                    mask[None, None],
                    kernel,
                    padding=p
                )[0, 0]
    
            masks.append(mask)
            thresholds.append(threshold)
    
        return torch.stack(masks)
    
        # return (
        #     torch.stack(masks),
        #     torch.stack(thresholds),
        #     std_local.squeeze(1)
        # )
    
    
    @torch.no_grad()
    def frc_resolution_tensor(
            self,
            newCL,                       # [N_i,H,W]
            pixel_size: float,           # Å/px
            frc_threshold: float = 0.143,
            fallback_res: float = 100.0, #40.0,
            rcut: float = 100,
            apply_window: bool = False, #True,
            smooth: bool = True          
    ) -> torch.Tensor:
        """
        Devuelve tensor [n_classes] con la resolución FRC por clase (Å)
        y las curvas FRC por clase.
        """
        
        n_classes = len(newCL)
        h, w = next((imgs.shape[-2], imgs.shape[-1]) for imgs in newCL if imgs.numel() > 0)
        device    = newCL[0].device
        Rmax  = min(h, w) // 2
    
        res_out   = torch.full((n_classes,), float('nan'), device=device)
    
        # --- malla de frecuencias físicas (Å⁻¹) ---
        fy = torch.fft.fftfreq(h, d=pixel_size, device=device)
        fx = torch.fft.rfftfreq(w, d=pixel_size, device=device)
        gy, gx = torch.meshgrid(fy, fx, indexing="ij")
        r = torch.sqrt(gx**2 + gy**2)   
    
        # discretizar radios en bins
        freq_bins = torch.linspace(0, 0.5/pixel_size, Rmax, device=device)
        r_bin = torch.bucketize(r.flatten(), freq_bins) - 1
        r_bin = r_bin.clamp(0, Rmax-1)
        
        del fy, fx, gy, gx, r  
    
        # --- Ventana Hann (opcional) ---
        if apply_window:
            wy = torch.hann_window(h, periodic=False, device=device)
            wx = torch.hann_window(w, periodic=False, device=device)
            window = wy[:, None] * wx[None, :]
            window = window / window.norm() * (h*w)**0.5  # normalización
    
        for c, imgs in enumerate(newCL):
            n = imgs.shape[0]
            if n < 8:
                res_out[c] = 40.0
                continue  
    
            # ---- half maps ----
            perm          = torch.randperm(n, device=device)
            half1, half2  = torch.chunk(imgs[perm], 2, dim=0)
            avg1, avg2    = half1.mean(0), half2.mean(0)
    
            if apply_window:
                avg1 = avg1 * window
                avg2 = avg2 * window
                
    
            # ---- FFT ----
            fft1 = torch.fft.rfft2(avg1, norm="forward")
            fft2 = torch.fft.rfft2(avg2, norm="forward")
            
    
            p1   = (fft1.real**2 + fft1.imag**2)
            p2   = (fft2.real**2 + fft2.imag**2)
            prod = (fft1 * fft2.conj()).real
    
            # ---- FRC anular ----
            frc_num = torch.zeros(Rmax, device=device).scatter_add_(0, r_bin, prod.flatten())
            frc_d1  = torch.zeros(Rmax, device=device).scatter_add_(0, r_bin, p1.flatten())
            frc_d2  = torch.zeros(Rmax, device=device).scatter_add_(0, r_bin, p2.flatten())
            frc     = frc_num / (torch.sqrt(frc_d1*frc_d2) + 1e-12)
    
            if smooth:
                # suavizado con media móvil (kernel triangular 3 pts)
                kernel = torch.tensor([0.25, 0.5, 0.25], device=device).view(1, 1, -1)
                frc = torch.nn.functional.conv1d(frc.view(1,1,-1), kernel, padding=1).view(-1)
    
            # frc_curves[c] = frc
    
            # ---- resolución = cruce con threshold ----
            idx = torch.where(frc < frc_threshold)[0]
            if len(idx) and idx[0] > 0:
                res_out[c] = 1.0 / freq_bins[idx[0]]
    
        # ---- reemplazo de NaN/Inf por fallback ----
        nq_save = (2 * pixel_size) / 0.8
        res_out = torch.nan_to_num(res_out, nan=nq_save,
                                   posinf=nq_save, neginf=nq_save)
        
        res_out = torch.where(res_out > rcut, torch.tensor(fallback_res, device=res_out.device), res_out)
        
        del r_bin, freq_bins
        
        return res_out#, frc_curves, freq_bins
    
    
    @torch.no_grad()
    def frc_resolution_from_halves(self, avg1, avg2, n1, n2, pixel_size,
                                   frc_threshold=0.143, fallback_res=100.0,
                                   rcut=100.0, smooth=True):
        K, h, w = avg1.shape
        device = avg1.device
        Rmax = min(h, w) // 2

        fy = torch.fft.fftfreq(h, d=pixel_size, device=device)
        fx = torch.fft.rfftfreq(w, d=pixel_size, device=device)
        gy, gx = torch.meshgrid(fy, fx, indexing="ij")
        r = torch.sqrt(gx**2 + gy**2)

        freq_bins = torch.linspace(0, 0.5 / pixel_size, Rmax, device=device)
        r_bin = (torch.bucketize(r.flatten(), freq_bins) - 1).clamp(0, Rmax - 1)
        idx = r_bin.unsqueeze(0).expand(K, -1)

        f1 = torch.fft.rfft2(avg1, norm="forward").reshape(K, -1)
        f2 = torch.fft.rfft2(avg2, norm="forward").reshape(K, -1)

        num = torch.zeros(K, Rmax, device=device).scatter_add_(1, idx, (f1 * f2.conj()).real)
        d1 = torch.zeros(K, Rmax, device=device).scatter_add_(1, idx, f1.abs() ** 2)
        d2 = torch.zeros(K, Rmax, device=device).scatter_add_(1, idx, f2.abs() ** 2)
        frc = num / (torch.sqrt(d1 * d2) + 1e-12)

        if smooth:
            kernel = torch.tensor([0.25, 0.5, 0.25], device=device).view(1, 1, -1)
            frc = torch.nn.functional.conv1d(frc.unsqueeze(1), kernel, padding=1).squeeze(1)

        below = frc < frc_threshold                       # (K, Rmax)
        has = below.any(dim=1)
        first = below.float().argmax(dim=1)               # primer cruce
        ok = has & (first > 0)

        res = torch.full((K,), float('nan'), device=device)
        res[ok] = 1.0 / freq_bins[first[ok]]

        res = torch.where((n1 + n2) < 8, torch.full_like(res, 40.0), res)   # pocas partículas

        nq_save = (2 * pixel_size) / 0.8
        res = torch.nan_to_num(res, nan=nq_save, posinf=nq_save, neginf=nq_save)
        res = torch.where(res > rcut, torch.full_like(res, fallback_res), res)
        return res

    
    @torch.no_grad()
    def highpass_cosine_sharpen(
        self,
        averages: torch.Tensor,         # [B, H, W]
        resolutions: torch.Tensor,      # [B] Å
        pixel_size: float,              # píxel(Å/pix)
        f_energy: float = 2.0,
        # R_high: float = 25.0,
        boost_max: float = None,        # si None, se ajusta para energía
        sharpen_power: float = None,    # si None, se ajusta automáticamente según resolución
        factorR: float = None,
        eps: float = 1e-8,
        normalize: bool = True,
        max_iter: int = 20
    ) -> torch.Tensor:
        B, H, W = averages.shape
        device = averages.device
    
        # === FFT + original energy ===
        fft = torch.fft.fft2(averages, norm='forward')
        fft_mag2 = torch.abs(fft) ** 2  # [B, H, W]
        energy_orig = torch.sum(fft_mag2, dim=(-2, -1))  # [B]
    
        # === Frecuencias radiales ===
        fy = torch.fft.fftfreq(H, d=pixel_size, device=device)
        fx = torch.fft.fftfreq(W, d=pixel_size, device=device)
        gy, gx = torch.meshgrid(fy, fx, indexing='ij')
        freq_r = torch.sqrt(gx**2 + gy**2).unsqueeze(0).expand(B, -1, -1)  # [B, H, W]
        del fy, fx, gy, gx
    
        # === Frecuencia de corte por imagen ===
        f_cutoff = (1.0 / resolutions.clamp(min=1e-3)).view(B, 1, 1)  # [B, 1, 1]
    
        # === Ajuste dinámico de sharpen_power por resolución ===
            # sharpen_power = (0.1 * resolutions).clamp(min=0.3, max=2.5)
            #sharpen_power = (0.08 * resolutions).clamp(min=0.3, max=2.5)
        if sharpen_power is None:
            # factorR = torch.where(resolutions > 8, 0.1, 0.08)
            if factorR is None:
                factorR = torch.where(
                    resolutions < 10,  torch.tensor(0.1, device=resolutions.device),
                    torch.where(resolutions < 14, torch.tensor(0.08, device=resolutions.device),
                                               torch.tensor(0.06, device=resolutions.device))
                )
            else:
                factorR = torch.as_tensor(factorR, device=resolutions.device, dtype=resolutions.dtype)
                factorR = factorR.expand_as(resolutions)

            sharpen_power = (factorR * resolutions).clamp(min=0.3, max=2.5)
  
            sharpen_power = sharpen_power.view(B, 1, 1)  # broadcasting por imagen
        else:
            # Modo fijo: mismo valor para todas las imágenes
            if not torch.is_tensor(sharpen_power):
                sharpen_power = torch.tensor(float(sharpen_power), device=device)
            sharpen_power = sharpen_power.view(1, 1, 1).expand(B, -1, -1)
    
        # === Filtro en forma de coseno ===
        cos_term = torch.pi * freq_r / (f_cutoff + eps)
        cosine_shape = ((1 - torch.cos(cos_term)) / 2).clamp(min=0.0, max=1.0)
        del cos_term

        cosine_shape = torch.where(freq_r <= f_cutoff, cosine_shape, torch.ones_like(freq_r))
        cosine_shape = cosine_shape ** sharpen_power  # [B, H, W]
    
        # === Ajuste automático de boost_max para duplicar energía ===
        if boost_max is None:
            
            target_energy = f_energy * energy_orig  # [B]
            g_low = torch.ones(B, device=device)
            g_high = torch.full((B,), 1000.0, device=device)  # límite arbitrario
            
            for _ in range(max_iter):
                g_mid = (g_low + g_high) / 2
                g_val = g_mid.view(B, 1, 1)
                energy_mid = torch.sum(fft_mag2 * (1.0 + (g_val - 1.0) * cosine_shape)**2, dim=(-2, -1))
                
                delta = target_energy - energy_mid
                mask_too_low = delta > 0
                g_low = torch.where(mask_too_low, g_mid, g_low)
                g_high = torch.where(~mask_too_low, g_mid, g_high)
            
            boost_max = g_mid.view(B, 1, 1)
            del fft_mag2, energy_orig, g_low, g_high, target_energy
    
        else:
            if not torch.is_tensor(boost_max):
                boost_max = torch.tensor(boost_max, device=device)
            if boost_max.dim() == 0:
                boost_max = boost_max.view(1)
            if boost_max.shape[0] != B:
                boost_max = boost_max.expand(B)
            boost_max = boost_max.view(B, 1, 1)
    
        # === Filtro coseno final con limitación hasta f_cutoff ===
        boost = 1.0 + (boost_max - 1.0) * cosine_shape
        boost = torch.where(freq_r <= f_cutoff, boost, torch.ones_like(freq_r))
        del cosine_shape, freq_r, f_cutoff, boost_max, sharpen_power
    
        # === Aplicar filtro ===
        fft *= boost  
        del boost
        filtered = torch.fft.ifft2(fft, norm='forward').real
        del fft
    
        # === (Opcional) Normalizar contraste en espacio real ===
        if normalize:
            mean_orig = averages.mean(dim=(-2, -1), keepdim=True)
            std_orig = averages.std(dim=(-2, -1), keepdim=True)
            mean_filt = filtered.mean(dim=(-2, -1), keepdim=True)
            std_filt = filtered.std(dim=(-2, -1), keepdim=True)
            filtered = (filtered - mean_filt) / (std_filt + eps) * std_orig + mean_orig
            del mean_orig, std_orig, mean_filt, std_filt
    
        return filtered#, boost_max, sharpen_power
  

    @torch.no_grad()
    def kmeans_pytorch_for_averages_old(self, Im_tensor, X, eigvect, num_clusters, num_iters=25, verbose=False):

        # X = torch.stack(X)
        X = X.view(Im_tensor.shape[0], eigvect[0].shape[1]).float()
        N, D = X.shape
    
        # Normalization
        X = (X - X.mean(dim=0)) / (X.std(dim=0) + 1e-6)
    
        # --- K-means++ inicialización ---
        centroids = torch.empty((num_clusters, D), device=X.device)
        idx = torch.randint(0, N, (1,), device=X.device)
        centroids[0] = X[idx]
    
        for k in range(1, num_clusters):
            dist = torch.cdist(X, centroids[:k]).min(dim=1)[0]
            probs = dist / (dist.sum() + 1e-8)
            next_idx = torch.multinomial(probs, 1)
            centroids[k] = X[next_idx]
    
        # --- Iteracions ---
        for it in range(num_iters):
    
            distances = torch.cdist(X, centroids, p=2)
            labels = distances.argmin(dim=1)
    
            counts = torch.bincount(labels, minlength=num_clusters).float()
    
            # --- rescate suave de clusters pequeños ---
            min_size = max(4, int(0.01 * N))
            small = counts < min_size
            if small.any():
                worst = distances[:, small].max(dim=0).indices
                centroids[small] = X[worst]
    
            # --- actualización estándar ---
            counts = counts.clamp(min=1)
            centroids.zero_()
            centroids.scatter_add_(0, labels.unsqueeze(1).expand(-1, D), X)
            centroids /= counts.unsqueeze(1)
    
            # --- repulsión débil si colapsan ---
            Cdist = torch.cdist(centroids, centroids)
            mask = (Cdist < 0.15) & (Cdist > 0)
            if mask.any():
                centroids += torch.randn_like(centroids) * 0.01
    
            if verbose:
                inertia = (distances[torch.arange(N), labels] ** 2).sum().item()
                print(f"Iter {it+1:02d}  inertia = {inertia:.2e}")
    
        # --- Promedios robustos ---
        averages = []
        for i in range(num_clusters):
            mask = labels == i
            class_imgs = Im_tensor[mask]
    
            if class_imgs.shape[0] > 0:
                d = distances[mask, i]
                med = d.median()
                mad = torch.median(torch.abs(d - med)) + 1e-6
                good = d < med + 2.5 * mad
    
                if good.sum() > 0:
                    avg = class_imgs[good].mean(dim=0)
                else:
                    avg = class_imgs.mean(dim=0)
            else:
                avg = torch.zeros_like(Im_tensor[0])
    
            averages.append(avg)
    
        # del X, labels, centroids, distances
        del X, centroids, distances
    
        return torch.stack(averages),labels
    
    
    @torch.no_grad()
    def kmeans_pytorch_for_averages(
        self,
        Im_tensor,
        X,
        eigvect,
        num_clusters,
        num_iters=25,
        verbose=False
    ):
        # --------------------------------------------------
        # Preparación de los datos
        # --------------------------------------------------
        X = X.reshape(
            Im_tensor.shape[0], eigvect[0].shape[1]
        ).float()
    
        N, D = X.shape
        device = X.device
    
        if N == 0:
            raise ValueError("X no contiene imágenes.")
        if num_clusters < 1 or num_clusters > N:
            raise ValueError(
                "num_clusters debe estar entre 1 y N."
            )
    
        # --------------------------------------------------
        # Inicialización K-means++
        # --------------------------------------------------
        centroids = torch.empty(
            (num_clusters, D), device=device, dtype=X.dtype
        )
    
        idx = torch.randint(N, (1,), device=device)
        centroids[0] = X[idx[0]]
    
        for k in range(1, num_clusters):
            dist_sq = (
                X.square().sum(dim=1, keepdim=True)
                - 2 * (X @ centroids[:k].T)
                + centroids[:k].square().sum(dim=1).unsqueeze(0)
            ).clamp_min_(0)
    
            min_dist_sq = dist_sq.min(dim=1).values
            total = min_dist_sq.sum()
    
            if total <= 1e-12:
                # Todos los puntos restantes son prácticamente iguales
                next_idx = torch.randint(N, (1,), device=device)
            else:
                next_idx = torch.multinomial(
                    min_dist_sq / total, 1
                )
    
            centroids[k] = X[next_idx[0]]
    
        # Número mínimo orientativo de imágenes por cluster
        min_size = min(num_clusters and N, max(4, int(0.01 * N)))
    
        # --------------------------------------------------
        # Iteraciones K-means con rescate de clusters pequeños
        # --------------------------------------------------
        for it in range(num_iters):
    
            # Distancias euclídeas
            distances = torch.cdist(X, centroids, p=2)
            labels = distances.argmin(dim=1)
    
            counts = torch.bincount(
                labels, minlength=num_clusters
            )
    
            small_clusters = torch.where(counts < min_size)[0]
    
            if small_clusters.numel() > 0:
                # Distancia de cada imagen a SU centroide asignado
                assigned_dist = distances[
                    torch.arange(N, device=device), labels
                ]
    
                # Priorizar imágenes peor representadas.
                # Evitar reutilizar una imagen durante el rescate.
                candidates = assigned_dist.argsort(descending=True)
                used = torch.zeros(N, dtype=torch.bool, device=device)
    
                for k_tensor in small_clusters:
                    k = int(k_tensor.item())
    
                    # Buscar una imagen que no se haya usado
                    # y que no sea la única imagen de su cluster.
                    available = candidates[~used[candidates]]
                    selected_idx = None
    
                    for candidate in available:
                        candidate_label = labels[candidate]
    
                        if counts[candidate_label] > 1:
                            selected_idx = candidate
                            break
    
                    if selected_idx is None:
                        break
    
                    old_label = labels[selected_idx]
    
                    # Reasignar la imagen al cluster pequeño
                    labels[selected_idx] = k
                    used[selected_idx] = True
    
                    counts[old_label] -= 1
                    counts[k] += 1
    
            # Recalcular centroides usando las etiquetas actualizadas
            counts = torch.bincount(labels, minlength=num_clusters).to(dtype=X.dtype)
    
            centroids_new = torch.zeros_like(centroids)
    
            centroids_new.scatter_add_(
                0,
                labels.unsqueeze(1).expand(-1, D),
                X
            )
    
            nonempty = counts > 0
            centroids_new[nonempty] /= counts[nonempty].unsqueeze(1)
    
            # Los clusters que siguen vacíos conservan su centroide previo
            centroids[nonempty] = centroids_new[nonempty]
    
            # --------------------------------------------------
            # Repulsión suave entre centroides casi coincidentes
            # --------------------------------------------------
            if num_clusters > 1:
                Cdist = torch.cdist(centroids, centroids)
                close = (Cdist < 0.15) & (Cdist > 0)
    
                if close.any():
                    # Aplicar una perturbación pequeña solo a los
                    # centroides implicados, no a todos.
                    affected = close.any(dim=1)
                    centroids[affected] += (
                        torch.randn_like(centroids[affected]) * 0.01
                    )
    
            if verbose:
                # Recalcular la inercia respecto a los centroides actuales
                distances_now = torch.cdist(X, centroids)
                inertia = (
                    distances_now[
                        torch.arange(N, device=device), labels
                    ].square().sum().item()
                )
    
                print(
                    f"Iter {it + 1:02d} "
                    f"inertia = {inertia:.2e}"
                )
    
        # --------------------------------------------------
        # Etiquetas y distancias finales
        # --------------------------------------------------
        distances = torch.cdist(X, centroids, p=2)
        labels = distances.argmin(dim=1)
    
        # --------------------------------------------------
        # Promedios robustos por cluster
        # --------------------------------------------------
        averages = []
    
        for i in range(num_clusters):
            mask_i = labels == i
            class_imgs = Im_tensor[mask_i]
    
            if class_imgs.shape[0] == 0:
                avg = torch.zeros_like(Im_tensor[0])
            else:
                d = distances[mask_i, i]
    
                med = d.median()
                mad = torch.median(torch.abs(d - med))
    
                # Si las distancias son casi idénticas, no filtrar
                # por una tolerancia prácticamente nula.
                threshold = med + 2.5 * mad
    
                if mad <= 1e-6:
                    good = d <= med + 1e-6
                else:
                    good = d <= threshold
    
                if good.any():
                    avg = class_imgs[good].mean(dim=0)
                else:
                    avg = class_imgs.mean(dim=0)
    
            averages.append(avg)
    
        return torch.stack(averages), labels
    
    
    
    @torch.no_grad()
    def kmeans_pytorch_for_averages_split(
        self,
        Im_tensor,
        X,
        eigvect,
        num_iters=100,
        n_init=5,
        bic_margin=0.0,
        verbose=False
    ):
        """
        Decide automáticamente si una clase debe dividirse en 1 o 2 grupos.
    
        - Ajusta un GMM de 1 componente y otro de 2 componentes sobre las
          coordenadas PCA.
        - Compara ambos modelos mediante BIC.
        - Si BIC(2) < BIC(1), conserva los dos grupos.
        - Si no, devuelve un único grupo.
    
        Devuelve:
            averages: tensor con los promedios de cada grupo.
            labels: etiqueta de cada partícula (0 o, si hay división, 0/1).
        """
    
        import math
        import torch
    
        device = X.device
        image_device = Im_tensor.device
        image_dtype = Im_tensor.dtype
    
        N = Im_tensor.shape[0]
    
        if N == 0:
            raise ValueError("No hay partículas en Im_tensor.")
    
        if N != X.shape[0]:
            raise ValueError("Im_tensor y X deben contener el mismo número de partículas.")
    
        if num_iters < 1:
            raise ValueError("num_iters debe ser mayor que 0.")
    
        if n_init < 1:
            raise ValueError("n_init debe ser mayor que 0.")
    
        # Número de dimensiones PCA, manteniendo tu formato original.
        d = eigvect[0].shape[1]
    
        # Preparar las características PCA.
        features = X.reshape(N, -1)[:, :d].to(
            device=device,
            dtype=torch.float32
        )
    
        if not torch.isfinite(features).all():
            raise ValueError("X contiene valores NaN o infinitos.")
    
        # Con una sola partícula no se puede dividir.
        if N < 2:
            labels = torch.zeros(N, dtype=torch.long, device=image_device)
            averages = Im_tensor.float().mean(dim=0, keepdim=True)
            return averages, labels
    
        # Evitar problemas numéricos.
        eps = 1e-6
        global_var = features.var(dim=0, unbiased=False).clamp_min(eps)
        variance_floor = (global_var * 1e-6).clamp_min(eps)
    
        def fit_gmm(K):
            """
            GMM con covarianzas diagonales y algoritmo EM.
            Devuelve el modelo con mayor log-verosimilitud.
            """
    
            best_loglik = -float("inf")
            best_labels = None
    
            for _ in range(n_init):
    
                # Inicialización de medias mediante selección de muestras.
                indices = [torch.randint(N, (1,), device=device).item()]
    
                for _k in range(1, K):
                    current_means = features[indices]
                    distances = torch.cdist(
                        features,
                        current_means
                    ).min(dim=1).values
    
                    distances[indices] = 0
                    probs = distances.square()
    
                    if probs.sum() <= eps:
                        remaining = torch.ones(N, device=device, dtype=torch.bool)
                        remaining[indices] = False
                        candidates = torch.where(remaining)[0]
                        if len(candidates) == 0:
                            break
                        new_index = candidates[0].item()
                    else:
                        new_index = torch.multinomial(probs, 1).item()
    
                    indices.append(new_index)
    
                if len(indices) != K:
                    continue
    
                means = features[indices].clone()
                variances = global_var.unsqueeze(0).repeat(K, 1).clone()
                weights = torch.full(
                    (K,), 1.0 / K, device=device
                )
    
                for _iteration in range(num_iters):
    
                    # E-step: probabilidades de pertenencia.
                    log_prob = (
                        -0.5 * (
                            torch.log(2 * math.pi * variances)
                            + (features[:, None, :] - means[None, :, :]).square()
                            / variances[None, :, :]
                        ).sum(dim=2)
                        + torch.log(weights.clamp_min(eps))[None, :]
                    )
    
                    log_norm = torch.logsumexp(log_prob, dim=1)
                    responsibilities = torch.exp(
                        log_prob - log_norm[:, None]
                    )
    
                    # M-step: actualizar parámetros.
                    Nk = responsibilities.sum(dim=0).clamp_min(eps)
    
                    weights = Nk / N
    
                    means = (
                        responsibilities.T @ features
                    ) / Nk[:, None]
    
                    diff = features[:, None, :] - means[None, :, :]
    
                    variances = (
                        responsibilities[:, :, None] * diff.square()
                    ).sum(dim=0) / Nk[:, None]
    
                    variances = torch.maximum(
                        variances,
                        variance_floor[None, :]
                    )
    
                # Calcular la log-verosimilitud final.
                log_prob = (
                    -0.5 * (
                        torch.log(2 * math.pi * variances)
                        + (features[:, None, :] - means[None, :, :]).square()
                        / variances[None, :, :]
                    ).sum(dim=2)
                    + torch.log(weights.clamp_min(eps))[None, :]
                )
    
                loglik = torch.logsumexp(log_prob, dim=1).sum().item()
    
                if loglik > best_loglik:
                    best_loglik = loglik
                    best_labels = log_prob.argmax(dim=1)
    
            if best_labels is None:
                raise RuntimeError("No se pudo ajustar el modelo GMM.")
    
            # Número de parámetros de un GMM diagonal:
            # medias + varianzas + pesos.
            n_params = K * (2 * d) + (K - 1)
    
            bic = -2.0 * best_loglik + n_params * math.log(N)
    
            return bic, best_labels
    
        # Comparar el modelo de una población con el de dos poblaciones.
        bic_1, labels_1 = fit_gmm(1)
        bic_2, labels_2 = fit_gmm(2)
    
        # Dividir solamente si el modelo de dos grupos está mejor justificado.
        if bic_2 + bic_margin < bic_1:
            labels = labels_2
        else:
            labels = labels_1
    
        # Renumerar etiquetas para que sean consecutivas.
        unique_labels = torch.unique(labels)
        labels = torch.stack([
            (labels == label).long() * i
            for i, label in enumerate(unique_labels)
        ]).sum(dim=0)
    
        n_clusters = len(unique_labels)
    
        # Calcular los promedios de las imágenes de cada grupo.
        images = Im_tensor.to(dtype=torch.float32)
        averages = []
    
        for k in range(n_clusters):
            mask = labels == k
            group_images = images[mask.to(image_device)]
    
            averages.append(group_images.mean(dim=0))
    
        averages = torch.stack(averages)
    
        # Guardar información para inspeccionar el resultado.
        self.cluster_sizes_ = torch.bincount(
            labels, minlength=n_clusters
        ).to(image_device)
    
        self.bic_1_ = bic_1
        self.bic_2_ = bic_2
        self.n_clusters_ = n_clusters
    
        labels = labels.to(image_device)
    
        if verbose:
            print(f"BIC (1 grupo): {bic_1:.2f}")
            print(f"BIC (2 grupos): {bic_2:.2f}")
            print(f"Grupos seleccionados: {n_clusters}")
            print(f"Tamaño de los grupos: {self.cluster_sizes_.tolist()}")
    
        return averages.to(dtype=torch.float32), labels
    
    
    @torch.no_grad()
    def split_score(self, newProj, min_ratio=3.0, min_n=20, edge_factor=1.1):
        """
        newProj: lista de K tensores (n_k, D) o None (proyecciones PCA por clase).
        Devuelve:
            scores: (K,) exceso de varianza por clase (0 si no hay estructura o no hay datos suficientes)
            axes:   (K, D) eje principal de cada clase (ceros si no válida)
        """
        K = len(newProj)
        ref = next((P for P in newProj if P is not None), None)
        if ref is None:
            return None, None
        dev, D = ref.device, ref.shape[1]

        scores = torch.zeros(K, device=dev)
        axes = torch.zeros(K, D, device=dev)

        # clases con datos suficientes para estimar una covarianza DxD
        idx = [k for k, P in enumerate(newProj)
               if P is not None and P.shape[0] >= max(min_n, min_ratio * D)]
        if not idx:
            return scores, axes

        covs, ns = [], []
        for k in idx:
            P = newProj[k].float()
            Pc = P - P.mean(0, keepdim=True)
            covs.append(Pc.T @ Pc)
            ns.append(P.shape[0])

        n = torch.tensor(ns, device=dev, dtype=torch.float32)
        C = torch.stack(covs) / (n - 1).view(-1, 1, 1)            # (V, D, D)

        ev, evec = torch.linalg.eigh(C)                           # una sola llamada batched
        top = ev[:, -1]                                           # autovalor mayor
        ax = evec[:, :, -1]                                       # su eje

        # suelo de ruido: mediana de autovalores (corrección por D/n) y borde de Marchenko-Pastur
        gamma = D / n
        sigma2 = ev.median(dim=1).values / (1.0 - gamma / 3.0)
        lam_plus = edge_factor * sigma2 * (1.0 + gamma.sqrt()) ** 2

        sc = n * (top - lam_plus).clamp(min=0)

        idx_t = torch.tensor(idx, device=dev)
        scores[idx_t] = sc
        axes[idx_t] = ax
        return scores, axes
    
    
    @torch.no_grad()
    def _otsu_cut_1d(self, t, min_frac=0.1):
        """Corte 1D que maximiza la varianza entre grupos. Devuelve labels 0/1 o None."""
        n = t.numel()
        ts, order = torch.sort(t)
        csum = torch.cumsum(ts, 0)
        total = csum[-1]
        k = torch.arange(1, n, device=t.device, dtype=ts.dtype)   # tamaño del grupo izquierdo
        m1 = csum[:-1] / k
        m2 = (total - csum[:-1]) / (n - k)
        between = k * (n - k) * (m1 - m2) ** 2

        lo = max(int(min_frac * n), 2)
        valid = (k >= lo) & (k <= n - lo)
        if not valid.any():
            return None
        between = torch.where(valid, between, torch.full_like(between, -1.0))

        kbest = int(between.argmax()) + 1
        labels = torch.zeros(n, dtype=torch.long, device=t.device)
        labels[order[kbest:]] = 1
        return labels
    

    def determine_batches(self, free_memory, dim):
        
        if free_memory < 13: #test with 6Gb GPU
            if dim <= 64:
                expBatchSize = 30000 
                expBatchSize2 = 30000
                numFirstBatch = 1
                initClBatch = 30000
            elif dim <= 128:
                expBatchSize = 6000 
                expBatchSize2 = 9000
                numFirstBatch = 5
                initClBatch = 15000
            elif dim <= 256:
                expBatchSize = 1000 
                expBatchSize2 = 2000
                numFirstBatch = 20
                initClBatch = 15000
                
        elif free_memory >= 13 and free_memory < 21: #test with 15Gb GPU
            if dim <= 64:
                expBatchSize = 40000 
                expBatchSize2 = 50000
                numFirstBatch = 2
                initClBatch = 80000
            elif dim <= 128:
                expBatchSize = 15000 
                expBatchSize2 = 20000
                # expBatchSize2 = 30000
                # numFirstBatch = 5
                numFirstBatch = 4
                initClBatch = 50000
            elif dim <= 256:
                expBatchSize = 5000 
                expBatchSize2 = 6000
                numFirstBatch = 4 
                initClBatch = 15000 
                
        elif free_memory >= 21 and free_memory < 45: #test with 23Gb GPU
            if dim <= 64:
                expBatchSize = 50000 
                expBatchSize2 = 60000
                numFirstBatch = 2
                initClBatch = 100000
            elif dim <= 128:
                expBatchSize = 25000 
                expBatchSize2 = 30000
                numFirstBatch = 3
                initClBatch = 100000
            elif dim <= 256:
                expBatchSize = 6000 
                expBatchSize2 = 9000
                numFirstBatch = 6 
                initClBatch = 20000
        else:  #test with 49Gb GPU
            if dim <= 64:
                expBatchSize = 50000 
                expBatchSize2 = 60000
                numFirstBatch = 2
                initClBatch = 100000
            elif dim <= 128:
                expBatchSize = 50000 
                expBatchSize2 = 60000
                numFirstBatch = 2
                initClBatch = 100000
            elif dim <= 256:
                expBatchSize = 15000 
                expBatchSize2 = 20000
                numFirstBatch = 5 
                initClBatch = 30000
                
                
        return(expBatchSize, expBatchSize2, numFirstBatch, initClBatch)
    
    
    def apply_jitter_annealing(self, min_val, max_val, step, iter, max_iter, 
                           max_range_jitter=0.1, max_step_jitter=0.2):

        # Factor de annealing: empieza en 1 y decae linealmente a 0
        factor = max(0, 1 - iter / max_iter)
    
        # Jitter proporcional al factor
        range_jitter = factor * max_range_jitter
        step_jitter = factor * max_step_jitter
    
        min_j = min_val + random.uniform(-abs(min_val) * range_jitter, abs(min_val) * range_jitter)
        max_j = max_val + random.uniform(-abs(max_val) * range_jitter, abs(max_val) * range_jitter)
        step_j = step + random.uniform(-abs(step) * step_jitter, abs(step) * step_jitter)
        
        return min_j, max_j, max(step_j, 1)  # Step mínimo 1
    
       
    
    def determine_ROTandSHIFT(self, iter, mode, dim):
        
        if dim >= 200:   s, final = [6, 4, 4, 2, 2], 6
        elif dim >= 100: s, final = [5, 4, 4, 2, 2], 6
        else:            s, final = [3, 3, 2, 2, 1], 4
    
        if mode == "create_classes":
            max_s10 = math.ceil((dim * 0.10) / s[0]) * s[0]
            max_s10_f2 = math.ceil((dim * 0.10) / s[1]) * s[1] 
            limit_f3 = 8 if dim < 100 else 12
            max_iter = 18
            
            schedule = [
                (4,  (-180, 180, 10), (-max_s10, max_s10 + s[0], s[0])),
                (7,  (-180, 180, 8),  (-max_s10_f2, max_s10_f2 + s[1], s[1])), 
                (10, (-180, 180, 6),  (-limit_f3, limit_f3 + s[2], s[2])),
                (13, (-90, 94, 4),    (-8, 8 + s[3], s[3])),
                (18, (-90, 92, 2),    (-final, final + s[4], s[4]))
            ]
            
            res_ang, res_shift = schedule[-1][1], schedule[-1][2]
            for it_lim, a_p, s_p in schedule:
                if iter < it_lim:
                    res_ang, res_shift = a_p, s_p
                    break
            ang = self.apply_jitter_annealing(*res_ang, iter, max_iter)
            shiftMove = self.apply_jitter_annealing(*res_shift, iter, max_iter)
    
        else:
            max_s10 = math.ceil((dim * 0.10) / s[2]) * s[2]
            schedule = [
                (1, (-180, 180, 6), (-max_s10, max_s10 + s[2], s[2])),
                (2, (-180, 180, 4), (-8, 8 + s[3], s[3])),
                (3, (-90, 92, 2),   (-final, final + s[4], s[4]))
            ]
            
            ang, shiftMove = schedule[-1][1], schedule[-1][2]
            for it_lim, a_v, s_v in schedule:
                if iter < it_lim:
                    ang, shiftMove = a_v, s_v
                    break
           
        vectorRot, vectorshift = self.setRotAndShift(ang, shiftMove)
        return (vectorRot, vectorshift)
        