#!/usr/bin/env python3
"""/***************************************************************************
 *
 * Authors:    Erney Ramirez-Aportela
 *
  ***************************************************************************/
"""

"""
Estrategia para las primeras iteraciones de BnBgpu.create_classes:
 
  1. Marcar partículas malas (no encajan con ningún average, o energía anómala)
     ANTES de dividir, para que los scores de split midan estructura y no basura.
  2. Dividir las clases buenas con mayor exceso de varianza.
  3. Con los huecos que queden (más una pequeña reserva) crear clases basura
     sembradas con las partículas marcadas.
  4. Al final de la iteración, cluster de averages casi idénticos
     (clases basura y recién divididas protegidas).
 
"""

import numpy as np
import torch
 
 
class Split:
    
    verbose = True      # imprime diagnóstico de splits, clases basura y merges
    cluster_lowpass = 14.0   # Å: paso bajo con el que se comparan averages (cluster y filtro de splits)
    split_dims = 100    # nº de componentes PCA (las primeras) usadas para decidir y hacer splits.
                        # Asume cvecs ordenado por autovalor decreciente.
 
    # ------------------------------------------------------------------
    # Estadística robusta
    # ------------------------------------------------------------------
    @torch.no_grad()
    def robust_outliers(self, x, k=3.5, side="high"):
        """True donde x es atípico respecto a la mediana/MAD de x."""
        x = x.float()
        fin = torch.isfinite(x)
        if int(fin.sum()) < 20:
            return ~fin
        xf = x[fin]
        med = xf.median()
        mad = 1.4826 * (xf - med).abs().median() + 1e-8
        z = (x - med) / mad
        out = (z > k) if side == "high" else (z.abs() > k)
        return out | ~fin
 
    # ------------------------------------------------------------------
    # Partículas malas
    # ------------------------------------------------------------------
    @torch.no_grad()
    def flag_junk_particles(self, dist, proj, ref_mask=None,
                            k_dist=3.5, max_frac=0.15, k_norm=4.0, top_frac=None):
        """
        dist: (B,) distancia (matching normalizado) al mejor average.
        proj: (B,D) proyección PCA SIN normalizar de la partícula.
        ref_mask: partículas usadas para estimar mediana/MAD de dist
                  (se excluyen las que ya están en clases basura).
 
        Marca como mala una partícula si:
          - su distancia es un atípico por la derecha (no encaja con nadie),
            con un tope de max_frac del lote, o
          - la energía de su proyección es anómala por arriba o por abajo
            (hielo, carbono, agregados, partículas vacías). El matching
            normalizado ignora la energía, por eso se mira aparte.
 
        Si top_frac no es None (modo relleno de huecos) no se usa umbral estadístico: se toman
        las top_frac peores partículas por distancia (más las anomalías de energía).
        """
        dist = torch.nan_to_num(dist.float(), nan=1e9, posinf=1e9)
        norm = proj.float().norm(dim=1).clamp_min(1e-8)
 
        if ref_mask is None or int(ref_mask.sum()) < 20:
            ref_mask = torch.ones_like(dist, dtype=torch.bool)
        d_ref = dist[ref_mask]
 
        med = d_ref.median()
        mad = 1.4826 * (d_ref - med).abs().median() + 1e-8
        if top_frac is not None:
            thr = torch.quantile(d_ref, 1.0 - top_frac)
        else:
            thr = med + k_dist * mad
            if max_frac is not None:
                thr = torch.maximum(thr, torch.quantile(d_ref, 1.0 - max_frac))
 
        junk = dist >= thr
        junk |= self.robust_outliers(norm.log(), k=k_norm, side="both")
        return junk
 
    @torch.no_grad()
    def seed_junk_classes(self, newCL, pool_imgs, pool_proj, cvecs, slots,
                          min_per_class=50):
        """Reparte el pool de partículas malas en las clases basura (k-means en PCA)."""
        if not slots or not pool_imgs:
            return []
 
        Pi = torch.cat(pool_imgs)
        Pp = torch.cat(pool_proj).float()
        Pp = Pp / Pp.norm(dim=1, keepdim=True).clamp_min(1e-8)   # misma métrica que el matching
        N = Pi.shape[0]
 
        m = min(len(slots), N // min_per_class)
        if m < 1:
            return []
 
        if m == 1:
            lab = torch.zeros(N, dtype=torch.long, device=Pi.device)
        else:
            _, lab = self.kmeans_pytorch_for_averages(Pi, Pp, cvecs, num_clusters=m)
 
        used = []
        for k in range(m):
            sel = lab == k
            if sel.any():
                newCL[slots[k]] = Pi[sel]
                used.append(slots[k])
        return used
 
    @torch.no_grad()
    def make_junk_classes(self, pool_imgs, pool_proj, cvecs, n_new, sampling, min_per_class=50):
        """
        Crea hasta n_new clases basura directamente como averages (k-means del pool en el espacio PCA
        normalizado) con el mismo filtrado que el resto de clases. Se usa tras el cluster, cuando ya se
        sabe cuántos huecos quedan. Devuelve (averages (m,H,W), tamaños (m,)) o (None, None).
        """
        if not pool_imgs:
            return None, None
        Pi = torch.cat(pool_imgs)
        Pp = torch.cat(pool_proj).float()
        Pp = Pp / Pp.norm(dim=1, keepdim=True).clamp_min(1e-8)
        N = Pi.shape[0]
 
        m = min(n_new, N // min_per_class)
        if m < 1:
            return None, None
 
        if m == 1:
            lab = torch.zeros(N, dtype=torch.long, device=Pi.device)
        else:
            _, lab = self.kmeans_pytorch_for_averages(Pi, Pp, cvecs, num_clusters=m)
 
        groups = [Pi[lab == k] for k in range(m) if bool((lab == k).any())]
        if not groups:
            return None, None
 
        avg = torch.stack([g.mean(dim=0) for g in groups])
        res = self.frc_resolution_tensor(groups, sampling, fallback_res=50, rcut=50)
        avg = self.gaussian_lowpass_filter_2D_adaptive(avg, res, sampling)
        avg = self.highpass_cosine_sharpen(avg, res, sampling, factorR=None)
        avg = avg * self.create_circular_mask(avg)
        sizes = torch.tensor([g.shape[0] for g in groups], device=avg.device)
        return avg, sizes
 
    @torch.no_grad()
    def split_children_similarity(self, items, sampling, lowpass=None):
        """
        items: lista de (imágenes (n,H,W), labels (n,) con 0/1) de cada split propuesto.
        Devuelve (len(items),) con la similitud entre las dos hijas, calculada con la MISMA medida que usa el
        cluster de averages (correlación polar, invariante a giro y shift). Si dos hijas son casi iguales con esa
        medida, el cluster las volverá a juntar, así que el split no aporta nada.
        """
        # Ajusta la ruta al fichero donde guardes TwoDClassAverageClusterer
        from xmippPyModules.classifyPcaFuntion.clusterer import Clusterer
 
        if lowpass is None:
            lowpass = self.cluster_lowpass
        avgs = []
        for imgs, labels in items:
            avgs.append(imgs[labels == 0].mean(dim=0))
            avgs.append(imgs[labels == 1].mean(dim=0))
        avgs = torch.stack(avgs)
 
        clusterer = Clusterer(threshold=0.93, device=avgs.device,
                                              apix=sampling, lowpass=lowpass)
        clusterer.fit(avgs)
        sim = torch.as_tensor(clusterer.similarity_)
        idx = torch.arange(len(items))
        return sim[2 * idx, 2 * idx + 1]
 
    @torch.no_grad()
    def _averages_from_groups(self, groups, sampling):
        """Average de cada grupo de imágenes con el mismo filtrado que el resto de clases."""
        avg = torch.stack([g.mean(dim=0) for g in groups])
        res = self.frc_resolution_tensor(groups, sampling, fallback_res=50, rcut=50)
        avg = self.gaussian_lowpass_filter_2D_adaptive(avg, res, sampling)
        avg = self.highpass_cosine_sharpen(avg, res, sampling, factorR=None)
        return avg * self.create_circular_mask(avg)
 
    @torch.no_grad()
    def fill_by_population(self, clk, sizes, junk_flags, slot_of, newCL, newProj, n_need, sampling,
                           min_child=100, min_frac=0.3):
        """
        Rellena huecos dividiendo en dos las clases más pobladas (k-means en el subespacio con señal,
        cortes equilibrados), sin exigir exceso de varianza. Cada clase se divide como mucho una vez y cada
        hija debe tener al menos min_child partículas. Devuelve (clk, sizes, junk_flags, slot_of, n_creadas).
 
        Estas clases NO son estructuras distintas: son un muestreo más fino de la variación de la clase.
        Se crean en la última iteración con huecos, tras el cluster, para que no se deshagan.
        """
        cand = torch.where((slot_of >= 0) & ~junk_flags & (sizes >= 2 * min_child))[0]
        if cand.numel() == 0:
            return clk, sizes, junk_flags, slot_of, 0
        cand = cand[torch.argsort(sizes[cand], descending=True)]
 
        rows, groups = [], []
        for r in cand.tolist():
            if len(rows) >= n_need:
                break
            s = int(slot_of[r])
            P = newProj[s]
            if P is None or P.shape[0] != newCL[s].shape[0]:
                continue
            labels = self._split_labels(P, min_frac=min_frac)
            if labels is None:
                continue
            A, B = newCL[s][labels == 0], newCL[s][labels == 1]
            if min(A.shape[0], B.shape[0]) < min_child:
                continue
            rows.append(r)
            groups += [A, B]
 
        if not rows:
            return clk, sizes, junk_flags, slot_of, 0
 
        m = len(rows)
        avg = self._averages_from_groups(groups, sampling)            # (2m,H,W): A0,B0,A1,B1,...
        g_sizes = torch.tensor([g.shape[0] for g in groups], device=sizes.device, dtype=sizes.dtype)
        a_rows = torch.tensor(rows, device=clk.device)
 
        clk[a_rows] = avg[0::2]                                       # la hija A sustituye a la clase
        sizes[a_rows] = g_sizes[0::2]
        clk = torch.cat([clk, avg[1::2]])                             # la hija B es una clase nueva
        sizes = torch.cat([sizes, g_sizes[1::2]])
        junk_flags = torch.cat([junk_flags, torch.zeros(m, dtype=torch.bool, device=junk_flags.device)])
        slot_of = torch.cat([slot_of, torch.full((m,), -1, dtype=slot_of.dtype, device=slot_of.device)])
        return clk, sizes, junk_flags, slot_of, m
 
    @torch.no_grad()
    def route_junk(self, matches, proj_raw, cl, freqBn, coef, cvecs,
                   k_dist=3.5, max_frac=0.15, k_norm=4.0):
        """
        Reasigna a clases basura las partículas malas que el matching mandó a una
        clase buena. Se llama justo después del matching y antes de actualizar
        clases / alinear partículas. Modifica `matches` in situ:
          - columna 1 (clase): clase basura con centroide PCA más cercano (coseno)
          - columnas 3 y 4 (rotación, índice de shift): 0, para no alinear ruido
        proj_raw: (N,D) proyecciones PCA SIN normalizar, mismas filas que matches.
        Devuelve el número de partículas movidas.
        """
        junk_cls = getattr(self, 'junk_cls', None)
        if junk_cls is None or junk_cls.numel() != cl.shape[0] or not bool(junk_cls.any()):
            return 0
        if proj_raw.shape[0] != matches.shape[0]:
            return 0
 
        jidx = torch.where(junk_cls)[0]
        labels = matches[:, 1].long()
        in_junk = junk_cls[labels]
 
        flag = self.flag_junk_particles(matches[:, 2], proj_raw, ref_mask=~in_junk,
                                        k_dist=k_dist, max_frac=max_frac, k_norm=k_norm)
        move = flag & ~in_junk
        n_move = int(move.sum())
        if n_move == 0:
            return 0
 
        cent = self.create_batchExp(cl[jidx], freqBn, coef, cvecs)[0].float()
        cent = cent / cent.norm(dim=1, keepdim=True).clamp_min(1e-8)
        x = proj_raw[move].float()
        x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)
        best = (x @ cent.T).argmax(dim=1)
 
        matches[move, 1] = jidx[best].to(matches.dtype)
        matches[move, 3] = 0
        matches[move, 4] = 0
        return n_move
 
    # ------------------------------------------------------------------
    # Split por exceso de varianza
    # ------------------------------------------------------------------
    @torch.no_grad()
    def split_score(self, newProj, min_ratio=3.0, min_n=20, edge_factor=1.1):
        """
        newProj: lista de K tensores (n_k, D) o None (proyecciones PCA por clase).
        Las proyecciones se normalizan a norma 1, igual que en el matching;
        si no, el eje de mayor varianza sería la variación de contraste.
        Devuelve scores (K,) y ejes (K,D).
        """
        K = len(newProj)
        ref = next((P for P in newProj if P is not None), None)
        if ref is None:
            return None, None
        dev = ref.device
        D = min(ref.shape[1], self.split_dims)      # solo las primeras componentes: el resto es ruido
 
        scores = torch.zeros(K, device=dev)
        axes = torch.zeros(K, D, device=dev)
 
        idx = [k for k, P in enumerate(newProj)
               if P is not None and P.shape[0] >= max(min_n, min_ratio * D)]
        if not idx:
            return scores, axes
 
        covs, ns = [], []
        for k in idx:
            P = newProj[k].float()[:, :D]
            P = P / P.norm(dim=1, keepdim=True).clamp_min(1e-8)
            Pc = P - P.mean(0, keepdim=True)
            covs.append(Pc.T @ Pc)
            ns.append(P.shape[0])
 
        n = torch.tensor(ns, device=dev, dtype=torch.float32)
        C = torch.stack(covs) / (n - 1).view(-1, 1, 1)
 
        ev, evec = torch.linalg.eigh(C)                 # una sola llamada batched
        top = ev[:, -1]
        ax = evec[:, :, -1]
 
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
        k = torch.arange(1, n, device=t.device, dtype=ts.dtype)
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
 
    @torch.no_grad()
    def _lloyd2(self, Z, labels, iters, lo):
        """Refina un corte en 2 con iteraciones de Lloyd; se detiene si un grupo baja de lo o no cambia."""
        n = Z.shape[0]
        for _ in range(iters):
            cent = torch.stack([Z[labels == 0].mean(0), Z[labels == 1].mean(0)])
            new = torch.cdist(Z, cent).argmin(dim=1)
            c1 = int(new.sum())
            if c1 < lo or n - c1 < lo or bool((new == labels).all()):
                break
            labels = new
        return labels

    @torch.no_grad()
    def _split_labels(self, P, edge_factor=1.1, max_dims=5, min_frac=0.1, iters=20, n_init=4):
        P = P.float()[:, :self.split_dims]
        P = P / P.norm(dim=1, keepdim=True).clamp_min(1e-8)
        n, D = P.shape
        Pc = P - P.mean(0, keepdim=True)
        ev, evec = torch.linalg.eigh(Pc.T @ Pc / (n - 1))
        ev, evec = ev.flip(0), evec.flip(1)

        gamma = D / n
        sigma2 = ev.median() / (1.0 - gamma / 3.0)
        lam_plus = edge_factor * sigma2 * (1.0 + gamma ** 0.5) ** 2

        m = max(1, min(int((ev > lam_plus).sum()), max_dims))
        Z = Pc @ evec[:, :m]
        lo = max(int(min_frac * n), 2)

        cands = []
        lab = self._otsu_cut_1d(Z[:, 0], min_frac)                  # (a) óptimo exacto en 1D
        if lab is not None:
            cands.append(self._lloyd2(Z, lab, iters, lo))
        for _ in range(n_init):                                     # (b) tu k-means, varios reinicios
            cands.append(self.kmeans(Z, num_clusters=2, num_iters=iters))

        cands = [l for l in cands if lo <= int(l.sum()) <= n - lo]  # ambos grupos con tamaño mínimo
        if not cands:
            return None

        def sse(l):
            c = torch.stack([Z[l == 0].mean(0), Z[l == 1].mean(0)])
            return float((Z - c[l]).square().sum())

        return min(cands, key=sse)
    
    
    @torch.no_grad()
    def kmeans(self, X, num_clusters, num_iters=25, verbose=False):
    
        X = X.reshape(X.shape[0], -1).float()
        N, D = X.shape
        device = X.device
    
        if N == 0:
            raise ValueError("X no contiene datos.")
    
        if num_clusters < 1 or num_clusters > N:
            raise ValueError("num_clusters debe estar entre 1 y N.")
    
        # K-means++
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
                next_idx = torch.randint(N, (1,), device=device)
            else:
                next_idx = torch.multinomial(min_dist_sq / total, 1)
    
            centroids[k] = X[next_idx[0]]
    
        # Iteraciones K-means
        for it in range(num_iters):
    
            distances = torch.cdist(X, centroids)
            labels = distances.argmin(dim=1)
    
            counts = torch.bincount(labels, minlength=num_clusters)
    
            centroids_new = torch.zeros_like(centroids)
    
            centroids_new.scatter_add_(
                0,
                labels.unsqueeze(1).expand(-1, D),
                X
            )
    
            nonempty = counts > 0
    
            centroids_new[nonempty] /= counts[nonempty].unsqueeze(1)
    
            centroids[nonempty] = centroids_new[nonempty]
    
            if verbose:
                inertia = distances[
                    torch.arange(N, device=device), labels
                ].square().sum().item()
    
                print(f"Iter {it + 1:02d} inertia = {inertia:.2e}")
    
        distances = torch.cdist(X, centroids)
        labels = distances.argmin(dim=1)
    
        return labels
    
    @torch.no_grad()
    def split_half_reliability(self, S1, S2, n1, n2, radius_frac=0.85):
        """
        Fiabilidad de cada average: correlación (Pearson, dentro del disco) entre los averages de dos mitades
        aleatorias de sus partículas, corregida con Spearman-Brown para el average completo.
        Cerca de 1 = estructura coherente; cerca de 0 = ruido. Sirve para distinguir una clase basura de
        origen que contiene una vista real de una que de verdad es ruido.
        """
        a = S1 / n1.clamp(min=1).view(-1, 1, 1)
        b = S2 / n2.clamp(min=1).view(-1, 1, 1)
        K, h, w = a.shape
        c = h // 2
        yy, xx = torch.meshgrid(torch.arange(h, device=a.device) - c,
                                torch.arange(w, device=a.device) - c, indexing='ij')
        m = ((xx ** 2 + yy ** 2) <= (radius_frac * c) ** 2).to(a.dtype)
        cnt = m.sum()
        a = (a - (a * m).sum((1, 2), keepdim=True) / cnt) * m
        b = (b - (b * m).sum((1, 2), keepdim=True) / cnt) * m
        r = (a * b).sum((1, 2)) / (a.pow(2).sum((1, 2)).sqrt() * b.pow(2).sum((1, 2)).sqrt() + 1e-8)
        rel = (2 * r / (1 + r)).clamp(min=0.0, max=1.0)
        return torch.where((n1 < 2) | (n2 < 2), torch.zeros_like(rel), rel)
    
    