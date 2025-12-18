import os
import re
import ast
import copy
import gc
import warnings
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import uniform_filter, sobel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings('ignore')

class CFG:
    # Paths (请根据您的实际路径修改)
    BASE_PATH = r'I:\article1\article1_deep_revise'
    MAAS_OUTPUT_DIR = os.path.join(BASE_PATH, 'output_MAAS_Net_v4')
    
    # Constants
    NODATA_VALUE = -9999.0 
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Training Params
    CV_FOLDS = 5      
    EPOCHS = 1000      
    PATIENCE = 50     
    
    # Defaults (Overwritten by Script 02 results)
    DEFAULT_PARAMS = {
        'scales': [3, 9, 21],
        'arch': (256, 2),
        'lr': 1e-3,
        'batch_size': 128,
        'dropout': 0.2
    }
    
    # --- ABLATION CONFIGURATIONS ---
    # Defines the experimental logic for Fig 9 (and Fig 8a)
    EXPERIMENTS = [
        {'name': 'Full_MAAS',   'use_topo': True,  'use_sdaw': True,  'use_attn': True},
        {'name': 'No_Topology', 'use_topo': False, 'use_sdaw': True,  'use_attn': True},
        {'name': 'No_SDAW',     'use_topo': True,  'use_sdaw': False, 'use_attn': True},
        {'name': 'No_Attention','use_topo': True,  'use_sdaw': True,  'use_attn': False},
    ]

# --- Utilities ---
class EarlyStopping:
    def __init__(self, patience=7, delta=0):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model_state = copy.deepcopy(model.state_dict())
        elif val_loss > self.best_loss - self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.best_model_state = copy.deepcopy(model.state_dict())
            self.counter = 0

class IO:
    @staticmethod
    def load_optimized_params(region_name):
        file_path = os.path.join(CFG.MAAS_OUTPUT_DIR, region_name, f'optimization_result_{region_name}.txt')
        params = CFG.DEFAULT_PARAMS.copy()
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r') as f: content = f.read()
                full_params_match = re.search(r"Full Params: ({.*})", content)
                if full_params_match:
                    full_dict = ast.literal_eval(full_params_match.group(1))
                    params['scales'] = [full_dict['k_micro'], full_dict['k_meso'], full_dict['k_macro']]
                    params['arch'] = (full_dict['hidden_dim'], full_dict['n_blocks'])
                    params['lr'] = full_dict['lr']
                    params['batch_size'] = full_dict['batch_size']
                    params['dropout'] = full_dict['dropout']
            except: pass
        return params

    @staticmethod
    def save_tif(data, mask, meta, path):
        meta.update(dtype='float32', nodata=CFG.NODATA_VALUE, count=1, compress='lzw')
        out_img = np.full((meta['height'], meta['width']), CFG.NODATA_VALUE, dtype=np.float32)
        out_img[mask] = data[mask]
        with rasterio.open(path, 'w', **meta) as dst: dst.write(out_img, 1)

class GroupedImportanceEngine:
    """Calculates feature importance treating Base Models as a single group."""
    @staticmethod
    def calculate(model, X, y, scaler, feature_names, groups, n_repeats=5):
        model.eval()
        def get_score(data):
            data_sc = scaler.transform(data)
            tensor_x = torch.tensor(data_sc, dtype=torch.float32).to(CFG.DEVICE)
            with torch.no_grad(): pred = model(tensor_x).cpu().numpy()
            return r2_score(y, pred)

        base_score = get_score(X)
        importances = {}
        processed_indices = []
        
        # 1. Process Groups
        for grp_name, col_indices in groups.items():
            scores = []
            for _ in range(n_repeats):
                X_perm = X.copy()
                perm_idx = np.random.permutation(len(X))
                # Shuffle correlated columns together
                X_perm[:, col_indices] = X[perm_idx][:, col_indices]
                scores.append(get_score(X_perm))
            importances[grp_name] = base_score - np.mean(scores)
            processed_indices.extend(col_indices)
            
        # 2. Process Individual Features
        for i, name in enumerate(feature_names):
            if i in processed_indices: continue
            scores = []
            for _ in range(n_repeats):
                X_perm = X.copy()
                np.random.shuffle(X_perm[:, i])
                scores.append(get_score(X_perm))
            importances[name] = base_score - np.mean(scores)
        return importances

# --- Morphology Engine ---
class MorphologyEngine:
    @staticmethod
    def calculate_tri(img, k):
        mean = uniform_filter(img, size=k, mode='reflect')
        sq_mean = uniform_filter(img**2, size=k, mode='reflect')
        return np.sqrt(np.maximum(sq_mean - mean**2, 0))

    @staticmethod
    def calculate_gradient(img):
        sx = sobel(img, axis=0, mode='reflect')
        sy = sobel(img, axis=1, mode='reflect')
        return np.hypot(sx, sy)

    @staticmethod
    def calculate_anisotropy(img, k):
        sx = np.abs(sobel(img, axis=0, mode='reflect'))
        sy = np.abs(sobel(img, axis=1, mode='reflect'))
        sx_s = uniform_filter(sx, size=k, mode='reflect')
        sy_s = uniform_filter(sy, size=k, mode='reflect')
        return np.abs(sx_s - sy_s) / (sx_s + sy_s + 1e-9)

    @staticmethod
    def calculate_bpi(img, k):
        return img - uniform_filter(img, size=k, mode='reflect')

    @staticmethod
    def calculate_local_correlation(img1, img2, k):
        m1 = uniform_filter(img1, size=k)
        m2 = uniform_filter(img2, size=k)
        cov = uniform_filter(img1 * img2, size=k) - m1 * m2
        v1 = uniform_filter(img1**2, size=k) - m1**2
        v2 = uniform_filter(img2**2, size=k) - m2**2
        sd1 = np.sqrt(np.maximum(v1, 0)) + 1e-9
        sd2 = np.sqrt(np.maximum(v2, 0)) + 1e-9
        return cov / (sd1 * sd2)

    @staticmethod
    def extract_full_features(base_stack, scales, valid_mask):
        """
        Extracts ALL features. 
        Indices: 
        0:Micro_Var, 1:Meso_Rug, 2:Meso_Aniso, 3:Meso_Corr, 4:Macro_BPI, 5:Macro_Grad
        """
        k1, k2, k3 = scales
        topo_base = np.mean(base_stack, axis=0)
        uncertainty = np.std(base_stack, axis=0)
        
        def calc_and_mask(func, *args):
            res = func(*args)
            res[~valid_mask] = CFG.NODATA_VALUE
            return res[np.newaxis, ...]

        feats, names = [], []
        # Explicit Topology
        feats.append(calc_and_mask(MorphologyEngine.calculate_tri, topo_base, k1))
        names.append('Micro_Var')
        
        feats.append(calc_and_mask(MorphologyEngine.calculate_tri, topo_base, k2))
        names.append('Meso_Ruggedness')
        
        feats.append(calc_and_mask(MorphologyEngine.calculate_anisotropy, topo_base, k2))
        names.append('Meso_Anisotropy')
        
        feats.append(calc_and_mask(MorphologyEngine.calculate_local_correlation, base_stack[0], base_stack[2], k2))
        names.append('Meso_PhysData_Corr')
        
        feats.append(calc_and_mask(MorphologyEngine.calculate_bpi, topo_base, k3))
        names.append('Macro_BPI')
        
        grad = MorphologyEngine.calculate_gradient(topo_base)
        grad_smooth = uniform_filter(grad, size=k3)
        grad_smooth[~valid_mask] = CFG.NODATA_VALUE
        feats.append(grad_smooth[np.newaxis, ...])
        names.append('Macro_Gradient')
        
        # Proxy SDAW
        rug_for_sdaw = MorphologyEngine.calculate_tri(topo_base, k=9)
        unc_val = uncertainty[valid_mask]
        rug_val = rug_for_sdaw[valid_mask]
        
        sdaw_map = np.zeros_like(uncertainty)
        if len(unc_val) > 0:
            unc_norm = np.clip(uncertainty / (np.percentile(unc_val, 95) + 1e-9), 0, 1)
            rug_norm = np.clip(rug_for_sdaw / (np.percentile(rug_val, 95) + 1e-9), 0, 1)
            sdaw_map = unc_norm + rug_norm
        sdaw_map[~valid_mask] = CFG.NODATA_VALUE
        
        context = np.concatenate(feats, axis=0)
        return context, sdaw_map, names

# --- Data Loading (Full Logic) ---
class DataLoaderCombined:
    @staticmethod
    def load_all_data(img_name, params):
        """Loads both Training (OOF) and Inference (Full) data into memory."""
        region_dir = os.path.join(CFG.MAAS_OUTPUT_DIR, img_name)
        base_dir = os.path.join(region_dir, 'base_models')
        
        # --- 1. Training Data (Fold-Matched OOF) ---
        oof_path = os.path.join(base_dir, 'base_models_predictions.csv')
        if not os.path.exists(oof_path): return None
        df = pd.read_csv(oof_path).dropna(subset=['depth', 'SDAW_Total'])
        
        y = df['depth'].values.astype(np.float32)
        w = df['SDAW_Total'].values.astype(np.float32)
        rows = df['row'].values
        cols = df['col'].values
        fold_ids = df['fold_id'].values
        base_cols = ['LogLinear', 'RF', 'XGB', 'SVR']
        X_base_oof = df[base_cols].values.astype(np.float32)
        
        n_ctx = 6
        X_topo = np.zeros((len(df), n_ctx), dtype=np.float32)
        X_proxy = np.zeros((len(df), 1), dtype=np.float32)
        feat_names = []
        
        print("  > Constructing OOF Features (Training)...")
        for fid in np.unique(fold_ids):
            idx_mask = (fold_ids == fid)
            if not np.any(idx_mask): continue
            
            # Load OOF Maps specific to this fold
            maps = {}
            for m in base_cols:
                p = os.path.join(base_dir, f'map_{m}_Fold_{fid}.tif')
                if os.path.exists(p):
                    with rasterio.open(p) as src:
                        arr = src.read(1)
                        mask = (arr != src.nodata) & (~np.isnan(arr)) & (arr != CFG.NODATA_VALUE)
                        valid_mean = np.mean(arr[mask]) if np.any(mask) else 0.0
                        arr_filled = np.where(mask, arr, valid_mean)
                        maps[m] = arr_filled
            if len(maps) < 4: continue
            stack = np.stack([maps[m] for m in base_cols], axis=0)
            
            valid_mask_fold = (stack[0] != CFG.NODATA_VALUE)
            ctx, sdaw, names = MorphologyEngine.extract_full_features(stack, params['scales'], valid_mask_fold)
            if not feat_names: feat_names = names
            
            curr_rows, curr_cols = rows[idx_mask], cols[idx_mask]
            X_topo[idx_mask] = ctx[:, curr_rows, curr_cols].T
            X_proxy[idx_mask] = sdaw[curr_rows, curr_cols][:, np.newaxis]
            del stack, ctx, sdaw; gc.collect()
            
        # --- 2. Inference Data (Full Mean) ---
        print("  > Constructing Full Features (Inference)...")
        maps = {}
        meta, valid_mask = None, None
        for m in base_cols:
            p = os.path.join(base_dir, f'map_{m}_FULL.tif')
            if os.path.exists(p):
                with rasterio.open(p) as src:
                    arr = src.read(1)
                    mask = (arr != src.nodata) & (~np.isnan(arr)) & (arr != CFG.NODATA_VALUE)
                    valid_mean = np.mean(arr[mask]) if np.any(mask) else 0.0
                    arr_filled = np.where(mask, arr, valid_mean)
                    maps[m] = arr_filled
                    if meta is None: meta = src.meta.copy()
                    if valid_mask is None: valid_mask = mask
        
        stack_full = np.stack([maps[m] for m in base_cols], axis=0)
        ctx_full, sdaw_full, _ = MorphologyEngine.extract_full_features(stack_full, params['scales'], valid_mask)
        
        # --- [CRITICAL RESTORE] Save Feature Maps for Figure 4c ---
        IO.save_tif(ctx_full[1], valid_mask, meta.copy(), os.path.join(region_dir, 'Feat_Ruggedness.tif'))
        IO.save_tif(ctx_full[2], valid_mask, meta.copy(), os.path.join(region_dir, 'Feat_Anisotropy.tif'))
        IO.save_tif(ctx_full[3], valid_mask, meta.copy(), os.path.join(region_dir, 'Feat_Correlation.tif'))
        IO.save_tif(ctx_full[4], valid_mask, meta.copy(), os.path.join(region_dir, 'Feat_BPI.tif'))
        IO.save_tif(ctx_full[5], valid_mask, meta.copy(), os.path.join(region_dir, 'Feat_Gradient.tif'))
        IO.save_tif(sdaw_full, valid_mask, meta.copy(), os.path.join(region_dir, 'Feat_ProxySDAW.tif'))
        
        # Combine Training X
        X_train_full = np.hstack([X_base_oof, X_topo, X_proxy])
        
        # Combine Inference X (Flattened Valid Pixels Only)
        valid_pixels = valid_mask.flatten()
        full_stack = np.concatenate([stack_full, ctx_full, sdaw_full[np.newaxis, ...]], axis=0)
        del stack_full, ctx_full, sdaw_full; gc.collect()
        
        C, _, _ = full_stack.shape
        X_inf_flat = full_stack.reshape(C, -1).T
        X_inf_valid = X_inf_flat[valid_pixels]
        del full_stack, X_inf_flat; gc.collect()
        
        all_feat_names = base_cols + feat_names + ['Proxy_SDAW']
        
        return {
            'X_train': X_train_full, 'y_train': y, 'w_train': w, 'feat_names': all_feat_names,
            'X_inf': X_inf_valid, 'valid_mask': valid_mask, 'meta': meta,
            'oof_df': df
        }

# --- Networks ---
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, max(1, channel // reduction), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channel // reduction), channel, bias=False),
            nn.Sigmoid()
        )
        self.weights = None 
    def forward(self, x):
        b, c = x.size()
        w = self.fc(self.avg_pool(x.view(b, c, 1)).view(b, c))
        self.weights = w 
        return x * w

class MAASNet(nn.Module):
    """Full Model with Attention."""
    def __init__(self, input_dim, hidden_dim, num_blocks, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.Mish())
        self.layers = nn.ModuleList()
        for _ in range(num_blocks):
            self.layers.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.Mish(),
                nn.Dropout(dropout), SEBlock(hidden_dim)
            ))
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.stem(x)
        for l in self.layers: x = l(x) + x
        return self.head(x).squeeze()
        
    def get_attention_weights(self):
        weights_list = [l[-1].weights for l in self.layers if l[-1].weights is not None]
        return torch.stack(weights_list).mean(dim=0) if weights_list else None

class SimpleMLP(nn.Module):
    """Ablation Model: No Attention."""
    def __init__(self, input_dim, hidden_dim, num_blocks, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU())
        self.layers = nn.ModuleList()
        for _ in range(num_blocks):
            self.layers.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(),
                nn.Dropout(dropout)
            ))
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.stem(x)
        for l in self.layers: x = l(x) + x
        return self.head(x).squeeze()
    
    def get_attention_weights(self): return None

class MAASDataset(Dataset):
    def __init__(self, X, y=None, w=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None
        self.w = torch.tensor(w, dtype=torch.float32) if w is not None else torch.ones(len(X))
    def __len__(self): return len(self.X)
    def __getitem__(self, i): 
        return (self.X[i], self.y[i], self.w[i]) if self.y is not None else self.X[i]

# --- Experiment Logic ---
def run_experiment(exp_cfg, data, params, region_dir, img_name):
    exp_name = exp_cfg['name']
    print(f"\n  >> Running Experiment: {exp_name}")
    
    # 1. Feature Masking
    # X columns: [Base(4) | Topo(6) | Proxy(1)]
    feature_mask = np.ones(data['X_train'].shape[1], dtype=bool)
    if not exp_cfg['use_topo']:
        # Remove indices 4 to 9 (Topology)
        feature_mask[4:10] = False
        print("     [Config] Topology Features REMOVED")
        
    X_tr_exp = data['X_train'][:, feature_mask]
    X_inf_exp = data['X_inf'][:, feature_mask]
    
    # 2. Weight Reset
    w_tr_exp = data['w_train'].copy()
    if not exp_cfg['use_sdaw']:
        w_tr_exp[:] = 1.0
        print("     [Config] SDAW Weights RESET to 1.0")
        
    y = data['y_train']
    
    # 3. CV Loop
    kf = KFold(n_splits=CFG.CV_FOLDS, shuffle=True, random_state=CFG.SEED)
    fold_models, fold_scalers, oof_preds = [], [], np.zeros(len(y), dtype=np.float32)
    
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_tr_exp)):
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr_exp[tr_idx])
        X_val_sc = scaler.transform(X_tr_exp[val_idx])
        fold_scalers.append(scaler)
        
        ds_tr = MAASDataset(X_tr_sc, y[tr_idx], w_tr_exp[tr_idx])
        ds_val = MAASDataset(X_val_sc, y[val_idx], w_tr_exp[val_idx])
        
        if exp_cfg['use_attn']:
            model = MAASNet(X_tr_exp.shape[1], params['arch'][0], params['arch'][1], params['dropout']).to(CFG.DEVICE)
        else:
            model = SimpleMLP(X_tr_exp.shape[1], params['arch'][0], params['arch'][1], params['dropout']).to(CFG.DEVICE)
            
        optimizer = optim.Adam(model.parameters(), lr=params['lr'])
        stopper = EarlyStopping(patience=CFG.PATIENCE)
        
        dl_tr = DataLoader(ds_tr, batch_size=params['batch_size'], shuffle=True)
        dl_val = DataLoader(ds_val, batch_size=params['batch_size'], shuffle=False)
        
        for ep in range(CFG.EPOCHS):
            model.train()
            for bx, by, bw in dl_tr:
                bx, by, bw = bx.to(CFG.DEVICE), by.to(CFG.DEVICE), bw.to(CFG.DEVICE)
                optimizer.zero_grad()
                loss = torch.mean(bw * (model(bx) - by)**2)
                loss.backward()
                optimizer.step()
            
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for vx, vy, vw in dl_val:
                    vx, vy, vw = vx.to(CFG.DEVICE), vy.to(CFG.DEVICE), vw.to(CFG.DEVICE)
                    val_loss += torch.mean(vw * (model(vx) - vy)**2).item()
            stopper(val_loss/len(dl_val), model)
            if stopper.early_stop: break
            
        model.load_state_dict(stopper.best_model_state)
        fold_models.append(model)
        
        # OOF
        model.eval()
        fold_oof = []
        with torch.no_grad():
            for vx, _, _ in dl_val:
                fold_oof.append(model(vx.to(CFG.DEVICE)).cpu().numpy())
        oof_preds[val_idx] = np.concatenate(fold_oof)

    # 4. Inference & Save (Chunked)
    print(f"     [Inference] Generating Map...")
    accum_preds = np.zeros(len(X_inf_exp), dtype=np.float32)
    
    # Variables for Attention Analysis (Panel B)
    prox_sample = None
    att_base_sample = None
    att_topo_sample = None
    
    for i, (model, scaler) in enumerate(zip(fold_models, fold_scalers)):
        X_inf_sc = scaler.transform(X_inf_exp)
        dl_infer = DataLoader(MAASDataset(X_inf_sc), batch_size=params['batch_size']*8, shuffle=False)
        model.eval()
        fold_preds = []
        
        with torch.no_grad():
            for batch_idx, bx in enumerate(dl_infer):
                bx = bx.to(CFG.DEVICE)
                fold_preds.append(model(bx).cpu().numpy())
                
                # --- [CRITICAL MODIFICATION FOR FIG 8 PANEL B] ---
                # Attention Sampling (Fold 0, Full Model Only)
                # Sample the first ~25000 pixels (batches) to avoid OOM, but enough to see trends
                if exp_name == 'Full_MAAS' and i == 0 and batch_idx < 200:
                    # 1. Get Uncertainty (Proxy_SDAW is the last column)
                    # Note: Using scaled value for trend analysis is fine, or denormalize if needed.
                    batch_prox = bx[:, -1].cpu().numpy()
                    
                    # 2. Get Attention Weights
                    w = model.get_attention_weights() # shape: [Batch, 11]
                    
                    if w is not None:
                        w_np = w.cpu().numpy()
                        
                        # Indices in X: 
                        # Base Models: 0, 1, 2, 3
                        # Topo Features: 4, 5, 6, 7, 8, 9
                        
                        batch_att_base = np.mean(w_np[:, 0:4], axis=1) # Blue Line Data
                        batch_att_topo = np.mean(w_np[:, 4:10], axis=1) # Red Line Data
                        
                        # Accumulate
                        if prox_sample is None:
                            prox_sample = batch_prox
                            att_base_sample = batch_att_base
                            att_topo_sample = batch_att_topo
                        else:
                            prox_sample = np.concatenate([prox_sample, batch_prox])
                            att_base_sample = np.concatenate([att_base_sample, batch_att_base])
                            att_topo_sample = np.concatenate([att_topo_sample, batch_att_topo])
                # ---------------------------------------------------
                    
        accum_preds += np.concatenate(fold_preds)
        del X_inf_sc, dl_infer; gc.collect()

    final_preds = accum_preds / CFG.CV_FOLDS
    
    # Save Map
    H, W = data['meta']['height'], data['meta']['width']
    valid_pixels = data['valid_mask'].flatten()
    full_preds_flat = np.full(H*W, CFG.NODATA_VALUE, dtype=np.float32)
    full_preds_flat[valid_pixels] = final_preds
    IO.save_tif(full_preds_flat.reshape(H, W), data['valid_mask'], data['meta'].copy(), 
                os.path.join(region_dir, f'MAAS_{exp_name}_{img_name}.tif'))

    # [MODIFIED] Save Separated Attention CSV (Full Model Only)
    if exp_name == 'Full_MAAS' and prox_sample is not None:
        # Downsample to avoid huge CSVs (e.g., keep 5000 points)
        if len(prox_sample) > 5000:
            idx = np.random.choice(len(prox_sample), 5000, replace=False)
            prox_sample = prox_sample[idx]
            att_base_sample = att_base_sample[idx]
            att_topo_sample = att_topo_sample[idx]
            
        plot_dir = os.path.join(region_dir, 'plot_data')
        os.makedirs(plot_dir, exist_ok=True)
        
        # Save as 3 columns: X, Y_Base, Y_Topo
        pd.DataFrame({
            'Proxy_SDAW': prox_sample,
            'Attn_Base': att_base_sample,
            'Attn_Topo': att_topo_sample
        }).to_csv(os.path.join(plot_dir, 'attention_analysis.csv'), index=False)
        print(f"     [Output] Saved separated attention data for Fig 8b.")
    
    return ({
        'Experiment': exp_name,
        'Region': img_name,
        'R2': r2_score(y, oof_preds),
        'RMSE': np.sqrt(mean_squared_error(y, oof_preds)),
        'MAE': mean_absolute_error(y, oof_preds),
        'LE90': np.percentile(np.abs(y - oof_preds), 90)
    }, oof_preds)

def process_region(img_name):
    print(f"\n=== Processing Region: {img_name} ===")
    region_dir = os.path.join(CFG.MAAS_OUTPUT_DIR, img_name)
    params = IO.load_optimized_params(img_name)
    
    # Load ALL Data Once
    data = DataLoaderCombined.load_all_data(img_name, params)
    if data is None: return
    
    # ================= [FOR FIG 4b] =================
    plot_dir = os.path.join(region_dir, 'plot_data')
    os.makedirs(plot_dir, exist_ok=True)
    
    X_full = data['X_train']
    feat_names = data['feat_names']
    
    if len(X_full) > 5000:
        idx = np.random.choice(len(X_full), 5000, replace=False)
        X_sample = X_full[idx]
    else:
        X_sample = X_full
        
    # Save feature correlation sample
    df_feats = pd.DataFrame(X_sample, columns=feat_names)
    df_feats.to_csv(os.path.join(plot_dir, 'fig4_feature_correlation_sample.csv'), index=False)
    print(f"  [Output] Saved feature sample for Fig 4b: fig4_feature_correlation_sample.csv")

    # [FOR FIG 8a] Initialize OOF collection DataFrame
    predictions_df = data['oof_df'][['Longitude', 'Latitude', 'depth']].copy()

    # Run Ablation Loop
    all_metrics = []
    for exp_cfg in CFG.EXPERIMENTS:
        m, oof_preds_exp = run_experiment(exp_cfg, data, params, region_dir, img_name)
        all_metrics.append(m)
        predictions_df[exp_cfg['name']] = oof_preds_exp
        gc.collect(); torch.cuda.empty_cache()
    
    # Save Summary
    summary_df = pd.DataFrame(all_metrics)
    summary_df.to_csv(os.path.join(plot_dir, 'ablation_summary.csv'), index=False)
    
    # Save OOF predictions
    predictions_df.to_csv(os.path.join(plot_dir, 'ablation_oof_predictions.csv'), index=False)
    print("\n[SUCCESS] Saved ablation OOF predictions to CSV.")

    print("\n=== Ablation Summary ===")
    print(summary_df[['Experiment', 'R2', 'RMSE', 'LE90']])
    

if __name__ == '__main__':
    if not os.path.exists(CFG.MAAS_OUTPUT_DIR): exit()
    regions = [d for d in os.listdir(CFG.MAAS_OUTPUT_DIR) if os.path.isdir(os.path.join(CFG.MAAS_OUTPUT_DIR, d))]
    for reg in regions:
        try: process_region(reg)
        except Exception as e: 
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()