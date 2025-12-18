"""
MAAS-Net Script 01: Robust Base Layer & OOF Map Generation (v18.0)
==================================================================
Paper Title: Morphology-Aware Adaptive Stacking Network (MAAS-Net)
Module: 1. Base Model Training, OOF Prediction & Separation Strategy

Key Updates:
  - [Strict Leakage-Free]: Generates 5 separate OOF Maps per model for Script 03 training.
  - [Inference Quality]: Generates 1 Ensemble Mean Map per model for Script 03 inference.
  - [Optimization]: Uses incremental accumulation to save RAM. Removed STD map.
  
Author: MAAS-Net Team
"""

import os
import gc
import warnings
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
import joblib
from scipy.stats import gaussian_kde
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.base import clone
import xgboost as xgb
import optuna


warnings.filterwarnings('ignore')

# --- Configuration ---
class CFG:
    SEED = 42
    CV_SPLITS = 5
    NODATA_VALUE = -9999.0
    
    # --- SDAW Scientific Settings ---
    SDAW_ENABLED = True
    SDAW_CLIP_PERCENTILE = 98  # Clip top 2% extremes
    
    # Optimization Settings
    TUNE_SAMPLE_RATE = 0.5
    N_TRIALS = 40 # 40-50 is robust
    
    # Output Control
    # Saves both Fold-specific maps (for training) and Full mean map (for inference)
    SAVE_MAPS = True 

# --- IO & Utils ---
class IO:
    @staticmethod
    def load_data(img_path, pts_path):
        """
        Robust data loader with Statistical Background Suppression.
        """
        with rasterio.open(img_path) as src:
            arr = src.read()
            meta = src.meta.copy()
            gt = src.transform
            defined_nodata = src.nodata

        C, H, W = arr.shape
        
        # 1. Statistical Background Detection
        flat = arr[0].flatten()
        if flat.size > 1000000:
            sample = np.random.choice(flat, 1000000, replace=False)
        else:
            sample = flat
        vals, counts = np.unique(sample, return_counts=True)
        mode_val = vals[np.argmax(counts)]
        
        # 2. Construct Valid Mask
        is_invalid = np.isnan(arr[0]) | np.isinf(arr[0])
        is_bg = (arr[0] == mode_val)
        if defined_nodata is not None:
            is_bg = is_bg | (arr[0] == defined_nodata)
        valid_mask = (~is_bg) & (~is_invalid)
        
        # 3. Safe Casting
        arr = arr.astype(np.float32)
        for c in range(C):
            arr[c][~valid_mask] = 0.0
            
        # 4. Filter CSV Points
        df = pd.read_csv(pts_path)
        df = df.dropna(subset=['depth'])
        
        rows, cols = rowcol(gt, df.Longitude.values, df.Latitude.values)
        rows, cols = np.array(rows), np.array(cols)
        
        in_bounds = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
        valid_indices = np.where(in_bounds)[0]
        
        final_valid_idx = []
        for idx in valid_indices:
            r, c = rows[idx], cols[idx]
            if valid_mask[r, c]:
                final_valid_idx.append(idx)
        final_valid_idx = np.array(final_valid_idx)
        
        if len(final_valid_idx) == 0:
            return None, None, None, None

        df = df.iloc[final_valid_idx].reset_index(drop=True)
        df['row'] = rows[final_valid_idx]
        df['col'] = cols[final_valid_idx]
        
        return arr, valid_mask, df, meta

    @staticmethod
    def save_tif(data, mask, meta, path):
        full = np.full((meta['height'], meta['width']), CFG.NODATA_VALUE, dtype=np.float32)
        full[mask] = data
        meta.update(dtype='float32', nodata=CFG.NODATA_VALUE, count=1, compress='lzw')
        with rasterio.open(path, 'w', **meta) as dst:
            dst.write(full, 1)

# In Script 01_BaseModel_OOF.py

class SDAWEngine:
    @staticmethod
    def calculate_training_weights(X, y, coords_df):

        if not CFG.SDAW_ENABLED: 
            return np.ones(len(y), dtype=np.float32)
        
        print("    > Calculating Scientific SDAW v2.1 (Log-Damped Uncertainty) Weights...")
        try:
            # === STEP 1: Scarcity (based on Spatial Density) ===
            # This identifies points in sparsely sampled regions.
            xy = np.vstack([coords_df['Longitude'], coords_df['Latitude']])
            if xy.shape[1] > 20000:
                idx = np.random.choice(xy.shape[1], 20000, replace=False)
                kde = gaussian_kde(xy[:, idx])
            else:
                kde = gaussian_kde(xy)
            
            density = kde(xy)
            w_scarce = 1.0 / (density + 1e-12)

            print("      > Performing probe training for uncertainty assessment...")
            probe_models = {
                'LogLinear': Pipeline([('log', FunctionTransformer(np.log1p)), ('lr', LinearRegression())]),
                'RF': RandomForestRegressor(n_estimators=50, max_depth=8, n_jobs=-1, random_state=CFG.SEED),
                'XGB': xgb.XGBRegressor(n_estimators=100, max_depth=5, random_state=CFG.SEED, verbosity=0),
                'SVR': Pipeline([('nystroem', Nystroem(n_components=100, random_state=CFG.SEED)), ('ridge', Ridge())])
            }
            
            all_preds = []
            for name, model in probe_models.items():
                # A simple fit on all data is sufficient and fast for probing uncertainty.
                model.fit(X, y) 
                preds = model.predict(X)
                all_preds.append(preds)
            
            preds_stack = np.stack(all_preds, axis=1)
            uncertainty_metric = np.std(preds_stack, axis=1)
            w_diff = uncertainty_metric

            w_raw = w_scarce * w_diff

            w_damped = np.log1p(w_raw)
            w_normalized = w_damped / (np.mean(w_damped) + 1e-12)
            
            # 2. Clip the normalized weights to prevent the few remaining outliers
            #    from dominating the training process.
            clip_val = np.percentile(w_normalized, CFG.SDAW_CLIP_PERCENTILE)
            w_final = np.clip(w_normalized, 0.1, clip_val)
            
            print(f"      [SDAW v2.1 Stats] Final Mean: {w_final.mean():.2f}, Max (Clipped): {w_final.max():.2f}")
            
            # For analysis, it's good to save all components to the DataFrame
            coords_df['SDAW_Scarcity'] = w_scarce
            coords_df['SDAW_Uncertainty'] = w_diff
            coords_df['SDAW_Raw_Total'] = w_raw
            coords_df['SDAW_Damped'] = w_damped
            # The final column name should match what Script 02 expects, or you need to update Script 02
            # The original name was 'SDAW_Total', let's stick to that for compatibility.
            coords_df['SDAW_Total'] = w_final
            
            return w_final.astype(np.float32)
            
        except Exception as e:
            print(f"    [FATAL WARNING] SDAW v2.1 failed: {e}. Using weights=1.0 for all samples.")
            traceback.print_exc()
            return np.ones(len(y), dtype=np.float32)
class MetricEngine:
    @staticmethod
    def calculate(y_true, y_pred, model_name):
        valid = np.isfinite(y_true) & np.isfinite(y_pred)
        y_t, y_p = y_true[valid], y_pred[valid]
        if len(y_t) < 2: return {"Model": model_name, "R2": 0, "RMSE": 0, "MAE": 0, "LE90": 0, "Bias": 0}
        
        abs_err = np.abs(y_t - y_p)
        le90 = np.percentile(abs_err, 90)
        
        return {
            "Model": model_name,
            "R2": r2_score(y_t, y_p),
            "RMSE": np.sqrt(mean_squared_error(y_t, y_p)),
            "MAE": mean_absolute_error(y_t, y_p),
            "LE90": le90,
            "Bias": np.mean(y_p - y_t)
        }

class ModelFactory:
    @staticmethod
    def get_optimizer(name, X, y, weights):
        if len(y) > 5000:
            idx = np.random.choice(len(y), int(len(y) * CFG.TUNE_SAMPLE_RATE), replace=False)
            X_t, y_t, w_t = X[idx], y[idx], weights[idx]
        else:
            X_t, y_t, w_t = X, y, weights

        def objective(trial):
            if name == 'RF':
                p = {
                    'n_estimators': trial.suggest_int('n', 50, 200),
                    'max_depth': trial.suggest_int('d', 5, 25),
                    'min_samples_leaf': trial.suggest_int('l', 1, 5),
                    'max_features': trial.suggest_categorical('mf', ['sqrt', 'log2', None])
                }
                model = RandomForestRegressor(**p, n_jobs=4, random_state=CFG.SEED)
                
            elif name == 'XGB':
                p = {
                    'n_estimators': trial.suggest_int('n', 100, 500),
                    'learning_rate': trial.suggest_float('lr', 0.01, 0.2, log=True),
                    'max_depth': trial.suggest_int('d', 3, 9),
                    'subsample': trial.suggest_float('ss', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('cs', 0.6, 1.0),
                    'reg_alpha': trial.suggest_float('a', 1e-3, 10.0, log=True),
                    'reg_lambda': trial.suggest_float('l', 1e-3, 10.0, log=True),
                    'tree_method': 'hist', 'device': 'cpu'
                }
                model = xgb.XGBRegressor(**p, n_jobs=-1, random_state=CFG.SEED, verbosity=0)
                
            elif name == 'SVR':
                gamma = trial.suggest_float('g', 1e-4, 1e-1, log=True)
                alpha = trial.suggest_float('a', 1e-3, 10.0, log=True)
                n_components = trial.suggest_int('nc', 50, 400)
                # Explicit naming for sample_weight passing
                model = Pipeline([
                    ('nystroem', Nystroem(gamma=gamma, n_components=n_components, random_state=CFG.SEED)), 
                    ('ridge', Ridge(alpha=alpha))
                ])

            kf_trial = KFold(3, shuffle=True, random_state=CFG.SEED)
            scores = []
            for t, v in kf_trial.split(X_t):
                kw = {}
                if name in ['RF', 'XGB']: kw['sample_weight'] = w_t[t]
                elif name == 'SVR': kw['ridge__sample_weight'] = w_t[t]
                
                model.fit(X_t[t], y_t[t], **kw)
                pred = model.predict(X_t[v])
                scores.append(r2_score(y_t[v], pred))
            return np.mean(scores)

        if name == 'LogLinear':
            # Explicit naming for sample_weight passing
            return Pipeline([
                ('log_transform', FunctionTransformer(lambda x: np.log1p(np.maximum(x, 1e-6)), validate=False)),
                ('linear', LinearRegression())
            ])

        study = optuna.create_study(direction='maximize')
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(objective, n_trials=CFG.N_TRIALS)
        bp = study.best_params
        
        if name == 'RF': return RandomForestRegressor(n_estimators=bp['n'], max_depth=bp['d'], min_samples_leaf=bp['l'], max_features=bp['mf'], n_jobs=-1, random_state=CFG.SEED)
        if name == 'XGB': return xgb.XGBRegressor(n_estimators=bp['n'], learning_rate=bp['lr'], max_depth=bp['d'], subsample=bp['ss'], colsample_bytree=bp['cs'], reg_alpha=bp['a'], reg_lambda=bp['l'], tree_method='hist', device='cpu', random_state=CFG.SEED)
        if name == 'SVR': return Pipeline([('nystroem', Nystroem(gamma=bp['g'], n_components=bp['nc'], random_state=CFG.SEED)), ('ridge', Ridge(alpha=bp['a']))])

def process_image(img_file, img_dir, pts_dir, out_root):
    name = os.path.splitext(img_file)[0]
    
    base_out_dir = os.path.join(out_root, name, 'base_models')
    plot_data_dir = os.path.join(out_root, name, 'plot_data')
    os.makedirs(base_out_dir, exist_ok=True)
    os.makedirs(plot_data_dir, exist_ok=True)
    
    print(f"=== Processing: {name} ===")

    # 1. Load Data
    img, valid_mask, pts_df, meta = IO.load_data(
        os.path.join(img_dir, img_file), os.path.join(pts_dir, name+'.csv')
    )
    if pts_df is None or len(pts_df) < 50: 
        print("  > Not enough points. Skipping.")
        return

    # 2. Prepare Data
    rows, cols = pts_df['row'].values, pts_df['col'].values
    X_raw = img[:, rows, cols].T
    y_raw = pts_df['depth'].values.astype(np.float32)

    # 3. SDAW Weights
    weights = SDAWEngine.calculate_training_weights(X_raw, y_raw, pts_df)
    
    # Export Data for Figure 1 (SDAW Distribution)
    pts_df[['depth', 'SDAW_Total', 'SDAW_Scarcity']].to_csv(
        os.path.join(plot_data_dir, 'fig1_data_distribution.csv'), index=False
    )
    
    # 4. Preprocessing
    sc = StandardScaler()
    X_sc = sc.fit_transform(X_raw)
    
    pixels_map = img[:, valid_mask].T
    X_map_sc = sc.transform(pixels_map) # Used by RF/XGB/SVR

    # 5. K-Fold CV & Ensemble Strategy
    kf = KFold(n_splits=CFG.CV_SPLITS, shuffle=True, random_state=CFG.SEED)
    pts_df['fold_id'] = -1
    folds = list(kf.split(X_raw))
    for i, (_, v) in enumerate(folds): pts_df.loc[v, 'fold_id'] = i
    
    metric_list = []
    models_to_run = ['LogLinear', 'RF', 'XGB', 'SVR']
    
    for m_name in models_to_run:
        print(f"  > Training & Generating Maps: {m_name}")
        
        # Determine Data Type
        if m_name == 'LogLinear':
            X_tr_data = X_raw      # Physics model uses raw
            X_map_data = pixels_map
        else:
            X_tr_data = X_sc       # ML models use scaled
            X_map_data = X_map_sc
            
        model = ModelFactory.get_optimizer(m_name, X_tr_data, y_raw, weights)
        oof_preds = np.zeros(len(pts_df))
        
        # Incremental Accumulator for Ensemble Mean (Optimized RAM)
        ensemble_accumulator = np.zeros(X_map_data.shape[0], dtype=np.float32)
        
        # CV Loop
        for fid, (t, v) in enumerate(folds):
            m_fold = clone(model)
            kw = {}
            if m_name in ['RF', 'XGB']: kw['sample_weight'] = weights[t]
            elif m_name == 'SVR': kw['ridge__sample_weight'] = weights[t]
            elif m_name == 'LogLinear': kw['linear__sample_weight'] = weights[t]
            
            # Train on Fold
            m_fold.fit(X_tr_data[t], y_raw[t], **kw)
            
            # 1. OOF Prediction (Validation)
            oof_preds[v] = m_fold.predict(X_tr_data[v])
            
            # 2. Map Prediction (OOF Map for Fold 'fid')
            # This map is trained on 't' and is 'unseen' for 'v'
            map_pred = m_fold.predict(X_map_data)
            
            # [CRITICAL UPDATE] Save Separate Fold Map
            # This allows Script 03 to load strictly leakage-free maps for training
            IO.save_tif(map_pred, valid_mask, meta.copy(), 
                        os.path.join(base_out_dir, f"map_{m_name}_Fold_{fid}.tif"))
            
            # Accumulate for Ensemble Mean
            ensemble_accumulator += map_pred
            
            # Cleanup immediately to prevent RAM spike (5x map size)
            del map_pred
            gc.collect()

        # Record OOF Metrics
        pts_df[m_name] = oof_preds
        metric_list.append(MetricEngine.calculate(y_raw, oof_preds, m_name))
        
        # --- Aggregation Step (Ensemble Mean) ---
        # Used for Script 03 Inference (Best Quality)
        mean_map = ensemble_accumulator / CFG.CV_SPLITS
        IO.save_tif(mean_map, valid_mask, meta.copy(), 
                    os.path.join(base_out_dir, f"map_{m_name}_FULL.tif")) 
        
        # Note: STD map generation removed to prevent potential leakage in training

        del ensemble_accumulator, mean_map
        gc.collect()

    # Exports
    pd.DataFrame(metric_list).to_csv(os.path.join(base_out_dir, 'base_models_metrics.csv'), index=False)
    pts_df.to_csv(os.path.join(base_out_dir, 'base_models_predictions.csv'), index=False)
    
    print(f"Completed: {name}")

if __name__ == '__main__':
    # Adjust paths
    BASE_DIR = r'I:\article1\article1_deep_revise'
    R_DIR = os.path.join(BASE_DIR, 'data', 'rasters','8bdrrs')
    P_DIR = os.path.join(BASE_DIR, 'data', 'points')
    O_DIR = os.path.join(BASE_DIR, 'output_MAAS_Net_v4')
    
    if not os.path.exists(R_DIR):
        print(f"Path not found: {R_DIR}")
        exit()
        
    for f in os.listdir(R_DIR):
        if f.endswith('.tif'):
            try:
                process_image(f, R_DIR, P_DIR, O_DIR)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Error processing {f}: {e}")