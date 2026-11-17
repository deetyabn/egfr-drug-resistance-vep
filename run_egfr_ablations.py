#!/usr/bin/env python3
"""Leak-free internal and Robichaux external EGFR ablation benchmark.

Requires the main input and Robichaux long table.  ESM and structure features
are optional files, enabling cheap mutation-only runs before expensive work.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

MUTATION_COLUMNS = ["wt_hydrophobicity", "mut_hydrophobicity", "delta_hydrophobicity", "wt_volume", "mut_volume", "delta_volume", "wt_charge", "mut_charge", "delta_charge"]

def variant_id(d): return d.wt.astype(str) + d.position.astype(int).astype(str) + d.mut.astype(str)
def safe_spearman(y, p):
    return np.nan if len(y) < 3 or np.std(p) == 0 else float(spearmanr(y, p).statistic)
def metrics(y, p): return {"n":len(y), "mae":mean_absolute_error(y,p), "rmse":mean_squared_error(y,p)**.5, "spearman":safe_spearman(y,p), "r2":r2_score(y,p) if len(y)>1 else np.nan}

def normalize_main(path):
    d=pd.read_csv(path).copy(); required={"position","wt","mut","drug","response","study"}
    if required-set(d): raise ValueError(f"Main input needs {required}; missing {required-set(d)}")
    d["variant_id"]=variant_id(d); d["drug"]=d.drug.str.lower(); d["target"]=d.response.astype(float); return d
def normalize_external(path):
    d=pd.read_csv(path).copy(); required={"position","reference_aa","mutant_aa","drug","response_zscore"}
    if required-set(d): raise ValueError(f"External input needs {required}; missing {required-set(d)}")
    d=d.rename(columns={"reference_aa":"wt","mutant_aa":"mut"}); d["variant_id"]=variant_id(d); d["drug"]=d.drug.str.lower(); d["target"]=d.response_zscore.astype(float)
    if "study" not in d: d["study"]="external"
    return d

def apply_split_assignments(d, path):
    splits=pd.read_csv(path).copy()
    if "split" not in splits: raise ValueError("Split assignments need a split column.")
    if "protein_id" in splits and "protein_id" in d:
        if splits.protein_id.duplicated().any(): raise ValueError("Duplicate protein_id in split assignments.")
        d=d.drop(columns="split",errors="ignore").merge(splits[["protein_id","split"]],on="protein_id",how="left",validate="one_to_one")
    elif "position" in splits:
        if splits.position.duplicated().any(): raise ValueError("Duplicate position in split assignments.")
        d=d.drop(columns="split",errors="ignore").merge(splits[["position","split"]],on="position",how="left",validate="many_to_one")
    else: raise ValueError("Split assignments must be keyed by position, or by protein_id when the main input has protein_id.")
    if d.split.isna().any() or not d.split.isin(["train","validation","test"]).all(): raise ValueError("Every main row needs train, validation, or test split.")
    if not d.groupby("position").split.nunique().eq(1).all(): raise ValueError("A position crosses partner split partitions.")
    return d
def load_esm(path):
    if not path: return None
    # Older caches wrote variant_id as a NumPy object array. These caches are
    # created locally by cache_esm_variant_embeddings.py, so loading that one
    # field with pickle enabled is safe; embedding tensors remain numeric.
    try:
        z=np.load(path, allow_pickle=False); ids=z["variant_id"].astype(str)
    except ValueError as exc:
        if "Object arrays cannot be loaded" not in str(exc): raise
        z=np.load(path, allow_pickle=True); ids=z["variant_id"].astype(str)
    return {name: pd.DataFrame(z[name], index=ids, columns=[f"esm_{name}_{i}" for i in range(z[name].shape[1])]) for name in ("wt","mut","delta")}
def load_structure(path):
    if not path: return None
    s=pd.read_csv(path); return s.set_index("variant_id")

def family_frame(d, family, esm, structure):
    parts=[]
    if "mutation" in family:
        missing=[c for c in MUTATION_COLUMNS if c not in d]
        if missing: raise ValueError("Mutation feature file is required or missing columns: "+str(missing))
        parts.append(d[MUTATION_COLUMNS].set_axis(["mut_"+c for c in MUTATION_COLUMNS],axis=1))
    for rep in ["wt","mut","delta"]:
        if f"esm_{rep}" in family:
            if esm is None: raise ValueError("This feature set needs --esm-cache")
            parts.append(esm[rep].reindex(d.variant_id).reset_index(drop=True))
    if "structure" in family:
        if structure is None: raise ValueError("This feature set needs --structure-features")
        sf=structure.reindex(d.variant_id).drop(columns=[c for c in ["wt","mut"] if c in structure], errors="ignore").reset_index(drop=True)
        # The static-structure block deliberately excludes chemistry features
        # so mutation-only and mutation+structure are true ablations.
        parts.append(sf.select_dtypes(include=np.number).drop(columns=MUTATION_COLUMNS, errors="ignore"))
    if not parts: raise ValueError(f"No protein families selected in {family}")
    return pd.concat([p.reset_index(drop=True) for p in parts],axis=1).astype(float)

def drug_frame(d, mode, drug_features):
    if mode == "identity": return d[["drug"]].copy(), "categorical"
    if drug_features is None: raise ValueError("Morgan/RDKit ablations need --drug-features")
    x=drug_features.reindex(d.drug).reset_index(drop=True)
    numeric=x.select_dtypes(include=np.number)
    missing=d.loc[numeric.isna().all(axis=1), "drug"].drop_duplicates().sort_values().tolist()
    if missing:
        raise ValueError("Drug descriptors are missing for: " + ", ".join(missing))
    return numeric, "numeric"

def make_matrix(train, test, protein_train, protein_test, drug_mode, drug_features, interaction):
    imp=SimpleImputer(strategy="median"); scale=StandardScaler()
    p_tr=scale.fit_transform(imp.fit_transform(protein_train)); p_te=scale.transform(imp.transform(protein_test))
    dtr, kind=drug_frame(train,drug_mode,drug_features); dte,_=drug_frame(test,drug_mode,drug_features)
    if kind=="categorical":
        enc=OneHotEncoder(handle_unknown="ignore", sparse_output=False); q_tr=enc.fit_transform(dtr); q_te=enc.transform(dte)
    else:
        qimp=SimpleImputer(strategy="median"); qscale=StandardScaler(); q_tr=qscale.fit_transform(qimp.fit_transform(dtr)); q_te=qscale.transform(qimp.transform(dte))
    chunks=[p_tr,q_tr]; chunks_te=[p_te,q_te]
    if interaction:
        # Low-rank outer products supply explicit protein--drug interactions without an enormous tensor.
        kp=min(24,p_tr.shape[0]-1,p_tr.shape[1]); kq=min(8,q_tr.shape[0]-1,q_tr.shape[1])
        if kp>=1 and kq>=1:
            pp=PCA(n_components=kp,random_state=0).fit(p_tr); qq=PCA(n_components=kq,random_state=0).fit(q_tr)
            a,b=pp.transform(p_tr),qq.transform(q_tr); at,bt=pp.transform(p_te),qq.transform(q_te)
            chunks.append((a[:,:,None]*b[:,None,:]).reshape(len(a),-1)); chunks_te.append((at[:,:,None]*bt[:,None,:]).reshape(len(at),-1))
    return np.hstack(chunks),np.hstack(chunks_te)

def estimator(name):
    if name=="ridge": return Ridge(alpha=100.0)
    if name=="elasticnet": return ElasticNet(alpha=.03,l1_ratio=.2,max_iter=10000,random_state=0)
    if name=="svr": return SVR(C=3.0,epsilon=.1,gamma="scale")
    if name=="extratrees": return ExtraTreesRegressor(n_estimators=400,min_samples_leaf=3,max_features=.7,n_jobs=-1,random_state=0)
    raise ValueError(name)

def fit_predict(name, Xtr,ytr,Xte,w):
    m=estimator(name); m.fit(Xtr,ytr,sample_weight=w); return m.predict(Xte)
def weight_by_drug(d):
    c=d.drug.value_counts(); return d.drug.map(lambda x: len(d)/(len(c)*c[x])).to_numpy()
def score_rows(y,p,study,split,model,features,drug_mode,repeat):
    """Per-study scores plus an equal-study macro average."""
    rows=[]; per_study=[]
    for label in sorted(study.unique()):
        mask=study.to_numpy()==label
        r=metrics(y[mask],p[mask]); r.update(split=split,model=model,features=features,drug_features=drug_mode,repeat=repeat,subset=label)
        rows.append(r); per_study.append(r)
    macro={k:float(np.nanmean([r[k] for r in per_study])) for k in ["mae","rmse","spearman","r2"]}
    macro.update(n=len(y),split=split,model=model,features=features,drug_features=drug_mode,repeat=repeat,subset="study_macro")
    rows.append(macro)
    return rows

def main():
    ap=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--input",required=True); ap.add_argument("--external-test",required=True); ap.add_argument("--output-dir",required=True)
    ap.add_argument("--esm-cache"); ap.add_argument("--structure-features")
    ap.add_argument("--drug-features",help="CSV with drug column and numeric Morgan/RDKit columns")
    ap.add_argument("--feature-sets",default="mutation,esm_delta,mutation+esm_delta,mutation+structure,mutation+esm_delta+structure")
    ap.add_argument("--drug-modes",default="identity",help="comma list: identity,morgan")
    ap.add_argument("--models",default="ridge,elasticnet,svr,extratrees")
    ap.add_argument("--n-repeats",type=int,default=5); ap.add_argument("--test-fraction",type=float,default=.2)
    ap.add_argument("--split-assignments",help="Partner split CSV keyed by position or protein_id. Uses its fixed test partition for internal evaluation.")
    ap.add_argument("--interactions",action="store_true",help="Add low-rank protein--drug outer products")
    args=ap.parse_args(); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    main_d, ext=normalize_main(args.input),normalize_external(args.external_test)
    if args.split_assignments: main_d=apply_split_assignments(main_d,args.split_assignments)
    external_positions=set(ext.position.astype(int)); train=main_d[~main_d.position.isin(external_positions)].reset_index(drop=True)
    if len(train)==0: raise ValueError("External-position exclusion removed all training rows")
    if set(train.position.astype(int)) & external_positions:
        raise AssertionError("External positions leaked into model-fitting data.")
    esm,structure=load_esm(args.esm_cache),load_structure(args.structure_features)
    drug_features=None
    if args.drug_features:
        drug_features=pd.read_csv(args.drug_features); drug_features["drug"]=drug_features.drug.str.lower(); drug_features=drug_features.set_index("drug")
    shared_drugs=set(train.drug) & set(ext.drug)
    unseen_drugs=set(ext.drug) - set(train.drug)
    audit=pd.DataFrame([{"main_rows":len(main_d),"model_fit_rows_after_external_position_exclusion":len(train),"external_rows":len(ext),"external_positions":len(external_positions),"main_external_position_overlap":len(external_positions & set(main_d.position)),"fit_external_position_overlap":len(set(train.position.astype(int)) & external_positions),"external_shared_drugs":len(shared_drugs),"external_unseen_drugs":len(unseen_drugs),"external_rows_shared_drugs":int(ext.drug.isin(shared_drugs).sum()),"external_rows_unseen_drugs":int(ext.drug.isin(unseen_drugs).sum()),"split_assignments":args.split_assignments or "random_position_repeats"}])
    audit.to_csv(out/"external_generalization_audit.csv",index=False)
    all_scores=[]; all_predictions=[]; feature_sets=[x.strip() for x in args.feature_sets.split(",")]; modes=[x.strip() for x in args.drug_modes.split(",")]; models=[x.strip() for x in args.models.split(",")]
    # Static/mutation features can be supplied from one table; merge by variant ID if available.
    if structure is not None:
        for d in (train,ext):
            joined=structure.reindex(d.variant_id); 
            for c in joined.columns:
                if c not in d: d[c]=joined[c].to_numpy()
    for features in feature_sets:
        p_all=family_frame(train,features,esm,structure); p_ext=family_frame(ext,features,esm,structure)
        for drug_mode in modes:
            for model in models:
                started=time.time()
                # Internal evaluation is either the partner's fixed held-out positions or repeated random position holdouts.
                if args.split_assignments:
                    it=np.flatnonzero(train.split.eq("train")); iv=np.flatnonzero(train.split.eq("test"))
                    if not len(it) or not len(iv): raise ValueError("After external-position exclusion, fixed split needs non-empty train and test rows.")
                    folds=[(0,it,iv)]
                    external_fit=np.flatnonzero(train.split.isin(["train","validation"]))
                else:
                    groups=train.position.to_numpy()
                    folds=[(rep,it,iv) for rep,(it,iv) in enumerate(GroupShuffleSplit(n_splits=args.n_repeats,test_size=args.test_fraction,random_state=41).split(train,groups=groups))]
                    external_fit=np.arange(len(train))
                for rep,it,iv in folds:
                    Xtr,Xv=make_matrix(train.iloc[it],train.iloc[iv],p_all.iloc[it],p_all.iloc[iv],drug_mode,drug_features,args.interactions)
                    pred=fit_predict(model,Xtr,train.target.iloc[it].to_numpy(),Xv,weight_by_drug(train.iloc[it]))
                    all_scores += score_rows(train.target.iloc[iv].to_numpy(),pred,train.study.iloc[iv],"internal_fixed_test" if args.split_assignments else "internal_position_holdout",model,features,drug_mode,rep)
                # External data remain untouched until model fitting is complete; use train+validation only for fixed-split runs.
                Xtr,Xex=make_matrix(train.iloc[external_fit],ext,p_all.iloc[external_fit],p_ext,drug_mode,drug_features,args.interactions)
                pred=fit_predict(model,Xtr,train.target.iloc[external_fit].to_numpy(),Xex,weight_by_drug(train.iloc[external_fit]))
                shared=set(train.drug)
                for subset,mask in [("external_unseen_positions_shared_drugs",ext.drug.isin(shared).to_numpy()),("external_unseen_positions_unseen_drugs",~ext.drug.isin(shared).to_numpy())]:
                    if mask.any():
                        all_scores += score_rows(ext.target.to_numpy()[mask],pred[mask],ext.study.iloc[mask],subset,model,features,drug_mode,0)
                        tmp=ext.loc[mask,["variant_id","position","drug","target"]].copy(); tmp["prediction"]=pred[mask]; tmp["split"]=subset; tmp["model"]=model; tmp["features"]=features; tmp["drug_features"]=drug_mode; all_predictions.append(tmp)
                print(f"done {features} | {drug_mode} | {model} in {time.time()-started:.1f}s")
    scores=pd.DataFrame(all_scores); scores.to_csv(out/"ablation_metrics_long.csv",index=False)
    summary=scores.groupby(["split","model","features","drug_features","subset"],dropna=False)[["mae","rmse","spearman","r2"]].agg(["mean","std","count"]).reset_index(); summary.columns=["_".join(x).strip("_") for x in summary.columns]; summary.to_csv(out/"ablation_summary.csv",index=False)
    if all_predictions: pd.concat(all_predictions,ignore_index=True).to_csv(out/"external_predictions.csv",index=False)
    json.dump(vars(args),open(out/"run_config.json","w"),indent=2)
    print(f"Saved benchmark outputs to {out}")

if __name__=="__main__": main()
