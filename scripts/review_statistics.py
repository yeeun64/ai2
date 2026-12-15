"""Baseline fitting and conditional statistics from the verified MoMA revision."""

from collections import Counter, defaultdict

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from museum_relations.baseline import fit_baseline, predict_baseline
from museum_relations.bounded import predict as bounded_predict

GRID = (.1, 1., 10., 100.)
DRAWS = 9999


def arrays(rows):
    x=np.asarray([r["geometry"]+r["visual"] for r in rows],dtype=float)
    y=np.asarray([r["observed_cosine"] for r in rows])
    g=np.asarray([r["exhibition_id"] for r in rows])
    pid=np.asarray([r["photo_id"] for r in rows])
    pairs=Counter(zip(g.tolist(),pid.tolist()))
    photographs=Counter(ex for ex,_ in pairs)
    w=np.array([1./(pairs[k]*photographs[k[0]]) for k in zip(g.tolist(),pid.tolist())])
    return x,y,g,pid,w


def regress(name,x,y,w,target,alpha):
    if name=="intercept":
        return np.full(len(target),np.average(y,weights=w))
    if name=="bounded_rank":
        return bounded_predict(x,y,w,target,alpha)
    if name=="geometry":
        x,target=x[:,:6],target[:,:6]
    impute=SimpleImputer(strategy="constant",fill_value=0,add_indicator=True)
    if name=="additive_spline":
        # Equidistant knots avoid duplicate quantile knots on flat covariates.
        model=make_pipeline(impute,StandardScaler(),SplineTransformer(n_knots=3,degree=2,extrapolation="constant"),Ridge(alpha=alpha))
    elif name=="rbf":
        model=make_pipeline(impute,StandardScaler(),KernelRidge(alpha=alpha,kernel="rbf",gamma=1/x.shape[1]))
    else:
        model=make_pipeline(impute,StandardScaler(),Ridge(alpha=alpha))
    model.fit(x,y,**{model.steps[-1][0]+"__sample_weight":w})
    return model.predict(target)


def grouped_fit(rows,model,*,outcome=None):
    x,y,g,pid,w=arrays(rows)
    if outcome is not None:
        y=outcome
    group=np.unique(g)
    folds=[]
    oof=np.empty(len(y))
    null=np.empty(len(y))
    for held in group:
        train=g!=held
        test=~train
        group_count=len(set(g[train]))
        if group_count<2:
            raise ValueError("Need at least three exhibition groups")
        null[test]=np.average(y[train],weights=w[train])
        if model=="amended_quadratic":
            fit=fit_baseline(x[train],y[train],g[train],w[train],role="discovery",alphas=GRID,constrain_to_training_support=True)
            values=predict_baseline(fit,x[test])
            alpha=fit["alpha"]
        elif model=="intercept":
            alpha=None
            values=null[test]
        else:
            inner=(list(GroupKFold(min(4,group_count)).split(x[train],groups=g[train])) if model!="bounded_rank"
                   else [(np.flatnonzero(g[train]!=key),np.flatnonzero(g[train]==key)) for key in np.unique(g[train])])
            xtr,ytr,wtr=x[train],y[train],w[train]
            losses=[]
            for alpha in GRID:
                prediction=np.empty(len(ytr))
                for fit,validate in inner:
                    prediction[validate]=regress(model,xtr[fit],ytr[fit],wtr[fit],xtr[validate],alpha)
                losses.append(np.average((prediction-ytr)**2,weights=wtr))
            alpha=GRID[int(np.argmin(losses))]
            values=regress(model,xtr,ytr,wtr,x[test],alpha)
        oof[test]=values
        folds.append({"exhibition_id":int(held),"alpha":alpha,"pairs":int(test.sum()),
                      "rmse":float(np.sqrt(np.average((y[test]-values)**2,weights=w[test]))),
                      "bias":float(np.average(values-y[test],weights=w[test]))})
    err=oof-y
    weighted_rmse=float(np.sqrt(np.average(err**2,weights=w)))
    center=oof-np.average(oof,weights=w)
    var=np.average(center**2,weights=w)
    slope=np.average(center*(y-np.average(y,weights=w)),weights=w)/var if var>1e-12 else None
    null_loss=np.average((null-y)**2,weights=w)
    score={"rmse":weighted_rmse,"mae":float(np.average(abs(err),weights=w)),"bias":float(np.average(err,weights=w)),
           "r2_against_fold_train_mean":float(1-weighted_rmse**2/null_loss) if null_loss else None,
           "calibration_slope":float(slope) if slope is not None else None,
           "calibration_intercept":float(np.average(y,weights=w)-slope*np.average(oof,weights=w)) if slope is not None else None,
           "by_exhibition":folds}
    return oof,score


def conditional_graph(rows,raw,residual,graphs=None,seed=912773):
    groups=defaultdict(list)
    for r,y,z in zip(rows,raw,residual,strict=True):
        groups[r["exhibition_id"],r["photo_id"]].append((r["i"],r["j"],y,z))
    valid=[]
    rng=np.random.default_rng(seed)
    for (ex,pid),pairrows in groups.items():
        size=1+max(max(i,j) for i,j,_,_ in pairrows)
        i,j=zip(*(p[:2] for p in pairrows))
        matrix=np.zeros((size,size,2))
        matrix[i,j]=np.asarray([p[2:] for p in pairrows])
        matrix[j,i]=matrix[i,j]
        edges=np.asarray(list(graphs[pid]) if graphs is not None else [(i,i+1) for i in range(size-1)])
        if len(edges)==0 or len(edges)==len(i):
            continue
        observed=matrix[edges[:,0],edges[:,1]].mean(axis=0)-matrix[i,j].mean(axis=0)
        order=rng.random((DRAWS,size)).argsort(axis=1)
        sim=matrix[order[:,edges[:,0]],order[:,edges[:,1]]].mean(axis=1)-matrix[i,j].mean(axis=0)
        valid.append((ex,pid,observed,sim))
    return inference(valid)


def inference(tokens):
    by_ex=defaultdict(list)
    for ex,pid,point,draws in tokens:
        by_ex[ex].append((point,draws))
    if not by_ex:
        return {"status":"empty","photos":0,"exhibitions":0}
    observed=np.mean([np.mean([p for p,_ in v],axis=0) for v in by_ex.values()],axis=0)
    reference=np.mean([np.mean([s for _,s in v],axis=0) for v in by_ex.values()],axis=0)
    return {"status":"computed","photos":len(tokens),"exhibitions":len(by_ex),
            "raw_residual_delta":observed.tolist(),"two_sided_p":((1+(abs(reference)>=abs(observed)-1e-13).sum(axis=0))/(DRAWS+1)).tolist(),
            "positive_p":((1+(reference>=observed-1e-13).sum(axis=0))/(DRAWS+1)).tolist(),
            "reference_variance":reference.var(axis=0).tolist(),"reference_interval":np.quantile(reference,[.025,.975],axis=0).T.tolist()}
