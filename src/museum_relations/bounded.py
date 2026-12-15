"""Finite-range cosine regression used for the photographed-region analyses."""

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import Ridge


def training_ranks(train, target):
    columns = []
    for sample, values in zip(train.T,target.T,strict=True):
        ref = np.sort(sample[np.isfinite(sample)])
        present = np.isfinite(values)
        ranks = np.full(len(values),.5)
        if len(ref) and ref[0] != ref[-1]:
            lo = np.searchsorted(ref,values[present],side="left")
            hi = np.searchsorted(ref,values[present],side="right")
            ranks[present]=(lo+hi)/(2*len(ref))
        columns.append(ranks)
    missing = ~np.isfinite(target)
    return np.column_stack((*columns, missing))


def predict(train, y, weights, test, alpha):
    regression = Ridge(alpha=alpha)
    regression.fit(training_ranks(train,train),logit(np.clip((y+1)/2,1e-4,1-1e-4)),sample_weight=weights)
    return 2*expit(regression.predict(training_ranks(train,test)))-1
