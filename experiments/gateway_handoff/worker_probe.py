"""Export the frozen prior as numeric arrays for deployment with the RL adapters."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data import HERE
from prompt_baseline import embedding
from train import Bank
from worker_aware import prior


def predict(probe, hidden):
    x=(np.atleast_2d(hidden).astype(np.float32)-probe["pca_mean"])@probe["components"].T
    x=(x-probe["feature_mean"])/probe["feature_scale"]
    probs=1/(1+np.exp(-(x@probe["weights"].T+probe["bias"])))
    return np.clip((probs[:,1]-probs[:,0]-probe["gain_mean"])/probe["gain_sd"],-4,4)-0.3


def export():
    train,dev=Bank("train"),Bank("dev")
    mask=np.array([r["dataset"]=="math" and r["role"]=="warm" for r in train.rows])
    pca,scaler=PCA(32,random_state=0),StandardScaler()
    x=scaler.fit_transform(pca.fit_transform(embedding("train",train)[mask]))
    models=[LogisticRegression(C=1.,max_iter=5000).fit(x,v[mask]) for v in train.values[:,:2].T]
    gain=models[1].predict_proba(x)[:,1]-models[0].predict_proba(x)[:,1]
    probe=dict(pca_mean=pca.mean_,components=pca.components_, feature_mean=scaler.mean_,feature_scale=scaler.scale_,
               weights=np.vstack([m.coef_[0] for m in models]),bias=np.array([m.intercept_[0] for m in models]),
               gain_mean=gain.mean(),gain_sd=gain.std())
    got=predict(probe,embedding("dev",dev))
    np.testing.assert_allclose(got,prior(train,dev,"dev")[:,0],atol=1e-4,rtol=0)
    np.savez_compressed(HERE/"results/worker-probe.npz",**probe)


if __name__=="__main__":
    export()
