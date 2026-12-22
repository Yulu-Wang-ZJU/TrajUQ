"""Mean and distribution kernels for TrajUQ and its matched controls.

The point kernel stays Gaussian even with a linear outer distribution kernel.
"""
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor


def require_score_pairs(p):
    """The experiment reader uses an early score and an endpoint per branch."""
    if p.ndim != 3 or p.shape[1] < 1 or p.shape[2] != 2:
        raise ValueError("Expected (records, branches, 2) in early, endpoint order")


def median_positive(x):
    z=np.asarray(x).ravel()
    z=z[z>1e-12]
    return float(np.median(z)) if len(z) else 1.


def kernel_scaler(x):
    """Apply the Appendix B.3 threshold to the training population deviation."""
    scaler = StandardScaler().fit(x)
    sd = np.sqrt(scaler.var_)
    scaler.scale_ = np.where(sd <= 1e-12, 1.0, sd)
    return scaler


def embedding_distance(left, right, inner):
    distance = left[:, None] + right[None, :] - 2 * inner
    if not np.isfinite(distance).all() or np.any(distance <= -1e-10):
        raise ValueError("Invalid squared distance between distribution embeddings")
    return np.maximum(distance, 0.0)


def centered(p):
    return p-p.mean(1,keepdims=True)


def moments(p):
    z=centered(p)
    return np.column_stack([(z[:,:,0]**2).mean(1),(z[:,:,1]**2).mean(1),(z[:,:,0]*z[:,:,1]).mean(1)])


def logit(x):
    x=np.clip(x,1e-6,1-1e-6)
    return np.log(x)-np.log1p(-x)


def bag_inner(x,y,sigma2):
    out=np.empty((len(x),len(y)))
    yf=y.reshape(-1,y.shape[-1])
    for start in range(0,len(x),16):
        xx=x[start:start+16]
        k=np.exp(-cdist(xx.reshape(-1,xx.shape[-1]),yf,"sqeuclidean")/(2*sigma2))
        out[start:start+len(xx)]=k.reshape(len(xx),x.shape[1],len(y),y.shape[1]).mean((1,3))
    return out


def bag_self(x,sigma2):
    return np.exp(-np.sum((x[:,:,None,:]-x[:,None,:,:])**2,-1)/(2*sigma2)).mean((1,2))


class Geometry:
    def __init__(self,p,arm):
        require_score_pairs(p)
        self.arm=arm
        self._train_key=(p.shape,p.dtype.str,p.tobytes())
        self._train_kernels={}
        self._query_key=None
        self._query_kernels={}
        self.oscale=kernel_scaler(logit(p[:,:,-1].mean(1))[:,None])
        self.o=self.oscale.transform(logit(p[:,:,-1].mean(1))[:,None])
        self.od=cdist(self.o,self.o,"sqeuclidean")
        self.ob=median_positive(self.od[np.triu_indices(len(p),1)])
        if arm=="M": return
        if arm.startswith("L") or arm=="M2":
            summary=logit(p[:,:,0].mean(1))[:,None] if arm=="M2" else moments(p)
            self.uscale=kernel_scaler(summary)
            self.u=self.uscale.transform(summary)
            self.ui=self.u@self.u.T
            self.ud=cdist(self.u,self.u,"sqeuclidean")
            self.uself=np.sum(self.u*self.u,1)
        else:
            z=centered(p)
            self.uscale=kernel_scaler(z.reshape(-1,2))
            self.u=self.uscale.transform(z.reshape(-1,2)).reshape(z.shape)
            # Use the positive median of squared training branch distances.
            self.point=median_positive(pdist(self.u.reshape(-1,2),"sqeuclidean"))
            self.ui=bag_inner(self.u,self.u,self.point)
            self.uself=bag_self(self.u,self.point)
            self.ud=embedding_distance(self.uself, self.uself, self.ui)
        self.ub=median_positive(self.ud[np.triu_indices(len(p),1)])
        self.linear_scale=max(float(self.uself.mean()),1e-12)

    def kernels(self,v,beta):
        require_score_pairs(v)
        # Lambda changes only the solve. Reuse exact Gram matrices across its
        # candidates, and reuse query distances across bandwidth candidates.
        # Content keys also handle a caller modifying an array in place.
        if beta not in self._train_kernels:
            self._train_kernels[beta]=self._kernel(self.od,
                getattr(self,"ud",None),getattr(self,"ui",None),beta)
        kt=self._train_kernels[beta]
        key=(v.shape,v.dtype.str,v.tobytes())
        if key==self._train_key:return kt,kt
        if key!=self._query_key:
            ov=self.oscale.transform(logit(v[:,:,-1].mean(1))[:,None])
            od=cdist(ov,self.o,"sqeuclidean")
            ui=ud=None
            if self.arm.startswith("L") or self.arm=="M2":
                summary=logit(v[:,:,0].mean(1))[:,None] if self.arm=="M2" else moments(v)
                uv=self.uscale.transform(summary)
                ui=uv@self.u.T
                ud=cdist(uv,self.u,"sqeuclidean")
            elif self.arm!="M":
                ud,ui=self.distribution_distances(v)
            self._query_distances=(od,ud,ui)
            self._query_key=key
            self._query_kernels={}
        if beta not in self._query_kernels:
            self._query_kernels[beta]=self._kernel(*self._query_distances,beta)
        return kt,self._query_kernels[beta]

    def distribution_distances(self, v):
        require_score_pairs(v)
        z = centered(v)
        uv = self.uscale.transform(z.reshape(-1, 2)).reshape(z.shape)
        ui = bag_inner(uv, self.u, self.point)
        ud = embedding_distance(bag_self(uv, self.point), self.uself, ui)
        return ud, ui

    def candidate_kernel(self, pools, beta):
        """Appendix I. Each candidate has its own endpoint and shares the pool's U."""
        if self.arm != "T" or pools.shape[1:] != (10, 2):
            raise ValueError("Expected ten paired scores per pool for the joint readout")
        ud, ui = self.distribution_distances(pools)
        endpoints = pools[:, :, -1].reshape(-1, 1)
        ov = self.oscale.transform(logit(endpoints))
        od = cdist(ov, self.o, "sqeuclidean")
        return self._kernel(od, np.repeat(ud, 10, axis=0), np.repeat(ui, 10, axis=0), beta)

    def _kernel(self,od,ud,ui,beta):
        ko=np.exp(-od/(2*beta*self.ob))
        if self.arm=="M":return ko
        ku=ui/self.linear_scale if self.arm.endswith("linear") else np.exp(-ud/(2*beta*self.ub))
        if self.arm=="U":return ku
        return ko*.5*(1+ku)


def solve(kt,y,w,lam):
    w=w/w.sum()
    inv=cho_solve(cho_factor(kt+np.diag(lam/w),lower=True),np.column_stack([y,np.ones(len(y))]))
    intercept=float(inv[:,0].sum()/inv[:,1].sum())
    return inv[:,0]-intercept*inv[:,1],intercept


def candidates(arm,wide=False):
    if arm=="MLP": return [(n,l) for n in (16,32,64) for l in (.001,.01,.1)]
    if arm=="GBDT": return [(n,l) for n in (7,15,31) for l in (.1,1.,10.)]
    return [(b,l) for b in ((1.,.5,2.,4.,8.) if wide else (1.,.5,2.)) for l in (.01,.1,.001)]


def covariates(p):
    require_score_pairs(p)
    return np.column_stack([p[:,:,-1].mean(1),moments(p)])


class Readout:
    def __init__(self,arm,param,seed=0):
        self.arm,self.param,self.seed=arm,param,seed
        self.alpha=1.

    def fit(self,p,y,w,geometry=None):
        if self.arm=="U":
            self.constant=float(np.average(y,weights=w))
        if self.arm in ("MLP","GBDT"):
            self.scaler=StandardScaler().fit(covariates(p))
            x=self.scaler.transform(covariates(p))
            n,l=self.param
            if self.arm=="MLP":
                self.model=MLPRegressor(hidden_layer_sizes=(n,),alpha=l,solver="lbfgs",max_iter=1000,random_state=self.seed)
            else:
                self.model=HistGradientBoostingRegressor(max_leaf_nodes=n,l2_regularization=l,max_iter=100,
                                                       early_stopping=False,random_state=self.seed)
            # Current sklearn supports sample_weight for both. No random-row
            # validation split: inner validation is grouped externally.
            self.model.fit(x,y,sample_weight=w/w.mean())
        else:
            self.geometry=geometry or Geometry(p,self.arm)
            kt,_=self.geometry.kernels(p,self.param[0])
            self.coef,self.intercept=solve(kt,y,w,self.param[1])
        return self

    def raw(self,p):
        if self.arm in ("MLP","GBDT"):
            return np.clip(self.model.predict(self.scaler.transform(covariates(p))),0,1)
        _,kv=self.geometry.kernels(p,self.param[0])
        return np.clip(self.intercept+kv@self.coef,0,1)

    def rank_candidates(self, pools):
        """Return F(p_b, U_pool) using the frozen transform, coefficients and shrinkage."""
        kernel = self.geometry.candidate_kernel(pools, self.param[0])
        endpoint = pools[:, :, -1]
        q = np.clip(self.intercept + kernel @ self.coef, 0, 1).reshape(endpoint.shape)
        return endpoint + self.alpha * (q - endpoint)

    def predict(self,p):
        o=self.constant if self.arm=="U" else p[:,:,-1].mean(1)
        return o+self.alpha*(self.raw(p)-o)


def select(y,w,o,predictions):
    """Pick model AND blend using inner OOF outcomes, never outer outcomes."""
    choices=[]
    for i,p in enumerate(predictions):
        d=p-o
        den=float(np.sum(w*d*d))
        a=float(np.clip(np.sum(w*d*(y-o))/den,0,1)) if den>0 else 0.
        loss=float(np.average((o+a*d-y)**2,weights=w))
        choices.append((loss,i,a))
    _,index,alpha=min(choices)
    return index,alpha

