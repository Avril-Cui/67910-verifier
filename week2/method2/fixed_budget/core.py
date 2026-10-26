"""Three learners with exactly N rows per round; no archive or subsampling."""
from dataclasses import dataclass
import numpy as np
from classification.model import fit,sigmoid,prevalence_intercept
from classification.simulation import augment
from week2.core import Config,simulate as logistic_simulate,metric_values,SCALARS

METHODS=('fresh_only','mixed_unregularized','method2')


@dataclass(frozen=True)
class Budget:
    batch: int=200
    fresh: int=40
    rounds: int=100
    d: int=5
    test_size: int=2048
    reference_size: int=256
    ridge: float=1e-4

    @property
    def synthetic(self): return self.batch-self.fresh

    def validate(self):
        if not (self.batch>self.d+2 and 0<=self.fresh<=self.batch and self.rounds>=1
                and self.d>=1 and self.test_size>=1 and self.reference_size>=1):
            raise ValueError('invalid fixed training budget')


def simulate_logistic(c,strength,prevalence,seed,start,count,final_only=False):
    """Reuse audited classifiers, with arrivals=budget=N (no rows discarded)."""
    c.validate()
    config=Config(d=c.d,initial_size=c.batch,arrivals=c.batch,fresh_count=c.fresh,
        budget=c.batch,rounds=c.rounds,test_size=c.test_size,
        reference_size=c.reference_size,ridge=c.ridge,prevalence=prevalence)
    old=logistic_simulate(config,{'constant_kl':dict(initial=float(strength),exponent=0.)},
        seed,start,count,methods=('random_budget','constant_kl'),final_only=final_only,
        save_indices=False)
    result={'mixed_unregularized':old['random_budget'],'method2':old['constant_kl']}
    shape=(count,c.rounds+1)
    r={k:np.full(shape,np.nan) for k in SCALARS}
    r['parameters']=np.empty(shape+(c.d+1,))
    truth=np.r_[1.5,np.zeros(c.d-1),prevalence_intercept(prevalence,1.5)]
    for local,s in enumerate(range(start,start+count)):
        r0=np.random.default_rng([seed,s,0]); ra=np.random.default_rng([seed,s,1])
        rt=np.random.default_rng([seed,s,3])
        Z0=augment(r0.normal(size=(c.batch,c.d)))
        y0=(r0.random(c.batch)<sigmoid(Z0@truth)).astype(float)
        test=augment(rt.normal(size=(c.test_size,c.d)))
        test_y=(rt.random(c.test_size)<sigmoid(test@truth)).astype(float)
        for n in range(c.rounds+1):
            if not n: Z,y=Z0,y0
            else:
                Z=augment(ra.normal(size=(c.batch,c.d)))
                ra.permutation(c.batch)  # Same exogenous stream as mixed learners.
                y=(ra.random(c.batch)<sigmoid(Z@truth)).astype(float)
                ra.random(c.batch)  # Consume synthetic uniforms without using them.
            fitted=fit(Z,np.ones(c.batch),y,c.ridge)
            r['parameters'][local,n]=fitted.theta
            r['selected_count'][local,n]=c.batch
            r['gradient_norm'][local,n]=fitted.gradient_norm
            if not final_only or n==c.rounds:
                for k,v in metric_values(fitted.theta,test,truth,test_y).items(): r[k][local,n]=v
    result['fresh_only']=r
    for m in METHODS:
        np.testing.assert_allclose(result[m]['parameters'][:,0],result['fresh_only']['parameters'][:,0],atol=1e-13)
        np.testing.assert_array_equal(result[m]['selected_count'],c.batch)
    return result


def gaussian_truth(d):
    """Nonzero mean and non-diagonal covariance; learner never receives these."""
    Q,_=np.linalg.qr(np.random.default_rng(55125).normal(size=(d,d)))
    eigenvalues=np.linspace(.5,2.,d)
    return np.linspace(-1.,1.,d),(Q*eigenvalues)@Q.T


def gaussian_fit(data,previous=None,strength=0.):
    """Exact Gaussian MLE + lambda KL(previous || candidate).

Equivalent to Gaussian moment matching with previous-distribution pseudo-mass.
The between-means outer product is essential. MLE covariance uses divisor N.
"""
    if strength<0 or not np.isfinite(strength): raise ValueError('invalid strength')
    mean=np.mean(data,axis=0); centered=data-mean
    covariance=centered.T@centered/len(data)
    if strength:
        if previous is None: raise ValueError('previous distribution required')
        old_mean,old_cov=previous; a=strength/(1+strength); b=1/(1+strength)
        difference=mean-old_mean
        covariance=b*covariance+a*old_cov+a*b*np.outer(difference,difference)
        mean=b*mean+a*old_mean
    covariance=(covariance+covariance.T)/2
    np.linalg.cholesky(covariance)
    return mean,covariance


def gaussian_kl(mean0,cov0,mean1,cov1):
    difference=mean1-mean0
    return max(float(.5*(np.trace(np.linalg.solve(cov1,cov0))
        +difference@np.linalg.solve(cov1,difference)-len(mean0)
        +np.linalg.slogdet(cov1)[1]-np.linalg.slogdet(cov0)[1])),0.)


def gaussian_metrics(mean,cov,truth_mean,truth_cov,test):
    d=len(mean); difference=mean-truth_mean
    eigenvalues,Q=np.linalg.eigh(truth_cov)
    root=(Q*np.sqrt(eigenvalues))@Q.T
    inverse_root=(Q/np.sqrt(eigenvalues))@Q.T
    central=(root@cov@root); central=(central+central.T)/2
    cross=np.linalg.eigvalsh(central)
    covariance_w2=max(float(np.trace(cov)+np.trace(truth_cov)-2*np.sqrt(np.maximum(cross,0)).sum()),0.)
    relative=inverse_root@cov@inverse_root
    relative=(relative+relative.T)/2
    rel_eig=np.linalg.eigvalsh(relative)
    residual=test-mean
    nll=.5*(d*np.log(2*np.pi)+np.linalg.slogdet(cov)[1]
             +np.mean(np.sum(residual*np.linalg.solve(cov,residual.T).T,axis=1)))
    excess=gaussian_kl(truth_mean,truth_cov,mean,cov)
    entropy=.5*(d*(1+np.log(2*np.pi))+np.linalg.slogdet(truth_cov)[1])
    return dict(excess_nll=excess,population_nll=entropy+excess,sampled_nll=float(nll),
        reverse_kl=gaussian_kl(mean,cov,truth_mean,truth_cov),
        wasserstein=float(np.sqrt(difference@difference+covariance_w2)),
        wasserstein_squared=float(difference@difference+covariance_w2),
        mean_squared_error=float(difference@difference),covariance_w2_squared=covariance_w2,
        variance_ratio=float(np.trace(cov)/np.trace(truth_cov)),
        covariance_relative_mse=float(np.sum((relative-np.eye(d))**2)/d),
        min_relative_eigenvalue=float(rel_eig.min()),max_relative_eigenvalue=float(rel_eig.max()),
        logdet_ratio_per_dimension=float((np.linalg.slogdet(cov)[1]-np.linalg.slogdet(truth_cov)[1])/d))


def simulate_gaussian(c,strength,seed,start,count,final_only=False):
    c.validate(); truth_mean,truth_cov=gaussian_truth(c.d); L=np.linalg.cholesky(truth_cov)
    metric_names=tuple(gaussian_metrics(truth_mean,truth_cov,truth_mean,truth_cov,
                                      truth_mean[None,:]).keys())
    shape=(count,c.rounds+1)
    result={m:{k:np.full(shape,np.nan) for k in metric_names+('selected_count',)} for m in METHODS}
    for m in METHODS:
        result[m]['mean']=np.empty(shape+(c.d,)); result[m]['covariance']=np.empty(shape+(c.d,c.d))
    for local,s in enumerate(range(start,start+count)):
        r0,ra,rt=[np.random.default_rng([seed,s,j]) for j in range(3)]
        initial_data=truth_mean+r0.normal(size=(c.batch,c.d))@L.T
        initial=gaussian_fit(initial_data)
        test=truth_mean+rt.normal(size=(c.test_size,c.d))@L.T
        states={m:(initial[0].copy(),initial[1].copy()) for m in METHODS}
        for n in range(c.rounds+1):
            if n:
                real=truth_mean+ra.normal(size=(c.batch,c.d))@L.T
                noise=ra.normal(size=(c.synthetic,c.d)); permutation=ra.permutation(c.batch)
            for m in METHODS:
                if n:
                    if m=='fresh_only': data=real
                    else:
                        mu,cov=states[m]
                        synthetic=mu+noise@np.linalg.cholesky(cov).T
                        data=np.vstack((real[:c.fresh],synthetic))[permutation]
                    states[m]=gaussian_fit(data,states[m],strength if m=='method2' else 0.)
                mean,cov=states[m]
                result[m]['mean'][local,n]=mean; result[m]['covariance'][local,n]=cov
                result[m]['selected_count'][local,n]=c.batch
                if not final_only or n==c.rounds:
                    for k,v in gaussian_metrics(mean,cov,truth_mean,truth_cov,test).items():
                        result[m][k][local,n]=v
    return result
