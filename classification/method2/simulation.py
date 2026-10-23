"""Autonomous logistic recursion with KL-regularized fits and hidden origins."""
from dataclasses import dataclass
import numpy as np
from classification.model import fit, sigmoid, predictive_kl, evaluate, prevalence_intercept
from classification.simulation import augment
from classification.gradient.core import arrival_gradient_step
from classification.method2.model import fit_regularized

MODES=('replace','accumulate','replenish')
POLICIES=('history_frozen','history_previous','arrivals_frozen','arrivals_previous')
METRICS=('excess_ce','cross_entropy','sampled_cross_entropy','accuracy','brier','prevalence',
         'predictive_entropy','minority_recall','parameter_norm','initial_kl','step_kl',
         'penalty_kl','penalty_value','data_ce','objective','stationarity','fit_iterations',
         'supervised_rows','available_rows','step_fraction')


@dataclass(frozen=True)
class Config:
    d: int = 5
    batch_size: int = 200
    generations: int = 50
    trajectories: int = 200
    input_mode: str = 'fixed'
    prevalence: float = .5
    real_fraction: float = .2  # simulator only, never passed to fitting
    ridge: float = 1e-4
    reference_size: int = 256
    test_size: int = 4096

    def validate(self):
        if (self.input_mode not in ('fixed','fresh') or self.d < 1
                or self.batch_size < 2*(self.d+1) or self.generations < 2
                or self.trajectories < 1 or not 0 < self.prevalence < 1
                or not 0 <= self.real_fraction <= 1 or self.ridge <= 0
                or self.reference_size < 1 or self.test_size < 2):
            raise ValueError('invalid Method 2 experiment configuration')


def simulate(c,mode,strengths,seed=0,controls=True,final_only=False,trace=False):
    c.validate()
    if (mode not in MODES or not strengths or any(n not in POLICIES for n in strengths)
            or any(not np.isfinite(v) or v < 0 for v in strengths.values())):
        raise ValueError('invalid regime or regularization strengths')
    names=list(strengths)
    if controls:
        names+=['unfiltered_history','unfiltered_arrivals','online_gradient']
    outputs=names+(['frozen_initial','oracle_real'] if controls else [])
    result={n:{k:np.full((c.generations,c.trajectories),np.nan) for k in METRICS} for n in outputs}
    for n in outputs:
        result[n]['parameters']=np.zeros((c.generations,c.trajectories,c.d+1))
    result['_audit']=dict(reference_Z=np.zeros((c.trajectories,c.reference_size,c.d+1)))
    if trace:
        result['_trace']={n:[] for n in names}
    intercept=prevalence_intercept(c.prevalence,1.5)
    nreal=round(c.real_fraction*c.batch_size) if mode=='replenish' else 0
    for s in range(c.trajectories):
        rx,ry,rorigin,_,rref,rtest,rtuninglabels=[np.random.default_rng([seed,s,j]) for j in range(7)]
        initial_Z=augment(rx.normal(size=(c.batch_size,c.d)))
        direction=rx.normal(size=c.d)
        truth=np.r_[1.5*direction/np.linalg.norm(direction),intercept]
        initial_y=(ry.random(c.batch_size)<sigmoid(initial_Z@truth)).astype(float)
        initial_fit=fit(initial_Z,np.ones(c.batch_size),initial_y,c.ridge)
        initial_theta=initial_fit.theta
        R=augment(rref.normal(size=(c.reference_size,c.d)))
        result['_audit']['reference_Z'][s]=R
        test_Z=augment(rtest.normal(size=(c.test_size,c.d)))
        truth_logits=test_Z@truth
        truth_prob=sigmoid(truth_logits)
        test_y=(rtuninglabels.random(c.test_size)<truth_prob).astype(float)
        states={n:initial_theta.copy() for n in names}
        history_successes={n:initial_y.copy() for n in names}
        history_counts=np.ones(c.batch_size)
        oracle_counts,oracle_successes=np.ones(c.batch_size),initial_y.copy()
        oracle_theta=initial_theta.copy()
        Z=initial_Z.copy()
        risk_cache={}

        def risk(theta):
            key=theta.tobytes()
            if key not in risk_cache:
                r=evaluate(theta,test_Z,truth_logits,truth_prob)
                a=test_Z@theta
                r['sampled_cross_entropy']=float(np.mean(np.logaddexp(0.,a)-test_y*a))
                risk_cache[key]=r
            return risk_cache[key]

        for g in range(c.generations):
            if g:
                if c.input_mode=='fresh':
                    arrival_Z=augment(rx.normal(size=(c.batch_size,c.d)))
                    if mode=='replace':
                        Z=arrival_Z
                        ids=np.arange(c.batch_size)
                        history_counts=np.zeros(c.batch_size)
                        for n in names:
                            history_successes[n]=np.zeros(c.batch_size)
                    else:
                        ids=np.arange(len(Z),len(Z)+c.batch_size)
                        Z=np.vstack((Z,arrival_Z))
                        history_counts=np.pad(history_counts,(0,c.batch_size))
                        oracle_counts=np.pad(oracle_counts,(0,c.batch_size))
                        oracle_successes=np.pad(oracle_successes,(0,c.batch_size))
                        for n in names:
                            history_successes[n]=np.pad(history_successes[n],(0,c.batch_size))
                else:
                    arrival_Z,ids=initial_Z,np.arange(c.batch_size)
                    if mode=='replace':
                        history_counts=np.zeros(c.batch_size)
                        for n in names:
                            history_successes[n]=np.zeros(c.batch_size)
                real=np.zeros(c.batch_size,dtype=bool)
                real[rorigin.permutation(c.batch_size)[:nreal]]=True
                u_syn,u_real=ry.random(c.batch_size),ry.random(c.batch_size)
                real_y=(u_real<sigmoid(arrival_Z@truth)).astype(float)
                new_counts=np.bincount(ids,minlength=len(Z)).astype(float)
                history_counts+=new_counts
            cache={}
            for name in names:
                previous=states[name].copy()
                strength=strengths.get(name,0.)
                scope='arrivals' if name.startswith('arrivals_') or name=='unfiltered_arrivals' else 'history'
                reference=initial_theta if name.endswith('_frozen') else previous
                fraction=np.nan
                if g:
                    y=(u_syn<sigmoid(arrival_Z@previous)).astype(float)
                    y[real]=real_y[real]
                    new_successes=np.bincount(ids,weights=y,minlength=len(Z))
                    history_successes[name]+=new_successes
                    cc=history_counts if scope=='history' else new_counts
                    ss=history_successes[name] if scope=='history' else new_successes
                    if name=='online_gradient':
                        theta,_,fraction=arrival_gradient_step(previous,arrival_Z,y,R,
                            step=.1,delta=.02,ridge=c.ridge)
                        fitted=None
                        cc,ss=new_counts,new_successes
                    else:
                        q=sigmoid(R@reference)
                        key=(scope if mode!='replace' else 'replace',strength,ss.tobytes(),
                             q.tobytes() if strength else b'')
                        if key not in cache:
                            # Omit zero-weight historical rows before augmentation.
                            # This leaves the objective unchanged and keeps an
                            # arrival-only fit independent of archive size.
                            active=cc>0
                            cache[key]=fit_regularized(Z[active],cc[active],ss[active],R,q,
                                                       strength,c.ridge,previous)
                        fitted=cache[key]
                        theta=fitted.theta
                    states[name]=theta
                else:
                    theta=previous
                    cc,ss=history_counts,initial_y
                    fitted=initial_fit
                r=result[name]
                r['parameters'][g,s]=theta
                r['available_rows'][g,s]=history_counts.sum()
                r['supervised_rows'][g,s]=cc.sum()
                r['initial_kl'][g,s]=predictive_kl(R@initial_theta,R@theta)
                r['step_kl'][g,s]=predictive_kl(R@previous,R@theta)
                penalty=predictive_kl(R@reference,R@theta) if g else 0.
                r['penalty_kl'][g,s],r['penalty_value'][g,s]=penalty,strength*penalty
                active=cc>0
                a=Z[active]@theta
                data_ce=float((cc[active]@np.logaddexp(0.,a)-ss[active]@a)/cc.sum())
                r['data_ce'][g,s]=data_ce
                r['objective'][g,s]=data_ce+strength*penalty+.5*c.ridge*(theta@theta)
                r['step_fraction'][g,s]=fraction
                if fitted:
                    r['stationarity'][g,s],r['fit_iterations'][g,s]=fitted.gradient_norm,fitted.iterations
                if not final_only or g==c.generations-1:
                    for k,v in risk(theta).items():
                        r[k][g,s]=v
                if trace:
                    result['_trace'][name].append(dict(s=s,g=g,Z=Z.copy(),counts=cc.copy(),
                        successes=np.asarray(ss).copy(),reference=reference.copy(),
                        reference_Z=R.copy(),strength=strength if g else 0.))
            if controls:
                if g and nreal:
                    oracle_counts+=np.bincount(ids[real],minlength=len(Z))
                    oracle_successes+=np.bincount(ids[real],weights=real_y[real],minlength=len(Z))
                    oracle_theta=fit(Z,oracle_counts,oracle_successes,c.ridge,oracle_theta).theta
                for name,theta in [('frozen_initial',initial_theta),('oracle_real',oracle_theta)]:
                    result[name]['parameters'][g,s]=theta
                    if not final_only or g==c.generations-1:
                        for k,v in risk(theta).items():
                            result[name][k][g,s]=v
    return result
