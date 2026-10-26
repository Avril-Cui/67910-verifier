"""Moving-reference threshold selection; no truth or provenance in selector."""
from dataclasses import dataclass
import numpy as np
from classification.model import fit,sigmoid,predictive_kl,prevalence_intercept
from classification.simulation import augment
from week2.core import metric_values,SCALARS


@dataclass
class Selected:
    ids: np.ndarray | None
    theta: np.ndarray
    divergence: float
    used: float
    relaxed: bool
    fits: int


def select(Z,y,R,previous,delta,cap,budget,priority,ridge=1e-4,steps=24):
    """Maximize visited feasible cardinality <= budget along a deletion path.

Exact refits determine feasibility. If none meets delta, a capped variant picks
the visited budget-valid subset with smallest KL, provided KL<=cap*delta.
Otherwise skip the update. Never train on a threshold-violating subset.
"""
    minimum=min(budget,max(Z.shape[1]+1,2*Z.shape[1]))
    if not (0<delta<np.inf and cap>=1 and np.isfinite(cap)
            and Z.shape[1]<budget<=len(y) and steps>=1):
        raise ValueError('invalid selection settings')
    rows=np.arange(len(y)); ref=R@previous; q=sigmoid(ref)
    current=fit(Z,np.ones(len(y)),y,ridge,previous); fits=1; best=None
    chunk=max(1,int(np.ceil((len(y)-minimum)/steps)))
    while True:
        D=predictive_kl(ref,R@current.theta)
        if len(rows)<=budget:
            if best is None or D<best[0]:
                best=(D,rows.copy(),current.theta.copy())
            if D<=delta*(1+1e-10):
                return Selected(rows.copy(),current.theta,D,delta,False,fits)
        if len(rows)==minimum: break
        derivative=R.T@(sigmoid(R@current.theta)-q)/len(R)
        direction=np.linalg.solve(current.hessian,derivative)
        score=(sigmoid(Z[rows]@current.theta)-y[rows])*(Z[rows]@direction)
        order=np.lexsort((priority[rows],score))
        remove=min(chunk,len(rows)-minimum)
        # Visit exactly the maximum training budget before smaller subsets.
        if len(rows)>budget: remove=min(remove,len(rows)-budget)
        rows=rows[order[remove:]]
        current=fit(Z[rows],np.ones(len(rows)),y[rows],ridge,current.theta); fits+=1
    if best is not None and best[0]<=cap*delta*(1+1e-10):
        D,ids,theta=best
        return Selected(ids,theta,D,max(delta,D),D>delta,fits)
    return Selected(None,previous.copy(),0.,delta,False,fits)


def simulate(c,delta,cap,seed,start,count,final_only=False):
    """A filter and an autonomous count-/skip-matched random control."""
    names=('filter','matched_random'); shape=(count,c.rounds+1)
    keys=SCALARS+('skipped','relaxed','delta_used')
    result={m:{k:np.full(shape,np.nan) for k in keys} for m in names}
    for m in names:
        result[m]['parameters']=np.empty(shape+(c.d+1,))
        result[m]['indices']=np.full(shape+(c.budget,),-1,dtype=np.int32)
    truth=np.r_[1.5,np.zeros(c.d-1),prevalence_intercept(c.prevalence,1.5)]
    for local,s in enumerate(range(start,start+count)):
        r0,ra,rr,rt,rp=[np.random.default_rng([seed,s,j]) for j in range(5)]
        Z0=augment(r0.normal(size=(c.initial_size,c.d)))
        y0=(r0.random(c.initial_size)<sigmoid(Z0@truth)).astype(float)
        initial=fit(Z0,np.ones(len(y0)),y0,c.ridge).theta
        R=augment(rr.normal(size=(c.reference_size,c.d)))
        test=augment(rt.normal(size=(c.test_size,c.d)))
        test_y=(rt.random(c.test_size)<sigmoid(test@truth)).astype(float)
        state={m:initial.copy() for m in names}
        for n in range(c.rounds+1):
            if n:
                Z=augment(ra.normal(size=(c.arrivals,c.d)))
                origin=np.zeros(c.arrivals,dtype=bool)
                origin[ra.permutation(c.arrivals)[:c.fresh_count]]=True
                fresh=(ra.random(c.arrivals)<sigmoid(Z@truth)).astype(float)
                uniform=ra.random(c.arrivals); priority=rp.random(c.arrivals)
                y=(uniform<sigmoid(Z@state['filter'])).astype(float); y[origin]=fresh[origin]
                chosen=select(Z,y,R,state['filter'],delta,cap,c.budget,priority,c.ridge)
                selected_count=0 if chosen.ids is None else len(chosen.ids)
            for m in names:
                r=result[m]; previous=state[m]; ids=None; gradient=np.nan
                if not n:
                    theta=initial.copy(); skipped=False; relaxed=False; used=delta; fits=0
                else:
                    skipped=chosen.ids is None; relaxed=chosen.relaxed; used=chosen.used
                    fits=chosen.fits if m=='filter' else int(not skipped)
                    if skipped: theta=previous.copy()
                    elif m=='filter': ids=chosen.ids; theta=chosen.theta
                    else:
                        ids=np.argsort(priority,kind='stable')[:selected_count]
                        y=(uniform<sigmoid(Z@previous)).astype(float); y[origin]=fresh[origin]
                        theta=fit(Z[ids],np.ones(len(ids)),y[ids],c.ridge,previous).theta
                    if ids is not None:
                        # Both learners' labels come from their own previous state.
                        y=(uniform<sigmoid(Z@previous)).astype(float); y[origin]=fresh[origin]
                        grad=Z[ids].T@(sigmoid(Z[ids]@theta)-y[ids])/len(ids)+c.ridge*theta
                        gradient=float(np.max(np.abs(grad)))
                        assert gradient<=1.1e-8
                        r['indices'][local,n,:len(ids)]=ids
                        r['selected_real_share'][local,n]=origin[ids].mean()
                        r['retained_real_fraction'][local,n]=origin[ids].sum()/c.fresh_count if c.fresh_count else np.nan
                state[m]=theta; r['parameters'][local,n]=theta
                r['selected_count'][local,n]=c.initial_size if not n else selected_count
                r['skipped'][local,n]=skipped; r['relaxed'][local,n]=relaxed
                r['delta_used'][local,n]=used; r['fit_count'][local,n]=fits
                r['gradient_norm'][local,n]=gradient
                r['step_kl'][local,n]=predictive_kl(R@previous,R@theta)
                r['anchor_kl'][local,n]=predictive_kl(R@initial,R@theta)
                if m=='filter' and n:
                    assert r['step_kl'][local,n]<=used*(1+1e-10)+1e-13
                    assert used<=cap*delta*(1+1e-10)
        for m in names:
            for n in ([c.rounds] if final_only else range(c.rounds+1)):
                for key,value in metric_values(result[m]['parameters'][local,n],test,truth,test_y).items():
                    result[m][key][local,n]=value
    return result
