"""Method 1 checks against literal Gaussian fitting and stored weighted data."""
import numpy as np
from linear.linreg_recursion import simulate, MODES
from linear.kl_selection import Moments, gaussian_kl, select_batch
from linear.method1 import simulate_method1, null_reference_kl, calibrate_deltas


def literal_gaussian(rows, weights, ridge=1e-6):
    mean = np.average(rows, axis=0, weights=weights)
    cov = ((rows-mean).T * weights) @ (rows-mean) / np.sum(weights)
    return mean, cov + ridge*np.eye(rows.shape[1])


def literal_kl(ref, rows, weights):
    m0, c0 = literal_gaussian(ref, np.ones(len(ref)))
    m, c = literal_gaussian(rows, weights)
    # Independent inverse-based formula for small test matrices.
    inverse = np.linalg.inv(c)
    return .5*(np.trace(inverse@c0) + (m-m0)@inverse@(m-m0) - len(m)
               + np.linalg.slogdet(c)[1] - np.linalg.slogdet(c0)[1])


def test_gaussian_kl_and_moments():
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(8,3)), rng.normal(size=(12,3))
    moments = Moments.from_rows(a).scaled(.2).merge(Moments.from_rows(b).scaled(.7))
    mean, cov = literal_gaussian(np.vstack([a,b]), np.r_[np.full(8,.2), np.full(12,.7)])
    np.testing.assert_allclose(moments.gaussian(1e-6)[0], mean)
    np.testing.assert_allclose(moments.gaussian(1e-6)[1], cov)
    assert abs(gaussian_kl(np.zeros(2), np.eye(2), np.ones(2), 2*np.eye(2)) - np.log(2)) < 1e-12
    assert gaussian_kl(mean,cov,mean,cov) < 1e-12


def test_greedy_matches_literal_removals():
    rng = np.random.default_rng(14)
    ref = rng.normal(size=(100,3))
    candidates = rng.normal(size=(14,3)); candidates[:4] += 4
    old = rng.normal(size=(9,3))
    for mode in MODES:
        background = None if mode=='replace' else Moments.from_rows(old).scaled(.6/9 if mode=='replenish' else 1.)
        mass = .4 if mode=='replenish' else None
        def score(indices):
            new = candidates[indices]
            if mode=='replace':
                return literal_kl(ref,new,np.ones(len(new)))
            weights = (np.r_[np.full(9,.6/9), np.full(len(new),.4/len(new))]
                       if mode=='replenish' else np.ones(9+len(new)))
            return literal_kl(ref,np.vstack([old,new]),weights)
        # Infeasible delta forces a full greedy path down to the minimum.
        choice = select_batch(candidates,Moments.from_rows(ref),delta=0,n_min=5,
                              background=background,synthetic_mass=mass,on_infeasible='keep_min')
        indices = list(range(14))
        while len(indices)>5:
            trials = [indices[:j]+indices[j+1:] for j in range(len(indices))]
            indices = trials[int(np.argmin([score(t) for t in trials]))]
        np.testing.assert_array_equal(np.flatnonzero(choice.mask),indices)
        np.testing.assert_allclose(choice.kl,score(indices),rtol=1e-9)
        assert not choice.feasible
        # Threshold between full-set and best-deletion KL must stop after one deletion.
        full=score(list(range(14)))
        best=min(score([j for j in range(14) if j!=i]) for i in range(14))
        assert best < full
        one=select_batch(candidates,Moments.from_rows(ref),delta=(full+best)/2,n_min=5,
                         background=background,synthetic_mass=mass)
        assert one.mask.sum()==13 and one.feasible
    with np.testing.assert_raises_regex(ValueError,'infeasible'):
        select_batch(candidates,Moments.from_rows(ref),delta=0,n_min=5)


def test_unconstrained_matches_existing_simulator():
    for mode in MODES:
        for reest in (False,True):
            for M in (12,20):
                args=dict(d=3,T=12,sigma=.7,n_gens=8,n_seeds=3,mode=mode,
                          reestimate_sigma=reest,seed=7,candidate_size=M)
                expected=simulate(**args)
                actual=simulate_method1(**args,delta=np.inf)
                np.testing.assert_allclose(actual.err,expected.err,rtol=1e-8,atol=1e-12)
                np.testing.assert_allclose(actual.sigma2,expected.sigma2,rtol=1e-8,atol=1e-12)
                assert np.all(actual.accepted_counts[1:]==M)


def test_selected_recursion_against_stored_rows():
    d,N0,M,S,N=3,12,16,2,6
    for reference in ('initial','independent'):
        for mode in MODES:
            for reest in (False,True):
                result=simulate_method1(d,N0,.7,N,S,mode,reest,seed=9,candidate_size=M,
                                        delta=.25,n_min=6,on_infeasible='keep_min',record_masks=True,
                                        reference=reference)
                rng=np.random.default_rng(9); real=np.random.default_rng([9,1]); ref_rng=np.random.default_rng([9,5])
                xr=rng.normal(size=(S,N0,d)); truth=rng.normal(size=(S,d))
                xc=np.random.default_rng([9,3]).normal(size=(S,M,d))
                xref=ref_rng.normal(size=(S,100,d))
                yref=np.einsum('srd,sd->sr',xref,truth)+.7*ref_rng.normal(size=(S,100))
                w=truth.copy(); scale=np.full(S,.7); batches=[[] for _ in range(S)]
                for n in range(N):
                    X=xr if n==0 else xc
                    y=np.einsum('smd,sd->sm',X,w)+scale[:,None]*rng.normal(size=(S,len(X[0])))
                    fresh=(np.einsum('smd,sd->sm',xr,truth)+.7*real.normal(size=(S,N0))
                           if n>0 and mode=='replenish' else None)
                    if n==0 and reference=='initial':
                        ref_rows=[np.column_stack([xr[s],y[s]]) for s in range(S)]
                    elif n==0:
                        ref_rows=[np.column_stack([xref[s],yref[s]]) for s in range(S)]
                    for s in range(S):
                        mask=np.ones(N0,dtype=bool) if n==0 else result.selected_masks[n,s]
                        z=np.column_stack([X[s,mask],y[s,mask]])
                        if n==0 or mode=='replace':
                            batches[s]=[(z,1.)]
                        elif mode=='accumulate':
                            batches[s].append((z,1.))
                        else:
                            mass=sum(len(zb)*wt for zb,wt in batches[s])
                            batches[s]=[(zb,.4*wt/mass) for zb,wt in batches[s]]
                            batches[s]+=[(z,.4/len(z)),(np.column_stack([xr[s],fresh[s]]),.2/N0)]
                        all_z=np.vstack([zb for zb,_ in batches[s]])
                        wt=np.concatenate([np.full(len(zb),v) for zb,v in batches[s]])
                        xx,yy=all_z[:,:d],all_z[:,d]
                        w[s]=np.linalg.lstsq(xx*np.sqrt(wt[:,None]),yy*np.sqrt(wt),rcond=None)[0]
                        G=(xx.T*wt)@xx; K=(xx.T*wt**2)@xx
                        s2=np.sum(wt*(yy-xx@w[s])**2)/(wt.sum()-np.trace(np.linalg.solve(G,K)))
                        np.testing.assert_allclose(result.err[n,s],np.sum((w[s]-truth[s])**2),rtol=1e-8,atol=1e-12)
                        np.testing.assert_allclose(result.sigma2[n,s],s2,rtol=1e-8,atol=1e-12)
                        kl=literal_kl(ref_rows[s],all_z,wt)
                        np.testing.assert_allclose(result.mixture_kl[n,s],kl,rtol=1e-8,atol=1e-12)
                        if n>0:
                            assert result.feasible[n,s] == (kl <= .25)
                        if reest: scale[s]=np.sqrt(s2)


def test_initial_reference_starts_at_zero():
    for mode in MODES:
        r=simulate_method1(3,12,.7,4,3,mode,False,seed=2,delta=np.inf)
        assert np.all(r.mixture_kl[0] < 1e-10)
    # The initial reference never consumes the independent reference stream.
    a=simulate_method1(3,12,.7,4,3,'replace',True,seed=2,delta=np.inf,reference_size=50)
    b=simulate_method1(3,12,.7,4,3,'replace',True,seed=2,delta=np.inf,reference_size=500)
    np.testing.assert_array_equal(a.mixture_kl,b.mixture_kl)


def test_null_reference_kl():
    d,N0,M,S=3,12,16,4
    values=null_reference_kl(d,N0,S,seed=5,candidate_size=M)
    rng=np.random.default_rng([5,6])
    X0=rng.standard_normal((S,N0,d)); Xc=rng.standard_normal((S,M,d))
    y0=rng.standard_normal((S,N0)); yc=rng.standard_normal((S,M))
    w=np.array([.5,-2.,1.]); sigma=1.7
    for s in range(S):
        expected=literal_kl(np.column_stack([X0[s],y0[s]]),np.column_stack([Xc[s],yc[s]]),np.ones(M))
        np.testing.assert_allclose(values[s],expected,rtol=1e-8)
        # Invariance: the same draw with any w_star and sigma gives the same KL.
        moved=literal_kl(np.column_stack([X0[s],X0[s]@w+sigma*y0[s]]),
                         np.column_stack([Xc[s],Xc[s]@w+sigma*yc[s]]),np.ones(M))
        np.testing.assert_allclose(moved,expected,rtol=1e-5)
    assert np.all(values>0)


def test_per_generation_delta():
    kw=dict(d=3,T=12,sigma=.7,n_gens=5,n_seeds=3,reestimate_sigma=True,seed=4,
            n_min=6,on_infeasible='keep_min')
    for mode in MODES:
        scalar=simulate_method1(**kw,mode=mode,delta=.3)
        array=simulate_method1(**kw,mode=mode,delta=np.full(5,.3))
        np.testing.assert_array_equal(scalar.err,array.err)
        # Only generation 3 is constrained: other generations keep every candidate.
        one=simulate_method1(**kw,mode=mode,delta=[np.inf,np.inf,0.,np.inf,np.inf])
        assert np.all(one.accepted_counts[[1,3,4]]==12) and np.all(one.accepted_counts[2]==6)


def test_calibrated_deltas_have_requested_null_violation_rate():
    d,T,G,q=3,12,6,.9
    for mode in MODES:
        deltas=calibrate_deltas(q,d,T,G,600,mode,seed=1)
        assert np.isinf(deltas[0]) and np.all(np.isfinite(deltas[1:]))
        # Fresh null runs on a disjoint stream exceed delta_n about (1 - q) of the time.
        null=simulate_method1(d,T,1.,G,600,mode,False,delta=np.inf,seed=2,null_labels=True)
        rate=(null.mixture_kl[1:]>deltas[1:,None]).mean()
        assert abs(rate-(1-q))<.04, (mode,rate)
    # Accumulation's floor falls below replacement's: the pooled data includes Y_1.
    assert calibrate_deltas(q,d,T,G,600,'accumulate',seed=1)[-1] < calibrate_deltas(q,d,T,G,600,'replace',seed=1)[-1]


def test_validation_and_failure():
    with np.testing.assert_raises(ValueError):
        simulate_method1(3,12,1.,3,1,'replace',False,delta=[.1,.2])
    with np.testing.assert_raises(ValueError):
        simulate_method1(3,12,1.,2,1,'replace',False,reference='independent',reference_size=2)
    for kw in ({'n_min':3},{'reference':'other'},{'delta':-1},{'ridge':0},{'on_infeasible':'ignore'}):
        with np.testing.assert_raises(ValueError):
            simulate_method1(3,12,1.,2,1,'replace',False,**kw)
    with np.testing.assert_raises_regex(ValueError,'generation 2, simulation 0'):
        simulate_method1(3,12,1.,2,1,'replace',False,delta=0)


if __name__=='__main__':
    for name,fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok',name)
