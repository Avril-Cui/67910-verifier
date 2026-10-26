"""Numerical and recursive-protocol checks; no SciPy dependency."""
import numpy as np
from classification.model import fit, row_stats, sigmoid, predictive_kl, prevalence_intercept
from classification.selection import select_pool
from classification.simulation import Config, MODES, simulate, augment


def test_fit_stationarity_compression_and_degenerate_labels():
    rng=np.random.default_rng(4)
    Z=augment(rng.normal(size=(25,3)))
    ids=rng.integers(0,25,120)
    y=rng.integers(0,2,len(ids)).astype(float)
    counts,successes=row_stats(ids,y,len(Z))
    a=fit(Z,counts,successes,ridge=.03,tolerance=1e-12)
    expanded=Z[ids]
    b=fit(expanded,np.ones(len(y)),y,ridge=.03,tolerance=1e-12)
    np.testing.assert_allclose(a.theta,b.theta,atol=1e-10)
    def literal(theta):
        z=expanded@theta
        return np.mean(np.logaddexp(0.,z)-y*z)+.03*(theta@theta)/2
    step=1e-5
    gradient=np.array([(literal(a.theta+step*e)-literal(a.theta-step*e))/(2*step)
                       for e in np.eye(4)])
    assert np.max(np.abs(gradient))<1e-8
    for target in (0.,1.):
        r=fit(Z,np.ones(len(Z)),np.full(len(Z),target),ridge=1e-4)
        assert np.isfinite(r.theta).all() and r.gradient_norm<1e-8


def test_kl_and_probability_calibration():
    logits=np.array([-1000.,-2.,0.,2.,1000.])
    assert np.isfinite(sigmoid(logits)).all()
    assert predictive_kl(logits,logits)==0
    p,q=sigmoid(np.array([-.7,1.3])),sigmoid(np.array([.1,-2.]))
    expected=np.mean(p*np.log(p/q)+(1-p)*np.log((1-p)/(1-q)))
    np.testing.assert_allclose(predictive_kl(np.array([-.7,1.3]),np.array([.1,-2.])),expected)
    nodes,weights=np.polynomial.hermite.hermgauss(100)
    for prevalence in (.5,.1):
        bias=prevalence_intercept(prevalence,1.5)
        actual=weights@sigmoid(np.sqrt(2)*1.5*nodes+bias)/np.sqrt(np.pi)
        assert abs(actual-prevalence)<1e-8


def test_influence_matches_infinitesimal_row_removal():
    rng=np.random.default_rng(8)
    Z=augment(rng.normal(size=(60,3)))
    y=(rng.random(60)<sigmoid(Z@np.array([1.,-.5,.2,-.3]))).astype(float)
    ridge=.01
    full=fit(Z,np.ones(60),y,ridge,tolerance=1e-12)
    i,epsilon=7,1e-3
    weight=np.ones(60); weight[i]-=epsilon
    changed=fit(Z,weight,weight*y,ridge,full.theta,tolerance=1e-12)
    gradient_i=(sigmoid(Z[i]@full.theta)-y[i])*Z[i]
    predicted=np.linalg.solve(full.hessian,gradient_i+ridge*full.theta)/len(y)
    np.testing.assert_allclose((changed.theta-full.theta)/epsilon,predicted,rtol=2e-3,atol=1e-6)


def test_capped_rescue_and_exact_feasibility():
    rng=np.random.default_rng(19)
    Z=augment(rng.normal(size=(80,3)))
    y=(rng.random(80)<sigmoid(Z@np.array([1.4,.6,-.3,.2]))).astype(float)
    R=augment(rng.normal(size=(150,3)))
    anchor=np.zeros(4)
    ids=np.arange(80)
    probe=select_pool(Z,ids,y,R,anchor,1e-12,search_budget=3,n_min=12)
    delta=probe.visited_min_kl*.75
    assert delta>1e-10
    fixed=select_pool(Z,ids,y,R,anchor,delta,search_budget=3,n_min=12)
    adaptive=select_pool(Z,ids,y,R,anchor,delta,cap=2,search_budget=3,n_min=12)
    assert fixed.mask is None and adaptive.mask is not None and adaptive.relaxed
    assert adaptive.delta_used<=2*delta
    counts,successes=row_stats(ids[adaptive.mask],y[adaptive.mask],len(Z))
    independent=fit(Z,counts,successes,initial=None)
    score=predictive_kl(R@anchor,R@independent.theta)
    np.testing.assert_allclose(score,adaptive.chosen_kl,atol=1e-8)
    assert score<=adaptive.delta_used*(1+1e-8)


def test_recursive_controls_and_disabled_filter():
    for input_mode in ('fixed','fresh'):
        c=Config(d=2,batch_size=24,generations=5,trajectories=2,input_mode=input_mode,
                 reference_size=25,test_size=100,search_budget=3)
        for mode in MODES:
            out=simulate(c,mode,{'fixed':1e6,'adaptive':1e6},seed=4)
            for name in ('method1_fixed','method1_adaptive','random_fixed','random_adaptive'):
                np.testing.assert_allclose(out[name]['parameters'],out['unfiltered']['parameters'],atol=1e-9)
            for policy in ('fixed','adaptive'):
                np.testing.assert_array_equal(out[f'method1_{policy}']['selected_count'],out[f'random_{policy}']['selected_count'])
            if mode!='replenish':
                np.testing.assert_array_equal(out['oracle_real']['parameters'],out['frozen_initial']['parameters'])
            expected=(np.arange(c.generations)+1)*c.batch_size if mode!='replace' else np.full(c.generations,c.batch_size)
            np.testing.assert_array_equal(out['unfiltered']['pool_size'][:,0],expected)
            if mode=='replenish':
                np.testing.assert_array_equal(out['unfiltered']['real_available'][:,0],
                    c.batch_size+np.arange(c.generations)*round(c.real_fraction*c.batch_size))


def test_skip_matching_frozen_reference_and_seed_prefix():
    import classification.simulation as core
    actual=core.select_pool
    references=[]
    def recording(Z,ids,y,R,anchor,*args,**kw):
        references.append((R.copy(),anchor.copy()))
        return actual(Z,ids,y,R,anchor,*args,**kw)
    core.select_pool=recording
    c=Config(d=2,batch_size=30,generations=6,trajectories=1,search_budget=1,
             test_size=80,reference_size=25)
    try:
        out=core.simulate(c,'replenish',{'fixed':1e-12},seed=16)
    finally:
        core.select_pool=actual
    for R,anchor in references:
        np.testing.assert_array_equal(R,references[0][0])
        np.testing.assert_array_equal(anchor,references[0][1])
    skipped=out['method1_fixed']['skipped'][:,0].astype(bool)
    assert skipped.any()
    np.testing.assert_array_equal(skipped,out['random_fixed']['skipped'][:,0].astype(bool))
    for method in ('method1_fixed','random_fixed'):
        for n in np.flatnonzero(skipped):
            np.testing.assert_array_equal(out[method]['parameters'][n],out[method]['parameters'][n-1])
    two=simulate(Config(**{**c.__dict__,'trajectories':2}),'replenish',{'fixed':1e-12},seed=16)
    np.testing.assert_array_equal(out['method1_fixed']['parameters'][:,0],two['method1_fixed']['parameters'][:,0])


def test_unfiltered_matches_literal_stacked_recursion():
    for input_mode in ('fixed','fresh'):
        c=Config(d=2,batch_size=24,generations=5,trajectories=1,input_mode=input_mode,
                 reference_size=20,test_size=70,search_budget=2)
        for mode in MODES:
            seed=7
            rx,rsyn,rreal,rorigin=[np.random.default_rng([seed,0,j]) for j in range(4)]
            Z0=augment(rx.normal(size=(c.batch_size,c.d)))
            direction=rx.normal(size=c.d)
            truth=np.r_[c.slope_norm*direction/np.linalg.norm(direction),prevalence_intercept(c.prevalence,c.slope_norm)]
            y0=(rsyn.random(c.batch_size)<sigmoid(Z0@truth)).astype(float)
            theta=fit(Z0,np.ones(c.batch_size),y0,c.ridge).theta
            real_designs,real_labels=[Z0],[y0]
            designs,labels=[Z0],[y0]
            expected=[theta]
            expected_oracle=[theta]
            for g in range(1,c.generations):
                A=augment(rx.normal(size=(c.batch_size,c.d))) if input_mode=='fresh' else Z0
                nreal=round(c.real_fraction*c.batch_size) if mode=='replenish' else 0
                real=np.zeros(c.batch_size,dtype=bool)
                real[rorigin.permutation(c.batch_size)[:nreal]]=True
                y=(rsyn.random(c.batch_size)<sigmoid(A@theta)).astype(float)
                yr=(rreal.random(c.batch_size)<sigmoid(A@truth)).astype(float)
                y[real]=yr[real]
                designs=[A] if mode=='replace' else designs+[A]
                labels=[y] if mode=='replace' else labels+[y]
                literal_X,literal_y=np.vstack(designs),np.concatenate(labels)
                theta=fit(literal_X,np.ones(len(literal_y)),literal_y,c.ridge,theta).theta
                expected.append(theta)
                if nreal:
                    real_designs.append(A[real]); real_labels.append(yr[real])
                    oracle_X,oracle_y=np.vstack(real_designs),np.concatenate(real_labels)
                    oracle=fit(oracle_X,np.ones(len(oracle_y)),oracle_y,c.ridge,expected_oracle[-1]).theta
                else:
                    oracle=expected_oracle[0]
                expected_oracle.append(oracle)
            result=simulate(c,mode,{'fixed':1e6},seed=seed)
            np.testing.assert_allclose(result['unfiltered']['parameters'][:,0],expected,atol=1e-6,rtol=1e-6)
            np.testing.assert_allclose(result['oracle_real']['parameters'][:,0],expected_oracle,atol=1e-6,rtol=1e-6)
            other=simulate(Config(**{**c.__dict__,'test_size':151}),mode,{'fixed':1e6},seed=seed)
            np.testing.assert_array_equal(other['unfiltered']['parameters'],result['unfiltered']['parameters'])


def test_real_arrival_endpoints():
    for input_mode in ('fixed','fresh'):
        c=Config(d=2,batch_size=24,generations=4,trajectories=1,input_mode=input_mode,
                 reference_size=25,test_size=80,search_budget=3,real_fraction=0.)
        zero=simulate(c,'replenish',{'fixed':.03},seed=12)
        accumulate=simulate(c,'accumulate',{'fixed':.03},seed=12)
        for name in zero:
            np.testing.assert_array_equal(zero[name]['parameters'],accumulate[name]['parameters'])
        all_real=simulate(Config(**{**c.__dict__,'real_fraction':1.}),'replenish',{'fixed':.03},seed=12)
        np.testing.assert_array_equal(all_real['unfiltered']['parameters'],all_real['oracle_real']['parameters'])


def exact_ranking_diagnostic():
    rng=np.random.default_rng(93)
    Z=augment(rng.normal(size=(40,3))); R=augment(rng.normal(size=(100,3)))
    y=(rng.random(40)<sigmoid(Z@np.array([1.,-.5,.3,.2]))).astype(float)
    full=fit(Z,np.ones(40),y)
    anchor=np.zeros(4)
    grad=R.T@(sigmoid(R@full.theta)-.5)/len(R)
    direction=np.linalg.solve(full.hessian,grad)
    approximate=(sigmoid(Z@full.theta)-y)*(Z@direction)
    exact=[]
    for j in range(40):
        mask=np.arange(40)!=j
        f=fit(Z[mask],np.ones(39),y[mask])
        exact.append(predictive_kl(R@anchor,R@f.theta))
    a=np.argsort(np.argsort(approximate)); b=np.argsort(np.argsort(exact))
    return dict(spearman=float(np.corrcoef(a,b)[0,1]),
                approximate_best=int(np.argmin(approximate)),exact_best=int(np.argmin(exact)),
                chosen_vs_best_kl_gap=float(exact[int(np.argmin(approximate))]-min(exact)))


if __name__=='__main__':
    for name,test in list(globals().items()):
        if name.startswith('test_'):
            test(); print(f'ok {name}',flush=True)
    print('Small-pool exact deletion check:',exact_ranking_diagnostic(),flush=True)
