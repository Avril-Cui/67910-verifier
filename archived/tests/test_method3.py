"""Selection checks and independent explicit weighted fits for Method 3."""
import numpy as np
from linear.verifiers import BallVerifiers, make_verifier_offsets, approval_mask, uniform_mask
from linear.linreg_recursion import simulate, MODES, IMPERFECT, VOTING


def test_geometry_and_binary_rule():
    offsets = make_verifier_offsets(5, 3, .2, .4, 17)
    np.testing.assert_allclose(offsets @ offsets.T, .04*(.4*np.ones((3,3))+.6*np.eye(3)), atol=1e-15)
    cfg = BallVerifiers([[.2,0]], radius=.2, slack=.1)
    assert cfg.contains_truth.all()
    X = np.array([[[0.,0.],[0.,0.],[1.,0.]]])
    votes = cfg.votes(X, np.array([[.1,.10001,.4]]), np.array([[[.2,0.]]]))
    np.testing.assert_array_equal(votes[0,:,0], [True,False,True])


def test_ranking_and_random_ties():
    votes = np.tile(np.array([[[1,1],[1,0],[0,0],[1,0]]], dtype=bool),(5000,1,1))
    mask = approval_mask(votes, 2, np.random.default_rng(9))
    assert mask[:,0].all() and not mask[:,2].any()
    assert abs(mask[:,1].mean()-.5) < .03
    assert (mask.sum(axis=1)==2).all()
    eligible = votes[:,:,0]
    single = uniform_mask(eligible,2,np.random.default_rng(0))
    repeated = approval_mask(np.repeat(eligible[:,:,None],3,axis=2),2,np.random.default_rng(0))
    np.testing.assert_array_equal(single,repeated)
    for votes in (np.zeros((2,5,3),dtype=bool),
                  np.array([[[1],[1],[1]], [[1],[0],[0]]],dtype=bool)):
        try:
            approval_mask(votes,2,np.random.default_rng(1))
        except ValueError as exc:
            assert 'at least one approval' in str(exc)
        else:
            raise AssertionError('shortage must fail, including in one trajectory')
    votes = np.array([[[1,0],[0,0],[0,1]]],dtype=bool)
    np.testing.assert_array_equal(approval_mask(votes,2,np.random.default_rng(1)),
                                  [[True,False,True]])



def test_simulation_shortage_has_generation_context():
    for verifier in (IMPERFECT, VOTING):
        cfg = BallVerifiers([[0., 0., 0.]], radius=0., slack=0.)
        try:
            simulate(3,12,1.,2,2,'replace',False,candidate_size=1000,k=8,
                     verifier=verifier,verifier_config=cfg)
        except ValueError as exc:
            assert 'generation 2, replace/' in str(exc)
            assert 'need k=8' in str(exc)
        else:
            raise AssertionError('zero tolerance must fail on this Gaussian draw')


def test_explicit_weighted_fit():
    # Independently retain actual rows/labels and sort integer votes with tie keys.
    for mode in MODES:
        for reestimate in (False,True):
            for verifier in (IMPERFECT,VOTING):
                d,N,M,k,gens,seed = 3,12,80,8,5,12
                cfg = BallVerifiers(make_verifier_offsets(d,2,.1), .1, 2.)
                if verifier == IMPERFECT:
                    cfg = cfg.subset([0])
                rng = np.random.default_rng(seed)
                rr = np.random.default_rng([seed,1])
                rs = np.random.default_rng([seed,2])
                X0 = rng.standard_normal((1,N,d))[0]
                truth = rng.standard_normal((1,d))[0]
                X = np.random.default_rng([seed,3]).standard_normal((1,M,d))[0]
                centers = truth+cfg.offsets
                w,scale = truth.copy(),1.
                errors,variances = [],[]
                for n in range(gens):
                    inputs = X0 if n==0 else X
                    y = inputs@w+scale*rng.standard_normal((1,len(inputs)))[0]
                    if n==0:
                        A,b,weights = inputs.copy(),y.copy(),np.ones(N)
                    else:
                        votes = np.abs(y[:,None]-inputs@centers.T) <= np.linalg.norm(inputs,axis=1)[:,None]*cfg.radius+cfg.slack
                        ties = rs.random(M)
                        if verifier==VOTING:
                            selected = np.lexsort((ties,-votes.sum(axis=1)))[:k]
                        else:
                            assert votes[:,0].sum()>=k
                            selected = np.argsort(np.where(votes[:,0],ties,np.inf))[:k]
                        newX,newY = inputs[selected],y[selected]
                        if mode=='replace':
                            A,b,weights = newX,newY,np.ones(k)
                        else:
                            if mode=='replenish':
                                weights *= .4/weights.sum()
                                new_weights = np.full(k,.4/k)
                            else:
                                new_weights = np.ones(k)
                            A,b,weights = np.vstack([A,newX]),np.r_[b,newY],np.r_[weights,new_weights]
                            if mode=='replenish':
                                realY = X0@truth+rr.standard_normal((1,N))[0]
                                A,b,weights = np.vstack([A,X0]),np.r_[b,realY],np.r_[weights,np.full(N,.2/N)]
                    w = np.linalg.lstsq(A*np.sqrt(weights[:,None]),b*np.sqrt(weights),rcond=None)[0]
                    G = A.T@(weights[:,None]*A)
                    K = A.T@(weights[:,None]**2*A)
                    s2 = np.sum(weights*(b-A@w)**2)/(weights.sum()-np.trace(np.linalg.solve(G,K)))
                    errors.append(np.sum((w-truth)**2)); variances.append(s2)
                    if reestimate:
                        scale=np.sqrt(s2)
                result=simulate(d,N,1.,gens,1,mode,reestimate,seed=seed,candidate_size=M,k=k,verifier=verifier,verifier_config=cfg)
                np.testing.assert_allclose(result.err[:,0],errors,atol=1e-12)
                np.testing.assert_allclose(result.sigma2[:,0],variances,atol=1e-12)


if __name__=='__main__':
    for name,fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok ',name)
