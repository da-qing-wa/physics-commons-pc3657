import sys, glob, numpy as np, torch
sys.path.insert(0, 'code'); import fdu
np.set_printoptions(precision=4, suppress=True, linewidth=170)
def ptrace(rho, dims, keep):
    n=len(dims); r=rho.reshape(dims+dims)
    for k in sorted([i for i in range(n) if i not in keep], reverse=True):
        r=np.trace(r,axis1=k,axis2=k+r.ndim//2)
    d=int(np.prod([dims[i] for i in keep])); return r.reshape(d,d)
def chans(U,q):
    I=np.eye(q); L=np.zeros((q*q,q*q),complex); P=np.zeros((q*q,q*q),complex)
    for b0 in range(q):
        for b1 in range(q):
            A=np.zeros((q,q)); A[b0,b1]=1
            out=U@np.kron(A,I/q)@U.conj().T
            L[:,q*b0+b1]=ptrace(out,[q,q],[1]).ravel(); P[:,q*b0+b1]=ptrace(out,[q,q],[0]).ravel()
    return L,P
def report(name,U,q):
    s=fdu.summary(U,q)
    print(f"{name}: res={sum(v**2 for k,v in s.items() if k[0] in 'YZ'):.2e} chanU={s['chan_U']:.3f} chanSUS={s['chan_SUS']:.3f}")
    for o in ('U','SUS'):
        V=fdu.orient(torch.tensor(U),q,o).reshape(q*q,q*q).numpy()
        L,P=chans(V,q)
        print('   ',o,'Λ sv',np.linalg.svd(L,compute_uv=False).round(3),' Ψ sv',np.linalg.svd(P,compute_uv=False).round(3))
if __name__=='__main__':
    if len(sys.argv) == 2:
        # Check the saved q=4 candidate without needing the paper's LaTeX source.
        U = np.load(sys.argv[1], allow_pickle=False)
        delta = np.eye(4).ravel()
        for o in ('U', 'SUS'):
            V = fdu.orient(torch.tensor(U),4,o).reshape(16,16).numpy()
            L,P = chans(V,4)
            for name,C in (('Ψ',P),('Λ',L)):
                sv = np.linalg.svd(C - np.outer(delta,delta)/4, compute_uv=False)
                print(f"{name}_{o} traceless: {sv[0]:.12f} {sv[1]:.8f}")
        sys.exit()
    from validate_record import grab
    report('C1',grab('eq:FDU3_cliff_rank_4')/2,4)
    report('C2',grab('eq:FDU3_cliff_rank_8')/(2*np.sqrt(2)),4)
    for f in sorted(glob.glob('results/q2_nonDU2/*.npy'))[:1]:
        report(f,np.load(f),2)
