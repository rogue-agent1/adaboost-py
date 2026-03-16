#!/usr/bin/env python3
"""AdaBoost — adaptive boosting with decision stumps."""
import math

class Stump:
    def __init__(self): self.feature=0;self.threshold=0;self.polarity=1;self.alpha=0
    def predict(self,x): return 1 if self.polarity*(x[self.feature]-self.threshold)>0 else -1

class AdaBoost:
    def __init__(self, n_estimators=10): self.T=n_estimators; self.stumps=[]
    def fit(self, X, y):
        n=len(X);d=len(X[0]);w=[1/n]*n
        for _ in range(self.T):
            best_err,s=float('inf'),Stump()
            for f in range(d):
                vals=sorted(set(X[i][f] for i in range(n)))
                for i in range(len(vals)-1):
                    t=(vals[i]+vals[i+1])/2
                    for pol in [1,-1]:
                        preds=[1 if pol*(X[j][f]-t)>0 else -1 for j in range(n)]
                        err=sum(w[j] for j in range(n) if preds[j]!=y[j])
                        if err<best_err: best_err=err;s=Stump();s.feature=f;s.threshold=t;s.polarity=pol
            eps=max(best_err,1e-10);s.alpha=0.5*math.log((1-eps)/eps)
            preds=[s.predict(X[i]) for i in range(n)]
            w=[w[i]*math.exp(-s.alpha*y[i]*preds[i]) for i in range(n)]
            wsum=sum(w);w=[wi/wsum for wi in w]
            self.stumps.append(s)
    def predict(self,x):
        return 1 if sum(s.alpha*s.predict(x) for s in self.stumps)>=0 else -1

def main():
    X=[[i,i] for i in range(10)];y=[-1,-1,-1,-1,-1,1,1,1,1,1]
    ab=AdaBoost(5);ab.fit(X,y)
    print(f"Predict [2,2]:{ab.predict([2,2])}, [8,8]:{ab.predict([8,8])}")

if __name__=="__main__":main()
