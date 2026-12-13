"""Paired frozen policy diagnosis; never changes training or informs the agent."""
import csv
from qd import Agent,Grid,evaluate

def main():
    with open('pilot/diagnosis.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(('seed','lambda_eval','success','length','reward','fall_rate','bump_rate','eval_steps','best'))
        for seed in range(2026121201,2026121231):
            env=Grid(10,10,'obstacles','A',seed)
            ag=Agent(env.n,'QD-Min',seed)
            s=env.start; n=0
            for t in range(7500):
                a=ag.act(s)
                nxt,r,done,_=env.transitions[s][a]
                ag.update(s,a,r,nxt,done)
                n+=1
                if done or n==env.horizon: s=env.start; n=0
                else: s=nxt
            for lam in (1.,.5,.1,0.):
                ag.scores=lambda s:[q+lam*d for q,d in zip(ag.q[s],ag.d[s])]
                w.writerow((seed,lam,*evaluate(env,ag,seed),env.best))
if __name__=='__main__': main()
