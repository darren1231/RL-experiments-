"""Model-free QD-Learning v0.1. Python standard library runner."""
import argparse,csv,hashlib,json,math,random,time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ACTIONS=range(4)
DIRS=((-1,0),(1,0),(0,-1),(0,1))
ARMS=('QL','SARSA','ExpectedSARSA','DoubleQL','QD-Min','QD-Decay','QL+D','Random','Positive','QD-Immediate','QD-Mean','QD-Expected','QD-Stop','QD-Collision','QD-Explore')
REWARDS={'A':(100,0,-100,-100),'B':(100,-1,-10,-100),'C':(100,-1,-100,-100),'classic':(-1,-1,-1,-100)}

def randmax(q,rng):
    m=max(q)
    return rng.choice([a for a in ACTIONS if q[a]==m])

def expectation(q,policy,eps=.1):
    m=max(policy)
    best=[a for a in ACTIONS if policy[a]==m]
    return (1-eps)*sum(q[a] for a in best)/len(best)+eps*sum(q)/4

def td(row,a,y,alpha=.1):
    row[a]+=alpha*(y-row[a])

class Agent:
    def __init__(self,n,arm,seed):
        self.q=[[0.]*4 for _ in range(n)]
        self.d=[[0.]*4 for _ in range(n)] if arm.startswith('QD') or arm=='QL+D' else None
        self.b=[[0.]*4 for _ in range(n)] if arm=='DoubleQL' else None
        self.rng=random.Random(seed)
        self.arm=arm
        self.steps=0
    def scores(self,s):
        q=self.q[s]
        if self.b is not None: return [x+y for x,y in zip(q,self.b[s])]
        if self.d is None or self.arm=='QD-Explore': return q
        w=1/(1+self.steps/2000) if self.arm=='QD-Decay' else 1
        return [x+w*y for x,y in zip(q,self.d[s])]
    def act(self,s,eval_rng=None):
        if eval_rng is not None:
            return eval_rng.randrange(4) if self.arm=='Random' else randmax(self.scores(s),eval_rng)
        if self.arm=='Random': return self.rng.randrange(4)
        if self.rng.random()<.1:
            if self.arm=='QD-Explore' and self.rng.random()<.75: return randmax(self.d[s],self.rng)
            return self.rng.randrange(4)
        return randmax(self.scores(s),self.rng)
    def update(self,s,a,r,p,done,next_action=None):
        self.steps+=1
        if self.arm=='Random': return
        q=self.q
        arm=self.arm
        if arm=='DoubleQL':
            x,y=(q,self.b) if self.rng.random()<.5 else (self.b,q)
            td(x[s],a,r if done else r+.95*y[p][randmax(x[p],self.rng)])
            return
        if self.d is None:
            rr=max(r,0) if arm=='Positive' else r
            if done: v=0
            elif arm=='SARSA': v=q[p][next_action]
            elif arm=='ExpectedSARSA': v=expectation(q[p],q[p])
            else: v=max(q[p])
            td(q[s],a,rr+.95*v)
            return
        dr=min(r,0)
        if arm=='QD-Collision' and r>=-1: dr=0
        if done or arm=='QD-Immediate' or (arm=='QD-Stop' and r<-1): danger=0
        elif arm=='QD-Mean': danger=sum(self.d[p])/4
        elif arm=='QD-Expected': danger=expectation(self.d[p], self.scores(p))
        else: danger=min(self.d[p])
        vy=0 if done else max(q[p])
        td(q[s],a,(r if arm=='QL+D' else max(r,0))+.95*vy)
        td(self.d[s],a,dr+.5*danger)

class Grid:
    def __init__(self,h,w,kind,reward,seed,density=.2):
        self.n=h*w
        self.start=(h-1)*w if kind=='cliff' else 0
        self.goal=h*w-1
        self.falls=set(range(self.start+1,self.goal)) if kind=='cliff' else set()
        self.walls=set()
        self.h,self.w=h,w
        self.horizon=4*h*w
        self.rewards=REWARDS[reward]
        rng=random.Random(seed)
        for _ in range(1000):
            if kind=='obstacles':
                self.walls=set(rng.sample(range(1,self.n-1),round(self.n*density)))
            self.transitions=[tuple(self.make(s,a) for a in ACTIONS) for s in range(self.n)]
            self.best=self.oracle()
            if self.best: break
        else: raise RuntimeError('No connected map')
    def make(self,s,a):
        y,x=divmod(s,self.w); dy,dx=DIRS[a]; ny,nx=y+dy,x+dx
        if not (0<=ny<self.h and 0<=nx<self.w) or ny*self.w+nx in self.walls:
            return s,self.rewards[2],False,1
        p=ny*self.w+nx
        if p in self.falls: return self.start,self.rewards[3],False,2
        if p==self.goal: return p,self.rewards[0],True,3
        return p,self.rewards[1],False,0
    def oracle(self):
        # Evaluation-only; training action/update never receives a map or oracle result.
        queue=deque([(self.start,0)]); seen={self.start}
        while queue:
            s,n=queue.popleft()
            for p,_,done,event in self.transitions[s]:
                if done: return n+1
                if event==0 and p not in seen:
                    seen.add(p); queue.append((p,n+1))
        return None

def unit():
    d,q={},{}
    for step in range(1,9):
        td(d.setdefault(step,[0.]*4),0,-100 if step==1 else .9*min(d[step-1]),1.)
        td(q.setdefault(step,[0.]*4),0,100 if step==1 else .95*max(q[step-1]),1.)
        assert math.isclose(d[step][0],-100*.9**(step-1))
        assert math.isclose(q[step][0],100*.95**(step-1))
    assert max(d[1])==0 and min(d[1])==-100
    for variant,target in [('QD-Min',-200),('QD-Stop',-100),('QD-Immediate',-100)]:
        z=Agent(3,variant,1)
        for _ in range(800): z.update(0,0,-100,0,False)
        assert math.isclose(z.d[0][0],target) and z.q[0]==[0.]*4
        assert all(z.act(0,random.Random(j))!=0 for j in range(40))
    z=Agent(3,'QD-Min',11)
    z.update(1,0,-100,1,False); z.update(0,0,0,1,False)
    assert z.d[0][0]==-.5 and z.q[0][0]==0
    z.update(2,3,100,1,True)
    assert z.d[2][3]==0 and z.q[2][3]==10
    z=Agent(3,'QL',1)
    z.update(0,0,-100,0,False)
    assert z.q[0][0]==-10 and max(z.q[0])==0
    assert Grid(4,12,'cliff','classic',0).best==13
    assert len({randmax([0]*4,random.Random(k)) for k in range(40)})==4
    print('PASS: 8-step ± propagation, Min vs Max, self-loop, truncation, fusion, terminal, ties, cliff oracle')

def evaluate(env,agent,seed):
    # Identical per-episode seeds at each checkpoint. No updates or training RNG use.
    good=falls=bumps=0; lens=[]; rets=[]; consumed=0
    for i in range(20):
        rng=random.Random(seed*1000+i); s=env.start; ret=0; fell=False
        for i in range(1,env.horizon+1):
            a=agent.act(s,rng); s,r,done,event=env.transitions[s][a]
            ret+=r; fell|=event==2; bumps+=event==1
            if done: break
        falls+=fell; consumed+=i; rets.append(ret)
        if done: good+=1; lens.append(i)
    return good/20,(sum(lens)/len(lens) if lens else None),sum(rets)/20,falls/20,bumps/consumed,consumed

def run(job):
    label,h,w,kind,reward,seed,arm,cap,interval,density,out=job
    ident=hashlib.sha256(repr(job[:-1]).encode()+Path(__file__).read_bytes()).hexdigest()[:18]
    p=Path(out)/'checkpoints'/f'{ident}.json'
    if p.exists(): return json.loads(p.read_text())
    env=Grid(h,w,kind,reward,seed,density); t0=time.process_time()
    agent=Agent(env.n,arm,seed); s=env.start; a=agent.act(s)
    first=stable=exact=None; visits={s}; first_stats=None; recent=new=0; streak=ek=0
    bumps=falls=ep_len=ec=returns=0; ep_r=0
    eval_log=[]; episodes=[]; discovery=[]; frames=[]; trail=[s]
    for t in range(1,cap+1):
        nxt,r,done,event=env.transitions[s][a]
        repeated=nxt in visits
        if first is None: recent+=repeated; new+=not repeated
        visits.add(nxt); bumps+=event==1; falls+=event==2; ep_len+=1; ep_r+=r; returns+=r
        timeout=ep_len>=env.horizon
        na=agent.act(nxt) if arm=='SARSA' and not done else None
        agent.update(s,a,r,nxt,done,na)
        if seed==2026121201 and label=='obs10-A' and arm in ('QL','QD-Min') and t<=1500:
            trail.append(nxt)
            if t in (1,100,250,500,1000,1500):
                frames.append(dict(step=t,q=[row[:] for row in agent.q],d=[row[:] for row in agent.d] if agent.d else None))
        if first is None and (t%100==0 or done or t==cap):
            discovery.append([t,len(visits),new,recent,bumps,falls])
            new=recent=0
        if done and first is None:
            first=t; first_stats=[len(visits),bumps,falls]
        if done or timeout:
            ec+=1; episodes.append([ec,t,ep_len,ep_r,int(done)])
            ep_len=ep_r=0; s=env.start; a=agent.act(s)
        else:
            s=nxt; a=na if arm=='SARSA' else agent.act(s)
        if t%interval==0:
            success,length,r_eval,fall_rate,bump_rate,eval_steps=evaluate(env,agent,seed)
            eval_log.append([t,success,length,r_eval,fall_rate,bump_rate,eval_steps,len(visits),bumps,falls])
            ok=success>=.95 and length<=1.05*env.best and fall_rate<=.05
            streak=streak+1 if ok else 0
            ek=ek+1 if ok and length<=env.best else 0
            if streak==5 and stable is None: stable=t; stable_episode=ec
            if ek==5 and exact is None: exact=t
    if first_stats is None: first_stats=[len(visits),bumps,falls]
    last=eval_log[-1]
    row=dict(case=label,seed=seed,algorithm=arm,shape=f'{h}x{w}',budget=cap,first=first,stable=stable,exact=exact,
             stable_episode=stable_episode if stable else None,best=env.best,steps=cap,episodes=ec,distinct=len(visits),
             before_first_distinct=first_stats[0],before_first_bumps=first_stats[1],before_first_falls=first_stats[2],
             before_first_revisits=(first or cap)-first_stats[0]+1,bumps=bumps,falls=falls,reward=returns,
             final_success=last[1],final_length=last[2],final_reward=last[3],final_fall_rate=last[4],
             evaluation_steps=sum(r[6] for r in eval_log),cpu_seconds=time.process_time()-t0,
             table_entries=env.n*4*(1+(agent.d is not None)+(agent.b is not None)))
    sample=None
    if frames:
        rng=random.Random(seed); route=[env.start]; s=env.start
        for _ in range(env.horizon):
            s,_,done,_=env.transitions[s][agent.act(s,rng)]; route.append(s)
            if done: break
        sample=dict(h=h,w=w,walls=sorted(env.walls),start=env.start,goal=env.goal,frames=frames,trail=trail,route=route,
                    final_q=agent.q,final_d=agent.d)
    result=dict(row=row,eval=eval_log,episodes=episodes,discovery=discovery,sample=sample)
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(result)); tmp.replace(p)
    return result

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--unit',action='store_true')
    cli.add_argument('--seeds',type=int,default=30)
    cli.add_argument('--base',type=int,default=2026121201)
    cli.add_argument('--cap',type=int,default=7500)
    cli.add_argument('--interval',type=int,default=250)
    cli.add_argument('--jobs',type=int,default=4)
    cli.add_argument('--out',default='pilot')
    cli.add_argument('--cases',default='empty5-A,obs5-A,obs10-A,obs10-B,cliff-A,cliff-classic')
    cli.add_argument('--arms',default=','.join(ARMS))
    args=cli.parse_args()
    if args.unit: unit(); return
    out=Path(args.out); (out/'checkpoints').mkdir(parents=True,exist_ok=True)
    cases={'empty5-A':(5,5,'empty','A'), 'obs5-A':(5,5,'obstacles','A'),
           'obs10-A':(10,10,'obstacles','A'), 'obs10-B':(10,10,'obstacles','B'),
           'obs10-C':(10,10,'obstacles','C'), 'cliff-A':(4,12,'cliff','A'), 'cliff-classic':(4,12,'cliff','classic')}
    jobs=[(k,*cases[k],s,a,args.cap,args.interval,.2,str(out)) for k in args.cases.split(',')
          for s in range(args.base,args.base+args.seeds) for a in args.arms.split(',')]
    writers={}
    def writer(key,headers):
        f=(out/f'{key}.csv').open('w',newline='')
        w=csv.writer(f); w.writerow(headers); writers[key]=(f,w); return w
    prefix=['case','seed','algorithm']
    ew=writer('eval',prefix+['steps','success','path_length','reward','fall_rate','bump_rate','eval_steps','distinct','bumps','falls'])
    pw=writer('episodes',prefix+['episode','steps','length','reward','success'])
    dw=writer('discovery',prefix+['steps','distinct','new','revisits','bumps','falls'])
    rw=None; samples={}; start=time.perf_counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for i,res in enumerate(pool.map(run,jobs,chunksize=3),1):
            row=res['row']; key=[row[x] for x in prefix]
            if rw is None: rw=writer('runs',list(row.keys()))
            rw.writerow(row.values())
            for w,k in ((ew,'eval'),(pw,'episodes'),(dw,'discovery')):
                w.writerows(key+x for x in res[k])
            if res['sample']: samples[row['algorithm']]=res['sample']
            if i%90==0 or i==len(jobs): print(f'{i}/{len(jobs)} {time.perf_counter()-start:.1f}s',flush=True)
    for f,w in writers.values(): f.close()
    (out/'sample.json').write_text(json.dumps(samples))
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))

if __name__=='__main__': main()
