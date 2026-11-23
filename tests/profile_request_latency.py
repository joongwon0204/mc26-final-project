#!/usr/bin/env python3
"""Profile queue wait and batch service in test copies, for fixed or dynamic batching."""
import csv,json,re,statistics,sys
from pathlib import Path
from collections import Counter
import trace_dispatch as trace
ROOT=trace.ROOT
OUT=ROOT/'obj/request-latency'
SAVED=ROOT/'tests/request_latency_results'


def instrument(model,env):
    timer=r'''
#include <chrono>
#include <fstream>
#include <iomanip>
#include <cstdlib>
namespace {
struct BatchTiming { std::size_t batch; double wall_ms, cuda_ms; };
std::vector<BatchTiming> batch_timings;
struct BatchTimer {
    std::size_t batch;
    cudaEvent_t start, stop;
    std::chrono::steady_clock::time_point wall;
    explicit BatchTimer(std::size_t n):batch(n),wall(std::chrono::steady_clock::now()) {
        check_cuda_error(cudaEventCreate(&start), "profile event create");
        check_cuda_error(cudaEventCreate(&stop), "profile event create");
        check_cuda_error(cudaEventRecord(start,0), "profile event start");
    }
    ~BatchTimer() {
        cudaEventRecord(stop,0);
        cudaEventSynchronize(stop);
        float elapsed=0;
        cudaEventElapsedTime(&elapsed,start,stop);
        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wall).count();
        batch_timings.push_back({batch,ms,elapsed});
        cudaEventDestroy(start);cudaEventDestroy(stop);
    }
};
void profile_write_batches() {
    int rank=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    const char* prefix=std::getenv("MC_DISPATCH_TRACE");
    if(!prefix)return;
    std::ofstream file(std::string(prefix)+".gpu"+std::to_string(rank)+".csv");
    file<<"batch,batch_size,model_ms,cuda_span_ms\n"<<std::setprecision(12);
    std::size_t index=0;
    for(const auto& t:batch_timings) file<<++index<<','<<t.batch<<','<<t.wall_ms<<','<<t.cuda_ms<<'\n';
    if(!file)throw std::runtime_error("cannot write batch timings");
}
}
'''
    # Insert after includes: all types in the timer are available here.
    model=trace.replace_once(model,'namespace {',timer+'\nnamespace {')
    call='decode_batch(inputs, max_new_tokens, logits, generated);'
    assert model.count(call)==2
    model=model.replace(call,'{ BatchTimer profile_timer(inputs.size()); '+call+' }')
    model=trace.replace_once(model,'if (inputs.empty()) return;','if (inputs.empty()) { profile_write_batches(); return; }')
    model=trace.replace_once(model,'    dispatch_trace_write();','    profile_write_batches();\n    dispatch_trace_write();')
    env=trace.replace_once(env,'std::vector<DispatchTrace> dispatch_events;', '''std::vector<DispatchTrace> dispatch_events;
std::vector<int> request_gpu, request_batch, gpu_batches;''')
    env=trace.replace_once(env,'        dispatch_events.reserve(shared.result.rows.size());', '''        dispatch_events.reserve(shared.result.rows.size());
        request_gpu.assign(shared.result.rows.size(),-1);
        request_batch.assign(shared.result.rows.size(),-1);
        gpu_batches.assign(8,0);''')
    env=trace.replace_once(env,'        for(std::size_t i=0;i<n;++i) {\n            auto& request=pending_.front();', '''        const int batch_id=n ? ++gpu_batches.at(dispatch_gpu) : 0;
        for(std::size_t i=0;i<n;++i) {
            auto& request=pending_.front();
            request_gpu[request.id]=dispatch_gpu;
            request_batch[request.id]=batch_id;''')
    env=trace.replace_once(env,'        measurement_finished=true;',r'''        {
            const char* prefix=std::getenv("MC_DISPATCH_TRACE");
            std::ofstream file(std::string(prefix)+".requests.csv");
            file<<"id,gpu_rank,batch,priority,planned_s,release_s,dequeue_s,completion_s\n"<<std::setprecision(12);
            for(std::size_t id=0;id<c.count;++id) {
                const auto& o=shared.result.rows[id];
                file<<id<<','<<request_gpu[id]<<','<<request_batch[id]<<','<<w.plans[id].priority<<','
                    <<w.plans[id].arrival<<','<<o.release<<','<<o.dequeue<<','<<o.completion<<'\n';
            }
            require(bool(file),"cannot write request timings");
        }
        measurement_finished=true;''')
    return model,env


def stats(values):
    values=sorted(values)
    return dict(mean=statistics.mean(values),p50=values[len(values)//2],p95=values[min(len(values)-1,int(.95*len(values)))],max=values[-1])


def summarize():
    config_path=OUT/"config.json"
    config=json.loads(config_path.read_text()) if config_path.exists() else {}
    cap=config.get("max_batch_size",32)
    requests,batches,summaries=[],[],[]
    for seed in trace.SEEDS:
        log=(OUT/f'seed{seed}.log').read_text()
        assert 'Validation: PASSED!' in log and 'Mismatched requests: 0/1024' in log
        mapping={int(rank):(host,int(device)) for rank,host,device in re.findall(r'TRACE_GPU rank=(\d+) host=(\S+) device=(\d+)',log)}
        assert len(set(mapping.values()))==8
        timings={}
        for gpu in range(8):
            for r in csv.DictReader((OUT/f'seed{seed}.csv.gpu{gpu}.csv').open()):
                key=(gpu,int(r['batch']))
                assert key not in timings
                timings[key]=dict(batch_size=int(r['batch_size']),model_ms=float(r['model_ms']),cuda_span_ms=float(r['cuda_span_ms']))
                assert 1 <= timings[key]['batch_size'] <= cap
                assert timings[key]['model_ms'] > 0 and timings[key]['cuda_span_ms'] > 0
        counts=Counter();dispatch={}
        for r in csv.DictReader((OUT/f'seed{seed}.csv').open()):
            gpu=int(r['gpu_rank']);counts[gpu]+=1;key=(gpu,counts[gpu])
            assert timings[key]['batch_size']==int(r['batch_size'])
            if config.get('dynamic',False):
                q,limit=int(r['policy_pending']),int(r['policy_limit'])
                assert limit==max(32,min(cap,(q//64)*32))
                assert int(r['queue_before'])>=q
                assert timings[key]['batch_size']==min(limit,int(r['queue_before']))
                timings[key].update(policy_pending=q,policy_limit=limit)
            dispatch[key]=r
            batches.append(dict(seed=seed,gpu_rank=gpu,batch=counts[gpu],**timings[key],queue_before=int(r['queue_before']),queue_after=int(r['queue_after'])))
        assert set(dispatch)==set(timings)
        seed_rows=[];observed=Counter()
        for r in csv.DictReader((OUT/f'seed{seed}.csv.requests.csv').open()):
            gpu,batch=int(r['gpu_rank']),int(r['batch']);t=timings[gpu,batch];observed[gpu,batch]+=1
            planned,release,dequeue,complete=[float(r[k]) for k in ['planned_s','release_s','dequeue_s','completion_s']]
            assert planned<=release+.001 and release<=dequeue<=complete
            queue_ms=(dequeue-release)*1000;service_ms=(complete-dequeue)*1000
            residual=service_ms-t['model_ms']
            assert residual>=-1, residual
            seed_rows.append(dict(seed=seed,request_id=int(r['id']),priority=int(r['priority']),gpu_rank=gpu,host=mapping[gpu][0],local_gpu=mapping[gpu][1],batch=batch,**t,planned_s=planned,release_s=release,dequeue_s=dequeue,completion_s=complete,release_lag_ms=(release-planned)*1000,queue_wait_ms=queue_ms,service_ms=service_ms,dispatch_transfer_submit_ms=residual,e2e_ms=(complete-planned)*1000))
        assert len(seed_rows)==1024 and len({r['request_id'] for r in seed_rows})==1024
        assert all(observed[k]==v['batch_size'] for k,v in timings.items())
        for r in seed_rows:
            assert abs(r['e2e_ms']-r['release_lag_ms']-r['queue_wait_ms']-r['model_ms']-r['dispatch_transfer_submit_ms'])<.001
        requests.extend(seed_rows)
        summary=dict(seed=seed,batches=len(timings),weighted_e2e_ms=sum(r['priority']*r['e2e_ms'] for r in seed_rows)/sum(r['priority'] for r in seed_rows))
        reported=float(re.search(r'Weighted E2E latency: ([\d.]+)',log)[1])
        assert abs(summary['weighted_e2e_ms']-reported)<.01
        for field in ['queue_wait_ms','model_ms','cuda_span_ms','dispatch_transfer_submit_ms','release_lag_ms','e2e_ms']:
            for name,value in stats([r[field] for r in seed_rows]).items():summary[field+'_'+name]=value
            summary[field+'_weighted_mean']=sum(r['priority']*r[field] for r in seed_rows)/sum(r['priority'] for r in seed_rows)
        summaries.append(summary)
    SAVED.mkdir(parents=True,exist_ok=True)
    trace.write_csv(SAVED/'requests.csv',requests)
    trace.write_csv(SAVED/'batches.csv',batches)
    trace.write_csv(SAVED/'summary.csv',summaries)
    groups=[]
    for size in sorted({r['batch_size'] for r in batches}):
        group=[r for r in batches if r['batch_size']==size]
        groups.append(dict(batch_size=size,count=len(group),model_ms_mean=statistics.mean(r['model_ms'] for r in group),cuda_span_ms_mean=statistics.mean(r['cuda_span_ms'] for r in group)))
    trace.write_csv(SAVED/'by_batch_size.csv',groups)
    print(json.dumps(summaries,indent=2));print('batch groups',groups)


if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2]=='dynamic':
        OUT=ROOT/'obj/dynamic-batching64'
        SAVED=ROOT/'tests/dynamic_batch64_results'
    if sys.argv[1]=='build':trace.build(OUT,instrument)
    else:summarize()
