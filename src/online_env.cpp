#include "online_env.h"
#include <mpi.h>
#include "tensor.h"
#include "config.h"
#include <getopt.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Inputs = std::vector<std::vector<int>>;

constexpr double MISMATCH_PENALTY_PER_REQUEST=0.01;
using Config = online_env::Options;

constexpr std::size_t BURST_COUNT=3,MIN_BURST_REQUESTS=2;
constexpr double TRACE_DURATION_MS=1500,BACKGROUND_RATE=1000;
constexpr double BURST_MULTIPLIER=12,BURST_MIN_MS=40,BURST_MAX_MS=90;
[[noreturn]] static void fail(const std::string& s) { throw std::runtime_error(s); }
static void require(bool ok, const std::string& s) { if (!ok) fail(s); }
static double seconds(Clock::duration d) {
    return std::chrono::duration<double>(d).count();
}
static Clock::duration duration(double s) {
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s));
}
static std::uint64_t integer(const char* s, bool zero = false) {
    require(s && *s && *s != '-', "expected unsigned integer");
    errno = 0;
    char* end = nullptr;
    auto v = std::strtoull(s, &end, 10);
    require(errno != ERANGE && end != s && *end == 0 && (zero || v > 0),
            "invalid integer: " + std::string(s));
    return v;
}
static void help(const char* prog) {
    std::printf("Usage: %s [options]\n"
                "  -i, --input PATH       input binary\n"
                "  -p, --model PATH       model binary\n"
                "  -a, --answer PATH      decode answer binary\n"
                "  -o, --output PATH      output binary (default ./outputs.bin)\n"
                "  -n, --num-requests N   distinct requests (default 1024)\n"
                "      --seed N           arrivals, input shuffle and priorities (default 42)\n"
                "  -v, --validate         validate outputs (default OFF)\n"
                "  -w, --warmup           three 1024-request warm-ups (default OFF)\n"
                "  -h, --help             show help\n"
                "Validation allows up to floor(N/200) mismatches. Grading E2E is\n"
                "priority-weighted mean E2E * (1 + 0.01*mismatches); above 0.5%% is invalid.\n",prog);
}
constexpr int SEED=1000;
static Config parse(int argc,char** argv,void (*print_help)(const char*)) {
    Config c;
    const option opts[]={
        {"input",1,nullptr,'i'},{"model",1,nullptr,'p'},{"answer",1,nullptr,'a'},
        {"output",1,nullptr,'o'},{"num-requests",1,nullptr,'n'},
        {"num-sequences",1,nullptr,'n'},{"seed",1,nullptr,SEED},
        {"warmup",0,nullptr,'w'},{"validate",0,nullptr,'v'},
        {"help",0,nullptr,'h'},{nullptr,0,nullptr,0}
    };
    int o;
    while((o=getopt_long(argc,argv,"i:p:a:o:n:wvh",opts,nullptr))!=-1) {
        switch(o) {
            case 'i':c.input=optarg;break;
            case 'p':c.model=optarg;break;
            case 'a':c.answer=optarg;break;
            case 'o':c.output=optarg;break;
            case 'n':c.count=integer(optarg);break;
            case SEED:c.seed=integer(optarg,true);break;
            case 'w':c.warmup=true;break;
            case 'v':c.validate=true;break;
            case 'h':
                if(print_help)print_help(argv[0]);else help(argv[0]);
                MPI_Finalize();
                std::exit(0);
            default:fail("unknown option; use --help");
        }
    }
    require(optind==argc,"unexpected positional argument");
    require(c.count<=10000000,"request count exceeds resource bound");
    return c;
}
struct Burst {
    double start=0,end=0,strength=0;
    std::size_t count=0;
};
struct Plan {
    std::size_t id=0,input=0,target=0;
    double arrival=0;
    int burst=-1;
    int priority=1;
};
struct Workload {
    std::uint64_t seed=0,hash=0,permutation=0;
    std::vector<Plan> plans;
    std::vector<Burst> bursts;
    double background_rate=0;
};
static void mix(std::uint64_t& h,std::uint64_t v) {
    for (int i=0;i<8;++i) { h^=(v>>(i*8))&255; h*=1099511628211ull; }
}
static double uniform(std::mt19937_64& rng) {
    return (rng()>>11)*(1./9007199254740992.);
}
static std::size_t bounded(std::mt19937_64& rng,std::size_t n) {
    const std::uint64_t threshold=(std::uint64_t(0)-n)%n;
    std::uint64_t x;
    do { x=rng(); } while (x<threshold);
    return std::size_t(x%n);
}
static Workload generate_workload(std::uint64_t seed,const Config& c,std::size_t dataset) {
    require(c.count>0 && c.count<=dataset,"request count must be positive and not exceed dataset");
    Workload w; w.seed=seed;
    std::mt19937_64 arrivals(seed),order(seed^0x937ab2c1284e1d65ull);

    const auto minimum_background=std::min(std::size_t(2),c.count);
    const auto burst_count=std::min(BURST_COUNT,
                                  (c.count-minimum_background)/MIN_BURST_REQUESTS);
    double span=TRACE_DURATION_MS*.001,slot=burst_count ? .76*span/burst_count : 0;
    double burst_time=0;
    for (std::size_t i=0;i<burst_count;++i) {
        double len=(BURST_MIN_MS+(BURST_MAX_MS-BURST_MIN_MS)*uniform(arrivals))*.001;
        double start=.12*span+i*slot+.1*(slot-len)+.8*(slot-len)*uniform(arrivals);
        double strength=BURST_MULTIPLIER*(1+uniform(arrivals));
        w.bursts.push_back({start,start+len,strength,0});
        burst_time+=len;
    }
    double background_time=span-burst_time;
    auto required=[&](std::size_t background) {
        std::size_t total=background;
        for(const auto& b:w.bursts)
            total+=std::max(MIN_BURST_REQUESTS,std::size_t(std::ceil(
                BURST_MULTIPLIER*(background/background_time)*(b.end-b.start))));
        return total;
    };
    require(required(minimum_background)<=c.count,"too few requests for requested burst contrast");
    std::size_t low=minimum_background,high=c.count-burst_count*MIN_BURST_REQUESTS;
    while(low<high) {
        auto mid=low+(high-low+1)/2;
        if(required(mid)<=c.count) low=mid; else high=mid-1;
    }
    auto background=std::size_t(std::min(std::max(double(minimum_background),std::round(
        BACKGROUND_RATE*background_time)),double(low)));
    w.background_rate=background/background_time;
    std::size_t allocated=background;
    double weights=0;
    for (auto& b:w.bursts) {
        b.count=std::max(MIN_BURST_REQUESTS,std::size_t(std::ceil(
            BURST_MULTIPLIER*w.background_rate*(b.end-b.start))));
        allocated+=b.count;
        weights+=b.strength*(b.end-b.start);
    }
    require(allocated<=c.count,"cannot populate requested bursts");
    std::size_t extra=c.count-allocated,assigned=0;
    for (std::size_t i=0;i<w.bursts.size();++i) {
        auto& b=w.bursts[i];
        auto n=i+1==w.bursts.size()?extra-assigned:
            std::size_t(extra*b.strength*(b.end-b.start)/weights);
        b.count+=n; assigned+=n;
        for (std::size_t j=0;j<b.count;++j)
            w.plans.push_back({0,0,0,b.start+(b.end-b.start)*uniform(arrivals),int(i)});
    }
    w.plans.push_back({0,0,0,.1*span*uniform(arrivals),-1});
    if(background>=2)w.plans.push_back({0,0,0,span*(.9+.1*uniform(arrivals)),-1});
    for (std::size_t j=2;j<background;++j) {
        double t;
        bool in_burst;
        do {
            t=span*uniform(arrivals); in_burst=false;
            for (const auto& b:w.bursts) if(t>=b.start&&t<b.end) in_burst=true;
        } while (in_burst);
        w.plans.push_back({0,0,0,t,-1});
    }
    std::stable_sort(w.plans.begin(),w.plans.end(),[](const Plan& a,const Plan& b) {
        return a.arrival<b.arrival;
    });
    std::vector<std::size_t> permutation(dataset);
    std::iota(permutation.begin(),permutation.end(),0);
    for (std::size_t j=dataset;j>1;--j)
        std::swap(permutation[j-1],permutation[bounded(order,j)]);
    for (std::size_t i=0;i<w.plans.size();++i) {
        auto& p=w.plans[i]; p.id=i; p.input=permutation[i];
        p.target=mc26::MAX_DECODE_TOKENS;
    }

    for(auto& p:w.plans)p.priority=1+int(bounded(arrivals,2));
    const auto maximum_high=c.count/10;

    if(maximum_high>0) {
        const auto minimum_high=(c.count+19)/20;
        const auto high=minimum_high+bounded(arrivals,maximum_high-minimum_high+1);
        std::vector<std::size_t> selected(c.count);
        std::iota(selected.begin(),selected.end(),0);
        for(std::size_t i=0;i<high;++i) {
            const auto j=i+bounded(arrivals,c.count-i);
            std::swap(selected[i],selected[j]);
            w.plans[selected[i]].priority=5+int(bounded(arrivals,6));
        }
    }
    w.hash=w.permutation=1469598103934665603ull;
    mix(w.hash,seed); mix(w.hash,dataset);
    for (const auto& b:w.bursts) {
        mix(w.hash,std::uint64_t(std::llround(b.start*1e9)));
        mix(w.hash,std::uint64_t(std::llround(b.end*1e9)));
        mix(w.hash,b.count);
    }
    require(w.plans.size()==c.count,"workload count mismatch");
    for (const auto& p:w.plans) {
        mix(w.permutation,p.input);
        mix(w.hash,p.id); mix(w.hash,p.input); mix(w.hash,p.target);
        mix(w.hash,std::uint64_t(p.priority));
        mix(w.hash,std::uint64_t(std::llround(p.arrival*1e9)));
    }
    return w;
}

struct Stats {
    std::size_t count=0;
    double mean=0,p50=0,p95=0,p99=0,max=0;
};
static Stats summarize(std::vector<double> v) {
    Stats s; s.count=v.size(); if(v.empty()) return s;
    s.mean=std::accumulate(v.begin(),v.end(),0.)/v.size();
    std::sort(v.begin(),v.end());
    auto pct=[&](double p) {
        double x=(v.size()-1)*p; auto lo=std::size_t(x),hi=std::size_t(std::ceil(x));
        return v[lo]+(v[hi]-v[lo])*(x-lo);
    };
    s.p50=pct(.5); s.p95=pct(.95); s.p99=pct(.99); s.max=v.back();
    return s;
}
struct CheckStats {
    double max_abs=0,sum_abs=0;
    std::size_t compared=0;
};
struct Observation {
    double release=-1,dequeue=-1,completion=-1;
    std::vector<int> ids;
    bool failed=false,mismatch=false;
};
struct Result {
    std::vector<Observation> rows;
    std::vector<double> batch_sizes;
    double duration_s=0,validation_duration_s=0;
    std::size_t saved_result_bytes=0;
    bool validation_done=false;
    std::string error;
    CheckStats validation;
};
struct Shared {
    std::mutex mutex;
    Result result;
    Clock::time_point origin{};
};
using Collect=std::function<void(std::vector<float>,Inputs)>;
class SavedResults {
    std::size_t row_floats_;
    std::vector<float> logits_;
public:
    explicit SavedResults(std::size_t count):
        row_floats_(mc26::MAX_DECODE_TOKENS*mc26::VOCAB_SIZE) {
        require(count<=std::numeric_limits<std::size_t>::max()/row_floats_,
                "result buffer size overflow");
        logits_.resize(count*row_floats_);
    }
    std::vector<float> release() { return std::move(logits_); }
    std::size_t bytes() const { return logits_.size()*sizeof(float); }
    void capture(const float* source,std::size_t size,const std::vector<std::size_t>& ids) {
        require(size==ids.size()*row_floats_,"result storage shape mismatch");
        for(std::size_t i=0;i<ids.size();++i)
            require(ids[i]<logits_.size()/row_floats_,"invalid result request ID");
        bool contiguous=!ids.empty();
        for(std::size_t i=1;i<ids.size();++i)
            contiguous=contiguous&&ids[i]==ids[0]+i;
        if(contiguous) {
            std::memcpy(logits_.data()+ids[0]*row_floats_,source,
                        ids.size()*row_floats_*sizeof(float));
        } else {
            for(std::size_t i=0;i<ids.size();++i)
                std::memcpy(logits_.data()+ids[i]*row_floats_,
                            source+i*row_floats_,row_floats_*sizeof(float));
        }
    }
};

static_assert(std::is_nothrow_move_constructible<Tensor>::value,
              "Tensor must transfer output ownership with a noexcept move");

class AsyncResultCopy {
    struct Task {
        Tensor owner;
        const float* source;
        std::size_t size;
        std::vector<std::size_t> ids;
        Inputs generated;
        Clock::time_point submitted;
        Task(Tensor&& tensor,const float* data,std::size_t count,
             std::vector<std::size_t> requests,Inputs&& tokens,Clock::time_point time)
            :owner(std::move(tensor)),source(data),size(count),ids(std::move(requests)),
             generated(std::move(tokens)),submitted(time) {}
    };
    SavedResults& saved_;
    Shared& shared_;
    Inputs& generated_;
    Clock::time_point origin_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::unique_ptr<Task>> pending_;
    bool closed_=false;
    std::exception_ptr error_;
    std::thread worker_;

    void work() noexcept {
        try {
            for(;;) {
                std::unique_ptr<Task> task;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    ready_.wait(lock,[&]{return closed_||!pending_.empty();});
                    if(pending_.empty())return;
                    task=std::move(pending_.front());pending_.pop_front();
                }
                {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    for(std::size_t row=0;row<task->ids.size();++row) {
                        const auto id=task->ids[row];
                        auto& result=shared_.result.rows[id];
                        require(result.completion<0,"request completed more than once");
                        result.ids=task->generated[row];
                        generated_[id]=std::move(task->generated[row]);
                        result.completion=seconds(task->submitted-origin_);
                    }
                    shared_.result.batch_sizes.push_back(double(task->ids.size()));
                    shared_.result.duration_s=std::max(shared_.result.duration_s,
                                                      seconds(task->submitted-origin_));
                }
                saved_.capture(task->source,task->size,task->ids);

            }
        } catch(...) {
            std::deque<std::unique_ptr<Task>> abandoned;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                error_=std::current_exception();closed_=true;
                abandoned.swap(pending_);
            }
        }
    }
public:
    AsyncResultCopy(SavedResults& saved,Shared& shared,Inputs& generated,Clock::time_point origin)
        :saved_(saved),shared_(shared),generated_(generated),origin_(origin),worker_([this]{work();}) {}
    void submit(Tensor&& owner,const float* source,std::size_t size,
                const std::vector<std::size_t>& ids,Inputs&& generated,Clock::time_point submitted) {
        auto task=std::make_unique<Task>(std::move(owner),source,size,ids,
                                        std::move(generated),submitted);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if(error_)std::rethrow_exception(error_);
            require(!closed_,"result-copy worker is closed");
            pending_.push_back(std::move(task));
        }
        ready_.notify_one();
    }
    void finish() {
        {
            std::lock_guard<std::mutex> lock(mutex_);closed_=true;
        }
        ready_.notify_one();
        if(worker_.joinable())worker_.join();
        if(error_)std::rethrow_exception(error_);
    }
    ~AsyncResultCopy() {try{finish();}catch(...){}}
};

class RequestQueue {
    struct Pending { std::size_t id; std::vector<int> inputs; int priority; };
    Shared& shared_;
    Clock::time_point origin_;
    AsyncResultCopy* copier_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Pending> pending_;

    std::vector<unsigned char> states_;
    std::size_t submitted_=0;
    bool closed_=false,cancelled_=false;
public:
    RequestQueue(Shared& shared,Clock::time_point origin,AsyncResultCopy* copier=nullptr)
        :shared_(shared),origin_(origin),copier_(copier),
         states_(shared.result.rows.size(),0) {}
    bool wait_until(Clock::time_point arrival) {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait_until(lock,arrival,[&]{return cancelled_;});
        return !cancelled_;
    }
    void enqueue(std::size_t id,std::vector<int> inputs,int priority) {
        std::lock_guard<std::mutex> lock(mutex_);
        if(cancelled_)return;
        auto now=Clock::now();
        pending_.push_back({id,std::move(inputs),priority});
        {
            std::lock_guard<std::mutex> observed(shared_.mutex);
            shared_.result.rows[id].release=seconds(now-origin_);
        }
        changed_.notify_all();
    }
    void close() {
        std::lock_guard<std::mutex> lock(mutex_);closed_=true;changed_.notify_all();
    }
    void cancel() {
        std::lock_guard<std::mutex> lock(mutex_);cancelled_=true;changed_.notify_all();
    }
    std::size_t pending() {
        std::lock_guard<std::mutex> lock(mutex_);return pending_.size();
    }
    std::size_t dequeue(Inputs& inputs,std::vector<std::size_t>& ids,
                        std::vector<int>& priorities,std::size_t maximum) {
        require(maximum>0,"dequeue count must be positive");
        inputs.clear();ids.clear();priorities.clear();
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock,[&]{return cancelled_||closed_||!pending_.empty();});
        require(!cancelled_,"online queue cancelled");
        const auto n=std::min(maximum,pending_.size());
        inputs.reserve(n);ids.reserve(n);priorities.reserve(n);
        const auto now=Clock::now();
        std::lock_guard<std::mutex> observed(shared_.mutex);
        for(std::size_t i=0;i<n;++i) {
            auto& request=pending_.front();
            require(states_[request.id]==0,"request dequeued more than once");
            states_[request.id]=1;ids.push_back(request.id);
            priorities.push_back(request.priority);
            shared_.result.rows[request.id].dequeue=seconds(now-origin_);
            inputs.push_back(std::move(request.inputs));pending_.pop_front();
        }
        return n;
    }
    void submit(const std::vector<std::size_t>& ids,Tensor&& logits,Inputs&& generated,
                Clock::time_point called) {
        const auto n=ids.size();
        require(n>0,"cannot submit an empty output batch");
        require(logits.ndim()==3&&logits.size(0)==n&&
                logits.size(1)==mc26::MAX_DECODE_TOKENS&&
                logits.size(2)==mc26::VOCAB_SIZE&&generated.size()==n,
                "decode outputs do not match submitted request count/8-token shape");
        for(const auto& tokens:generated)
            require(tokens.size()<=mc26::MAX_DECODE_TOKENS,
                    "generated length exceeds result storage capacity");
        const auto size=logits.size();
        const float* host=static_cast<const Tensor&>(logits).data();
        require(host!=nullptr,"missing host-readable logits");
        auto unique=ids;
        std::sort(unique.begin(),unique.end());
        require(std::adjacent_find(unique.begin(),unique.end())==unique.end(),
                "duplicate request ID within output submission");
        std::lock_guard<std::mutex> lock(mutex_);
        for(auto id:ids)
            require(id<states_.size()&&states_[id]==1,
                    "output request ID was not dequeued or was already submitted");
        require(copier_!=nullptr,"result collector is not bound");
        copier_->submit(std::move(logits),host,size,ids,std::move(generated),called);
        for(auto id:ids)states_[id]=2;
        submitted_+=n;
    }
    std::size_t submitted() {
        std::lock_guard<std::mutex> lock(mutex_);return submitted_;
    }
};
static std::atomic<RequestQueue*> bound_queue{nullptr};
static RequestQueue& submission_queue() {
    auto queue=bound_queue.load(std::memory_order_acquire);
    require(queue!=nullptr,"online queue is not bound to this inference run");
    return *queue;
}
using Infer=online_env::Inference;
static void run_online(const Config& c,const Workload& w,const Inputs& dataset,
                       Shared& shared,Infer infer,Collect collect) {
    SavedResults saved(c.count);
    Inputs generated(c.count);
    auto origin=Clock::now()+std::chrono::milliseconds(10);
    {
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.origin=origin;shared.result.saved_result_bytes=saved.bytes();
    }
    AsyncResultCopy copier(saved,shared,generated,origin);
    RequestQueue queue(shared,origin,&copier);
    std::exception_ptr producer_error;
    std::thread producer([&] {
        try {
            for(const auto& p:w.plans) {
                if(!queue.wait_until(origin+duration(p.arrival)))break;
                queue.enqueue(p.id,dataset[p.input],p.priority);
            }
        } catch(...) {producer_error=std::current_exception();}
        queue.close();
    });
    bound_queue.store(&queue,std::memory_order_release);
    auto stop=[&] {
        queue.cancel();
        if(producer.joinable())producer.join();
        bound_queue.store(nullptr,std::memory_order_release);
    };
    bool measurement_finished=false;
    try {

        infer();
        stop();
        if(producer_error)std::rethrow_exception(producer_error);
        require(queue.submitted()==c.count,"generate_decode returned before submitting all N requests");

        copier.finish();
        const auto completed=std::count_if(shared.result.rows.begin(),shared.result.rows.end(),
                                          [](const Observation& row){return row.completion>=0;});
        require(std::size_t(completed)==c.count,"not all submitted outputs were retained");
        measurement_finished=true;
        collect(saved.release(),std::move(generated));
    } catch(const std::exception& e) {
        stop();
        try{copier.finish();}catch(...){}
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.result.error=e.what();
        if(!measurement_finished)
            shared.result.duration_s=std::max(0.,seconds(Clock::now()-origin));
    }
}

struct Metrics {
    Stats e2e,release_e2e,queue_wait,service,lag,batches;
    std::size_t completed=0,failed=0,mismatched=0;
    std::size_t generated_tokens=0,completed_tokens=0;
    std::size_t allowed_mismatches=0;
    bool eligible=false,correct=false,strict_correct=false;
    double weighted_e2e_ms=0,latency_penalty_factor=1,penalized_e2e_ms=0;
};
static Metrics metrics(const Config& c,const Workload& w,const Result& r) {
    Metrics m;
    std::vector<double> e2e,release_e2e,queue_wait,service,lag;
    double weighted_latency=0,total_weight=0;
    for(std::size_t i=0;i<r.rows.size();++i) {
        const auto& o=r.rows[i];
        double arrival=i<w.plans.size()?w.plans[i].arrival:0;
        if(o.release>=0) lag.push_back((o.release-arrival)*1000);
        if(o.dequeue>=0) queue_wait.push_back((o.dequeue-o.release)*1000);
        m.generated_tokens+=o.ids.size();
        if(o.completion>=0) {
            ++m.completed; m.completed_tokens+=o.ids.size();
            const double latency_ms=(o.completion-arrival)*1000;

            const int priority=w.plans[i].priority;
            weighted_latency+=priority*latency_ms;
            total_weight+=priority;
            e2e.push_back(latency_ms);
            release_e2e.push_back((o.completion-o.release)*1000);
            service.push_back((o.completion-o.dequeue)*1000);
        } else ++m.failed;
        if(o.mismatch) ++m.mismatched;
    }
    m.e2e=summarize(e2e); m.release_e2e=summarize(release_e2e);
    m.queue_wait=summarize(queue_wait); m.service=summarize(service);
    m.lag=summarize(lag); m.batches=summarize(r.batch_sizes);
    if(total_weight>0)m.weighted_e2e_ms=weighted_latency/total_weight;
    m.allowed_mismatches=c.count/200;
    bool all_checked=r.validation_done&&m.failed==0&&m.completed==c.count;
    m.strict_correct=all_checked&&m.mismatched==0;
    m.correct=all_checked&&m.mismatched<=m.allowed_mismatches;
    m.eligible=m.correct&&r.error.empty()&&m.weighted_e2e_ms>0;
    m.latency_penalty_factor=1+MISMATCH_PENALTY_PER_REQUEST*m.mismatched;
    m.penalized_e2e_ms=m.weighted_e2e_ms*m.latency_penalty_factor;
    return m;
}
}

std::size_t online_pending_requests() { return submission_queue().pending(); }
void online_submit_output(const std::vector<std::size_t>& request_ids,
                          Tensor&& logits,std::vector<std::vector<int>>&& generated) {
    const auto called=Clock::now();
    submission_queue().submit(request_ids,std::move(logits),std::move(generated),called);
}
std::size_t online_dequeue_requests(std::vector<std::vector<int>>& inputs,
                                   std::vector<std::size_t>& request_ids,
                                   std::vector<int>& priorities,
                                   std::size_t maximum) {
    return submission_queue().dequeue(inputs,request_ids,priorities,maximum);
}

namespace online_env {

Options parse_options(int argc, char** argv,void (*print_help)(const char*)) {
    return parse(argc,argv,print_help);
}

struct Environment::Impl {
    int mpi_rank=0;
    Config c;
    Shared shared;
    Workload current;
    Inputs dataset;
    std::vector<float> retained_logits;
    Inputs retained_generated;
    bool started=false,finished=false;
    std::vector<std::uint64_t> warmup_seeds;
    explicit Impl(const Options& options):c(options) {
        MPI_Comm_rank(MPI_COMM_WORLD,&mpi_rank);
        if(mpi_rank!=0)return;
        shared.result.rows.resize(c.count);
        current.seed=c.seed;
    }
    void prepare_inputs(Inputs inputs) {
        require(!inputs.empty()&&inputs.size()<=10000000,"invalid input count");
        for(const auto& row:inputs) {
            require(!row.empty()&&row.size()+mc26::MAX_DECODE_TOKENS-1<=
                    mc26::MAX_POSITION_EMBEDDINGS,"invalid prompt length or insufficient decode context");
            for(int token:row)
                require(token>=0&&std::size_t(token)<mc26::VOCAB_SIZE,"invalid input token");
        }
        dataset=std::move(inputs);
        require(c.count<=dataset.size(),"request count exceeds input count; reuse is disabled");
    }
    void warmup(const Inference& infer) {
        require(!started,"warmup must finish before the measured run");
        require(dataset.size()>=1024,"warmup requires at least 1024 input rows");
        Config warm=c;
        warm.count=1024;
        std::random_device entropy;
        std::uint64_t seed;
        do {
            seed=(std::uint64_t(entropy())<<32)^std::uint64_t(entropy());
        } while(std::find(warmup_seeds.begin(),warmup_seeds.end(),seed)!=warmup_seeds.end()||
                seed==c.seed);
        warmup_seeds.push_back(seed);
        const auto workload=generate_workload(seed,warm,dataset.size());
        Shared temporary;
        temporary.result.rows.resize(warm.count);
        run_online(warm,workload,dataset,temporary,infer,[](std::vector<float>,Inputs){});
        require(temporary.result.error.empty(),"warmup failed: "+temporary.result.error);
        require(metrics(warm,workload,temporary.result).completed==warm.count,
                "warmup did not complete all 1024 requests");
    }
    void run(const Inference& infer) {
        require(!started,"online.run() may be called only once");
        auto workload=generate_workload(c.seed,c,dataset.size());
        {
            std::lock_guard<std::mutex> lock(shared.mutex);
            started=true;current=std::move(workload);shared.result=Result{};
            shared.result.rows.resize(c.count);shared.origin=Clock::time_point{};
        }
        run_online(c,current,dataset,shared,infer,
            [&](std::vector<float> logits,Inputs generated) {
                retained_logits=std::move(logits);
                retained_generated=std::move(generated);
            });
        finished=shared.result.error.empty()&&
                 retained_generated.size()==c.count&&!retained_logits.empty();
    }
    bool completed() const { return finished; }
    std::vector<std::size_t> copy_outputs(Tensor& output,Inputs& generated) {
        require(completed(),"online execution did not complete all requests");
        std::vector<std::size_t> order(c.count),inputs(c.count);
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](std::size_t a,std::size_t b) {
            return current.plans[a].input<current.plans[b].input;
        });
        output=Tensor({c.count,mc26::MAX_DECODE_TOKENS,mc26::VOCAB_SIZE});
        generated.resize(c.count);
        const auto row_size=mc26::MAX_DECODE_TOKENS*mc26::VOCAB_SIZE;
        for(std::size_t row=0;row<c.count;++row) {
            auto id=order[row];inputs[row]=current.plans[id].input;
            generated[row]=std::move(retained_generated[id]);
            std::memcpy(output.data()+row*row_size,retained_logits.data()+id*row_size,row_size*sizeof(float));
        }
        std::vector<float>().swap(retained_logits);
        return inputs;
    }
    bool record_validation(const ValidationResult& validation,double elapsed) {
        std::lock_guard<std::mutex> lock(shared.mutex);
        std::vector<std::size_t> order(c.count);
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](std::size_t a,std::size_t b) {
            return current.plans[a].input<current.plans[b].input;
        });
        for(auto row:validation.mismatches) {
            require(row<c.count,"invalid validation row");
            shared.result.rows[order[row]].mismatch=true;
        }
        shared.result.validation={validation.max_abs,validation.sum_abs,validation.compared};
        shared.result.validation_duration_s=elapsed;
        shared.result.validation_done=true;
        return metrics(c,current,shared.result).eligible;
    }
    int finish() {
        std::lock_guard<std::mutex> lock(shared.mutex);
        const auto m=metrics(c,current,shared.result);
        const bool successful=finished&&m.completed==c.count&&
                              shared.result.error.empty();
        return successful&&(!c.validate||m.eligible)?0:1;
    }
};

Environment::Environment(const Options& options)
    :impl_(std::make_unique<Impl>(options)) {}
Environment::~Environment()=default;
void Environment::prepare_inputs(Inputs inputs){impl_->prepare_inputs(std::move(inputs));}
void Environment::warmup(const Inference& infer) {
    MPI_Barrier(MPI_COMM_WORLD);
    if(impl_->mpi_rank==0)impl_->warmup(infer);
    else infer();
    MPI_Barrier(MPI_COMM_WORLD);
}
void Environment::run(const Inference& infer) {
    MPI_Barrier(MPI_COMM_WORLD);
    if(impl_->mpi_rank==0) {
        impl_->run(infer);
        require(impl_->shared.result.error.empty(),"online execution failed: "+impl_->shared.result.error);
    } else infer();
    MPI_Barrier(MPI_COMM_WORLD);
}
double Environment::elapsed_seconds() const {return impl_->shared.result.duration_s;}
bool Environment::completed() const{return impl_->completed();}
std::vector<std::size_t> Environment::copy_outputs(Tensor& logits,Inputs& generated) {
    return impl_->copy_outputs(logits,generated);
}
bool Environment::record_validation(const ValidationResult& result,double elapsed) {
    return impl_->record_validation(result,elapsed);
}
void Environment::print_metrics() const {
    const auto m=metrics(impl_->c,impl_->current,impl_->shared.result);
    std::printf("Weighted E2E latency: %lf (ms)\n",m.weighted_e2e_ms);
    if(impl_->c.validate) {
        std::printf("Grading E2E latency: %lf (ms)\n",m.penalized_e2e_ms);
        std::printf("Mismatched requests: %zu/%zu\n",m.mismatched,impl_->c.count);
    }
    if(!impl_->shared.result.error.empty())
        std::fprintf(stderr,"error: %s\n",impl_->shared.result.error.c_str());
}
int Environment::finish() {
    return impl_->finish();
}
void read_reference_rows(std::istream& file,std::streamoff offset,
                         std::size_t row_bytes,std::size_t count,
                         const std::vector<std::size_t>& input_ids,void* destination) {
    require(input_ids.empty()||input_ids.size()==count,"reference row count mismatch");
    auto* output=static_cast<char*>(destination);
    if(input_ids.empty()) {
        file.seekg(offset,std::ios::beg);
        file.read(output,static_cast<std::streamsize>(count*row_bytes));
    } else {
        for(std::size_t row=0;row<count;++row) {
            file.seekg(offset+static_cast<std::streamoff>(input_ids[row]*row_bytes),std::ios::beg);
            file.read(output+row*row_bytes,static_cast<std::streamsize>(row_bytes));
            require(bool(file),"failed while reading decode answer");
        }
    }
}
void print_options() {
    std::printf(" Online options:\n"
                "  --seed N: arrivals, input shuffle and priorities (default 42)\n");
}

}
