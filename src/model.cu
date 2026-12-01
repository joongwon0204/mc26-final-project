#include "model.h"

#include "config.h"
#include "online_env.h"

#include <cuda_runtime.h>
#include <mpi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define CKE(x)                                                                       \
    do {                                                                             \
        cudaError_t err_ = (x);                                                      \
        if (err_ != cudaSuccess)                                                     \
            throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(err_)); \
    } while (0)

namespace engine {

constexpr int STEPS = static_cast<int>(mc26::MAX_DECODE_TOKENS);
constexpr std::size_t ROW = gpu::VOCAB;
constexpr std::size_t OUT_FLOATS = STEPS * ROW;
constexpr int HDR_INTS = 16;
constexpr std::size_t SLOT_FLOATS = OUT_FLOATS + HDR_INTS;
constexpr std::size_t SLOT_BYTES = SLOT_FLOATS * sizeof(float);

enum Tag { TAG_REQ = 11, TAG_CLOSE = 12, TAG_RESULT = 13, TAG_DONE = 14, TAG_STATUS = 15 };

// Iteration time model (ms) fitted on measured timelines; only used to
// estimate when a GPU's current iteration ends (dispatch tie-break).
static double predict_iter_ms(int T, int R) {
    const double E = 16.0 * (1.0 - std::pow(14.0 / 16.0, T));
    return 2.64 + 0.240 * E + 0.0845 * T + 0.031 * R;
}

static int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : def;
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Pinned, device-mapped buffers holding one request's 8 x VOCAB logits (plus a
// small header used for MPI transfers).
class OutputPool {
public:
    explicit OutputPool(std::size_t n) {
        CKE(cudaHostAlloc(reinterpret_cast<void**>(&base_), n * SLOT_BYTES,
                          cudaHostAllocMapped | cudaHostAllocPortable));
        free_.reserve(n);
        for (std::size_t i = n; i-- > 0;) free_.push_back(base_ + i * SLOT_FLOATS);
    }
    ~OutputPool() { cudaFreeHost(base_); }
    float* acquire() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !free_.empty(); });
        float* p = free_.back();
        free_.pop_back();
        return p;
    }
    void release(float* p) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            free_.push_back(p);
        }
        cv_.notify_one();
    }
    static void release_cb(float* p, void* ctx) noexcept { static_cast<OutputPool*>(ctx)->release(p); }

private:
    float* base_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<float*> free_;
};

struct Request {
    std::size_t id = 0;
    int prio = 1;
    std::vector<int> tokens;
};

class Sink {
public:
    virtual ~Sink() = default;
    virtual void complete(std::size_t id, int prio, std::vector<int>&& gen, float* out, int gpu) = 0;
};

struct IterRec {
    double t0, t1;
    int T, R, fresh;
};

struct WorkerStats {
    long iters = 0;
    long tokens = 0;
    long seqs = 0;
    double busy = 0;
    int max_T = 0;
    long reused = 0;
    std::vector<IterRec> timeline;
    std::vector<int> counts;  // per iteration: T then NLAYER*NEXP expert counts
};

class Worker {
public:
    Worker(gpu::GpuModel* m, int global_index) : m_(m), global_(global_index) {
        prefix_reuse_ = env_int("MC_PREFIX", 1) != 0;
    }

    void start(Sink* sink, OutputPool* pool) {
        closed_ = false;
        stats_ = WorkerStats{};
        th_ = std::thread([this, sink, pool] { loop(sink, pool); });
    }
    void push(Request&& r) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            inbox_.push_back(std::move(r));
        }
        cv_.notify_one();
    }
    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_.notify_one();
    }
    void join() {
        if (th_.joinable()) th_.join();
        if (!error_.empty()) throw std::runtime_error(error_);
    }
    const WorkerStats& stats() const { return stats_; }

    std::atomic<int> load{0};
    std::atomic<double> est_end{0.0};  // estimated end of the running iteration (local clock, s)
    std::atomic<long> iters{0};        // iterations launched
    std::function<void(int, double, long)> on_iteration;  // (gpu, remaining seconds, iterations), may be empty

private:
    struct Act {
        Request req;
        int slot = -1;
        int ctx = 0;
        std::vector<int> gen;
        float* out = nullptr;
    };

    // KV slot bookkeeping for prefix reuse. A slot keeps the prompt whose KV it
    // holds; its first `stable` positions are valid and will not be rewritten
    // by the iteration being planned.
    struct SlotInfo {
        std::vector<int> toks;
        int stable = 0;
        bool busy = false;
    };

    static int lcp(const std::vector<int>& a, const std::vector<int>& b) {
        const int n = static_cast<int>(std::min(a.size(), b.size()));
        int i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return i;
    }

    // Picks a slot for prompt P and returns the number of leading positions
    // whose KV is already present (or copied) in that slot.
    int take_slot(const std::vector<int>& P, std::vector<SlotInfo>& slots, std::deque<int>& free_q, int& slot) {
        const int L = static_cast<int>(P.size());
        int best = -1, best_m = 0;
        bool best_free = false;
        if (prefix_reuse_) {
            for (int s = 0; s < static_cast<int>(slots.size()); ++s) {
                const SlotInfo& si = slots[s];
                if (si.stable <= 0) continue;
                const int m = std::min({lcp(P, si.toks), si.stable, L - 1});
                if (m <= 0) continue;
                if (m > best_m || (m == best_m && !si.busy && !best_free)) {
                    best = s; best_m = m; best_free = !si.busy;
                }
            }
        }
        if (best >= 0 && best_free) {
            slot = best;
            free_q.erase(std::find(free_q.begin(), free_q.end(), best));
        } else {
            slot = free_q.front();
            free_q.pop_front();
            if (best >= 0) m_->copy_kv(best, slot, best_m);
        }
        SlotInfo& si = slots[slot];
        si.toks = P;
        si.stable = best_m;
        si.busy = true;
        return best_m;
    }

    void loop(Sink* sink, OutputPool* pool) {
        try {
            CKE(cudaSetDevice(m_->device()));
            std::vector<SlotInfo> slots(m_->kv_slots());
            std::deque<int> free_q;
            for (int i = 0; i < m_->kv_slots(); ++i) free_q.push_back(i);
            std::vector<Act> act, fresh, finishing;
            int finishing_buf = 0;
            for (;;) {
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    if (act.empty() && finishing.empty())
                        cv_.wait(lk, [&] { return closed_ || !inbox_.empty(); });
                    if (act.empty() && finishing.empty() && inbox_.empty() && closed_) break;
                    int T = static_cast<int>(act.size());
                    while (!inbox_.empty() && !free_q.empty() &&
                           static_cast<int>(act.size() + fresh.size()) < gpu::R_MAX) {
                        const int L = static_cast<int>(inbox_.front().tokens.size());
                        if (T + L > gpu::T_MAX) break;
                        Act a;
                        a.req = std::move(inbox_.front());
                        inbox_.pop_front();
                        fresh.push_back(std::move(a));
                        T += L;
                    }
                }
                const bool work = !act.empty() || !fresh.empty();
                int buf = 0, t = 0, r = 0;
                double t0 = 0;
                if (work) {
                    for (auto& a : fresh) {
                        a.ctx = take_slot(a.req.tokens, slots, free_q, a.slot);
                        stats_.reused += a.ctx;
                        a.out = pool->acquire();
                    }
                    gpu::Plan* p = m_->plan();
                    for (auto& a : act) {
                        p->seq[r] = gpu::SeqDesc{a.slot, t, 1, a.ctx};
                        p->tok_id[t] = a.gen.back();
                        p->tok_pos[t] = a.ctx;
                        p->tok_slot[t] = a.slot;
                        p->last_tok[r] = t;
                        p->out_ptr[r] = a.out + a.gen.size() * ROW;
                        ++t;
                        ++r;
                    }
                    for (auto& a : fresh) {
                        const int L = static_cast<int>(a.req.tokens.size());
                        const int m = a.ctx;  // reused prefix positions
                        p->seq[r] = gpu::SeqDesc{a.slot, t, L - m, m};
                        for (int i = m; i < L; ++i) {
                            p->tok_id[t + i - m] = a.req.tokens[i];
                            p->tok_pos[t + i - m] = i;
                            p->tok_slot[t + i - m] = a.slot;
                        }
                        p->last_tok[r] = t + L - m - 1;
                        p->out_ptr[r] = a.out;
                        t += L - m;
                        ++r;
                    }
                    p->T = t;
                    p->R = r;
                    t0 = now_s();
                    buf = m_->launch();
                    const double rem = predict_iter_ms(t, r) * 1e-3;
                    est_end.store(t0 + rem);
                    const long it = iters.fetch_add(1) + 1;
                    if (on_iteration) on_iteration(global_, rem, it);
                }
                // Requests finished by the previous iteration: their last logits
                // row is copied to the host while the new iteration runs.
                if (!finishing.empty()) {
                    m_->wait_copy(finishing_buf);
                    for (Act& a : finishing) {
                        const int n = static_cast<int>(a.gen.size());
                        if (n < STEPS) std::memset(a.out + n * ROW, 0, (STEPS - n) * ROW * sizeof(float));
                        slots[a.slot].busy = false;
                        free_q.push_back(a.slot);
                        stats_.seqs++;
                        sink->complete(a.req.id, a.req.prio, std::move(a.gen), a.out, global_);
                        load.fetch_sub(1);
                    }
                    finishing.clear();
                }
                if (!work) continue;
                const int* next = m_->wait();
                const double t1 = now_s();
                stats_.busy += t1 - t0;
                stats_.timeline.push_back(IterRec{t0, t1, t, r, static_cast<int>(fresh.size())});
                if (m_->count_log_) {
                    stats_.counts.push_back(t);
                    stats_.counts.insert(stats_.counts.end(), m_->count_log_, m_->count_log_ + gpu::NLAYER * gpu::NEXP);
                }
                stats_.iters++;
                stats_.tokens += t;
                stats_.max_T = std::max(stats_.max_T, t);
                r = 0;
                for (auto& a : act) {
                    a.gen.push_back(next[r++]);
                    a.ctx += 1;
                }
                for (auto& a : fresh) {
                    a.gen.push_back(next[r++]);
                    a.ctx = static_cast<int>(a.req.tokens.size());
                    slots[a.slot].stable = a.ctx;
                    act.push_back(std::move(a));
                }
                fresh.clear();
                for (std::size_t i = 0; i < act.size();) {
                    const int n = static_cast<int>(act[i].gen.size());
                    if (n >= STEPS || act[i].gen.back() == mc26::EOS_TOKEN_ID) {
                        finishing.push_back(std::move(act[i]));
                        if (i + 1 != act.size()) act[i] = std::move(act.back());
                        act.pop_back();
                    } else {
                        ++i;
                    }
                }
                finishing_buf = buf;
            }
        } catch (const std::exception& e) {
            error_ = e.what();
            std::fprintf(stderr, "worker %d error: %s\n", global_, e.what());
            std::fflush(stderr);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    gpu::GpuModel* m_;
    int global_;
    bool prefix_reuse_ = true;
    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Request> inbox_;
    bool closed_ = false;
    std::string error_;
    WorkerStats stats_;
};

struct ReqRec {
    int prio = 0, gpu = -1;
    double t_deq = 0, t_done = 0;
};
static std::vector<ReqRec>* g_req_recs = nullptr;  // rank 0 only, indexed by request id

// Rank 0's view of the requests each GPU still owes (for the dispatcher).
struct Tracker {
    struct Out { std::size_t id; int prio; int len; long it0; };  // it0: GPU iteration count at dispatch
    std::mutex mu;
    std::vector<std::vector<Out>> per_gpu;
    void add(int g, const Out& o) {
        std::lock_guard<std::mutex> lk(mu);
        per_gpu[g].push_back(o);
    }
    void remove(int g, std::size_t id) {
        std::lock_guard<std::mutex> lk(mu);
        auto& v = per_gpu[g];
        for (std::size_t i = 0; i < v.size(); ++i)
            if (v[i].id == id) { v[i] = v.back(); v.pop_back(); return; }
    }
};
Tracker* g_tracker = nullptr;

class LocalSink : public Sink {
public:
    explicit LocalSink(OutputPool* pool) : pool_(pool) {}
    void complete(std::size_t id, int, std::vector<int>&& gen, float* out, int gpu) override {
        if (g_req_recs && id < g_req_recs->size()) (*g_req_recs)[id].t_done = now_s();
        if (g_tracker) g_tracker->remove(gpu, id);
        Tensor logits = Tensor::adopt({1, static_cast<std::size_t>(STEPS), ROW}, out,
                                      TensorRelease{&OutputPool::release_cb, pool_});
        std::vector<std::vector<int>> g(1);
        g[0] = std::move(gen);
        online_submit_output({id}, std::move(logits), std::move(g));
    }

private:
    OutputPool* pool_;
};

class RemoteSink : public Sink {
public:
    explicit RemoteSink(OutputPool* pool) : pool_(pool) {}
    void complete(std::size_t id, int prio, std::vector<int>&& gen, float* out, int gpu) override {
        int* h = reinterpret_cast<int*>(out + OUT_FLOATS);
        h[0] = gpu;
        h[1] = static_cast<int>(id & 0x7fffffff);
        h[2] = static_cast<int>(id >> 31);
        h[3] = prio;
        h[4] = static_cast<int>(gen.size());
        for (int i = 0; i < STEPS; ++i) h[5 + i] = i < static_cast<int>(gen.size()) ? gen[i] : -1;
        MPI_Send(out, static_cast<int>(SLOT_BYTES), MPI_BYTE, 0, TAG_RESULT, MPI_COMM_WORLD);
        pool_->release(out);
    }

private:
    OutputPool* pool_;
};

class Engine {
public:
    explicit Engine(const std::string& path) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
        MPI_Comm_size(MPI_COMM_WORLD, &size_);
        int ndev = 0;
        CKE(cudaGetDeviceCount(&ndev));
        ndev = std::min(ndev, env_int("MC_NGPU", ndev));
        if (ndev <= 0) throw std::runtime_error("no CUDA devices");
        const int slots = env_int("MC_SLOTS", 96);
        stats_ = env_int("MC_STATS", 0) != 0;
        hp_reserve_ = env_int("MC_HP_RESERVE", 1);
        hp_prio_ = env_int("MC_HP_PRIO", 5);
        dispatch_ = env_int("MC_DISPATCH", 1);

        std::vector<int> counts(size_);
        MPI_Allgather(&ndev, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        for (int r = 0; r < size_; ++r)
            for (int i = 0; i < counts[r]; ++i) gpus_.push_back({r, i});

        std::vector<gpu::GpuModel*> raw;
        for (int d = 0; d < ndev; ++d) {
            models_.emplace_back(new gpu::GpuModel(d, slots));
            raw.push_back(models_.back().get());
        }
        {
            ModelLoader loader(path);
            gpu::GpuModel::load_all(loader, raw);
        }
        {
            const int rmax = env_int("MC_GRAPH_RMAX", 64);
            std::vector<std::thread> th;
            for (gpu::GpuModel* m : raw) th.emplace_back([m, rmax] { m->precapture(rmax); });
            for (auto& t : th) t.join();
        }
        pool_.reset(new OutputPool(rank_ == 0 ? 1280 : 512));
        int base = 0;
        for (int r = 0; r < rank_; ++r) base += counts[r];
        for (int d = 0; d < ndev; ++d) workers_.emplace_back(new Worker(models_[d].get(), base + d));
        remote_load_.reset(new std::atomic<int>[gpus_.size()]);
        remote_end_.reset(new std::atomic<double>[gpus_.size()]);
        remote_iters_.reset(new std::atomic<long>[gpus_.size()]);
        for (std::size_t i = 0; i < gpus_.size(); ++i) { remote_load_[i] = 0; remote_end_[i] = 0.0; remote_iters_[i] = 0; }
        tracker_.per_gpu.assign(gpus_.size(), {});
    }

    void run() {
        if (rank_ == 0) run_root();
        else run_remote();
    }

private:
    struct GpuRef { int rank, local; };

    int load_of(int g) const {
        if (gpus_[g].rank == 0) return workers_[gpus_[g].local]->load.load();
        return remote_load_[g].load();
    }
    double end_of(int g) const {
        if (gpus_[g].rank == 0) return workers_[gpus_[g].local]->est_end.load();
        return remote_end_[g].load();
    }
    long iters_of(int g) const {
        if (gpus_[g].rank == 0) return workers_[gpus_[g].local]->iters.load();
        return remote_iters_[g].load();
    }

    // Weighted greedy dispatch: the GPU minimizing prio * (estimated finish of
    // the new request) + (estimated delay it adds to that GPU's outstanding
    // requests, weighted by their priorities), from the iteration cost model.
    // Low-priority requests never use the first hp_reserve_ GPUs.
    int pick_greedy(int prio, int len, bool hp, double now) {
        const int G = static_cast<int>(gpus_.size());
        int best = -1;
        double best_cost = 0;
        std::lock_guard<std::mutex> lk(tracker_.mu);
        for (int g = 0; g < G; ++g) {
            if (!hp && hp_reserve_ > 0 && hp_reserve_ < G && g < hp_reserve_) continue;
            const long itn = iters_of(g);
            int R0 = 0, T0 = 0;
            for (const auto& o : tracker_.per_gpu[g]) { ++R0; T0 += itn > o.it0 ? 1 : o.len; }
            const double d0 = R0 ? predict_iter_ms(std::max(T0, 1), R0) : 0.0;
            const double d1 = predict_iter_ms(T0 + len, R0 + 1);
            const double dd0 = R0 ? predict_iter_ms(R0, R0) : 0.0;
            const double dd1 = predict_iter_ms(R0 + 1, R0 + 1);
            double slow = 0;
            for (const auto& o : tracker_.per_gpu[g]) {
                const long gen = std::max(0L, std::min(7L, itn - o.it0 - 1));
                slow += o.prio * ((d1 - d0) + (dd1 - dd0) * static_cast<double>(7 - gen));
            }
            const double rem = std::max(0.0, end_of(g) - now) * 1e3;
            const double cost = prio * (rem + d1 + 7 * dd1) + slow;
            if (best < 0 || cost < best_cost) { best = g; best_cost = cost; }
        }
        return best;
    }

    void run_root() {
        for (std::size_t i = 0; i < gpus_.size(); ++i) remote_end_[i] = 0.0;
        for (auto& w : workers_) w->est_end = 0.0;
        for (auto& v : tracker_.per_gpu) v.clear();
        g_tracker = &tracker_;
        LocalSink sink(pool_.get());
        for (auto& w : workers_) w->start(&sink, pool_.get());
        std::thread receiver;
        std::string recv_error;
        if (size_ > 1) {
            receiver = std::thread([&] {
                try { receive_loop(); } catch (const std::exception& e) { recv_error = e.what(); }
            });
        }
        std::vector<std::vector<int>> inputs;
        std::vector<std::size_t> ids;
        std::vector<int> prios;
        std::vector<int> order;
        std::vector<int> msg;
        const int G = static_cast<int>(gpus_.size());
        int rr = 0;
        std::vector<ReqRec> recs(stats_ ? 1 << 16 : 0);
        g_req_recs = stats_ ? &recs : nullptr;
        const double epoch = now_s();
        while (online_dequeue_requests(inputs, ids, prios, 1u << 20) > 0) {
            const double tdq = now_s();
            order.resize(ids.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prios[a] > prios[b]; });
            for (int k : order) {
                // The first hp_reserve_ GPUs serve only high-priority requests,
                // which go nowhere else; their batches stay small.
                const bool hp = prios[k] >= hp_prio_;
                // least loaded GPU; ties go to the one whose iteration ends first
                int best = -1, best_load = 1 << 30;
                double best_end = 0;
                const double now = now_s();
                if (dispatch_ == 1) best = pick_greedy(prios[k], static_cast<int>(inputs[k].size()), hp, now);
                else
                for (int j = 0; j < G; ++j) {
                    const int g = (rr + j) % G;
                    if (hp_reserve_ > 0 && hp_reserve_ < G && (g < hp_reserve_) != hp) continue;
                    const int l = load_of(g);
                    const double e = std::max(now, end_of(g));
                    if (l < best_load || (l == best_load && e < best_end)) { best_load = l; best = g; best_end = e; }
                }
                rr = (rr + 1) % G;
                Request req;
                req.id = ids[k];
                req.prio = prios[k];
                req.tokens = std::move(inputs[k]);
                const GpuRef ref = gpus_[best];
                if (g_req_recs && req.id < recs.size()) recs[req.id] = ReqRec{req.prio, best, tdq, 0};
                tracker_.add(best, Tracker::Out{req.id, req.prio, static_cast<int>(req.tokens.size()), iters_of(best)});
                if (ref.rank == 0) {
                    workers_[ref.local]->load.fetch_add(1);
                    workers_[ref.local]->push(std::move(req));
                } else {
                    remote_load_[best].fetch_add(1);
                    msg.assign({ref.local, static_cast<int>(req.id & 0x7fffffff), static_cast<int>(req.id >> 31),
                                req.prio, static_cast<int>(req.tokens.size())});
                    msg.insert(msg.end(), req.tokens.begin(), req.tokens.end());
                    MPI_Send(msg.data(), static_cast<int>(msg.size()), MPI_INT, ref.rank, TAG_REQ, MPI_COMM_WORLD);
                }
            }
        }
        for (auto& w : workers_) w->close();
        for (int r = 1; r < size_; ++r) MPI_Send(nullptr, 0, MPI_INT, r, TAG_CLOSE, MPI_COMM_WORLD);
        for (auto& w : workers_) w->join();
        if (receiver.joinable()) receiver.join();
        if (!recv_error.empty()) throw std::runtime_error(recv_error);
        print_stats();
        if (stats_ && env_int("MC_STATS", 0) >= 2) dump_timeline(recs, epoch);
        g_req_recs = nullptr;
        g_tracker = nullptr;
    }

    void dump_timeline(const std::vector<ReqRec>& recs, double epoch) {
        FILE* f = std::fopen("prof/req.csv", "w");
        if (f) {
            std::fprintf(f, "id,prio,gpu,t_deq,t_done\n");
            for (std::size_t i = 0; i < recs.size(); ++i)
                if (recs[i].gpu >= 0)
                    std::fprintf(f, "%zu,%d,%d,%.6f,%.6f\n", i, recs[i].prio, recs[i].gpu,
                                 (recs[i].t_deq - epoch) * 1e3, (recs[i].t_done - epoch) * 1e3);
            std::fclose(f);
        }
        f = std::fopen("prof/counts.txt", "w");
        if (f) {
            for (std::size_t g = 0; g < workers_.size(); ++g) {
                const std::vector<int>& c = workers_[g]->stats().counts;
                for (std::size_t i = 0; i + 1 + gpu::NLAYER * gpu::NEXP <= c.size(); i += 1 + gpu::NLAYER * gpu::NEXP) {
                    for (std::size_t k = 0; k <= gpu::NLAYER * gpu::NEXP; ++k) std::fprintf(f, "%d ", c[i + k]);
                    std::fprintf(f, "\n");
                }
            }
            std::fclose(f);
        }
        f = std::fopen("prof/iter.csv", "w");
        if (f) {
            std::fprintf(f, "gpu,t0,t1,T,R,fresh\n");
            for (std::size_t g = 0; g < workers_.size(); ++g)
                for (const IterRec& r : workers_[g]->stats().timeline)
                    std::fprintf(f, "%zu,%.6f,%.6f,%d,%d,%d\n", g, (r.t0 - epoch) * 1e3, (r.t1 - epoch) * 1e3, r.T,
                                 r.R, r.fresh);
            std::fclose(f);
        }
    }

    void receive_loop() {
        int pending_done = size_ - 1;
        std::vector<int> dummy(1);
        while (pending_done > 0) {
            MPI_Status st;
            MPI_Probe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &st);
            if (st.MPI_TAG == TAG_DONE) {
                MPI_Recv(dummy.data(), 1, MPI_INT, st.MPI_SOURCE, TAG_DONE, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                --pending_done;
                continue;
            }
            if (st.MPI_TAG == TAG_STATUS) {
                double msg[3];
                MPI_Recv(msg, 3, MPI_DOUBLE, st.MPI_SOURCE, TAG_STATUS, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                const int g = static_cast<int>(msg[0]);
                if (g >= 0 && g < static_cast<int>(gpus_.size())) {
                    remote_end_[g].store(now_s() + msg[1]);
                    remote_iters_[g].store(static_cast<long>(msg[2]));
                }
                continue;
            }
            if (st.MPI_TAG != TAG_RESULT) throw std::runtime_error("unexpected MPI tag on rank 0");
            float* buf = pool_->acquire();
            MPI_Recv(buf, static_cast<int>(SLOT_BYTES), MPI_BYTE, st.MPI_SOURCE, TAG_RESULT, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            const int* h = reinterpret_cast<const int*>(buf + OUT_FLOATS);
            const int g = h[0];
            const std::size_t id = static_cast<std::size_t>(h[1]) | (static_cast<std::size_t>(h[2]) << 31);
            const int n = h[4];
            std::vector<std::vector<int>> gen(1);
            gen[0].assign(h + 5, h + 5 + n);
            remote_load_[g].fetch_sub(1);
            if (g_tracker) g_tracker->remove(g, id);
            if (g_req_recs && id < g_req_recs->size()) (*g_req_recs)[id].t_done = now_s();
            Tensor logits = Tensor::adopt({1, static_cast<std::size_t>(STEPS), ROW}, buf,
                                          TensorRelease{&OutputPool::release_cb, pool_.get()});
            online_submit_output({id}, std::move(logits), std::move(gen));
        }
    }

    void run_remote() {
        RemoteSink sink(pool_.get());
        for (auto& w : workers_) {
            w->on_iteration = [](int gpu, double rem, long it) {
                const double msg[3] = {static_cast<double>(gpu), rem, static_cast<double>(it)};
                MPI_Send(msg, 3, MPI_DOUBLE, 0, TAG_STATUS, MPI_COMM_WORLD);
            };
        }
        for (auto& w : workers_) w->start(&sink, pool_.get());
        std::vector<int> buf(64);
        for (;;) {
            MPI_Status st;
            MPI_Probe(0, MPI_ANY_TAG, MPI_COMM_WORLD, &st);
            int n = 0;
            MPI_Get_count(&st, MPI_INT, &n);
            if (static_cast<int>(buf.size()) < std::max(n, 1)) buf.resize(std::max(n, 1));
            MPI_Recv(buf.data(), n, MPI_INT, 0, st.MPI_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (st.MPI_TAG == TAG_CLOSE) break;
            Request req;
            const int local = buf[0];
            req.id = static_cast<std::size_t>(buf[1]) | (static_cast<std::size_t>(buf[2]) << 31);
            req.prio = buf[3];
            req.tokens.assign(buf.begin() + 5, buf.begin() + 5 + buf[4]);
            workers_[local]->load.fetch_add(1);
            workers_[local]->push(std::move(req));
        }
        for (auto& w : workers_) w->close();
        for (auto& w : workers_) w->join();
        int z = 0;
        MPI_Send(&z, 1, MPI_INT, 0, TAG_DONE, MPI_COMM_WORLD);
        print_stats();
    }

    void print_stats() {
        if (!stats_) return;
        for (std::size_t i = 0; i < workers_.size(); ++i) {
            const WorkerStats& s = workers_[i]->stats();
            std::fprintf(stderr, "[rank %d gpu %zu] iters=%ld seqs=%ld tokens=%ld reused=%ld maxT=%d busy=%.1fms avg_iter=%.2fms\n",
                         rank_, i, s.iters, s.seqs, s.tokens, s.reused, s.max_T, s.busy * 1e3,
                         s.iters ? s.busy * 1e3 / s.iters : 0.0);
        }
        std::fflush(stderr);
    }

    int rank_ = 0, size_ = 1;
    bool stats_ = false;
    int hp_reserve_ = 1;  // GPUs dedicated to high-priority requests
    int hp_prio_ = 5;     // priority threshold of "high priority"
    int dispatch_ = 1;    // 1: weighted greedy, 0: least loaded
    Tracker tracker_;
    std::unique_ptr<std::atomic<long>[]> remote_iters_;
    std::vector<GpuRef> gpus_;
    std::vector<std::unique_ptr<gpu::GpuModel>> models_;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::unique_ptr<OutputPool> pool_;
    std::unique_ptr<std::atomic<int>[]> remote_load_;
    std::unique_ptr<std::atomic<double>[]> remote_end_;  // rank-0 clock
};

}  // namespace engine

PhiTinyMoEModel::PhiTinyMoEModel(const std::string& model_file)
    : engine_(new engine::Engine(model_file)) {}

PhiTinyMoEModel::~PhiTinyMoEModel() = default;

void PhiTinyMoEModel::generate_decode(std::size_t max_new_tokens) const {
    if (max_new_tokens != mc26::MAX_DECODE_TOKENS)
        throw std::invalid_argument("max_new_tokens must equal MAX_DECODE_TOKENS");
    engine_->run();
}
