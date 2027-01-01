// Fixed-threshold higher SSCR on regular path H1 over F2.
#define PY_SSIZE_T_CLEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Python.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace {
using namespace std;
using Word=uint64_t;
using Key=uint64_t;
using Team=array<int,4>;
using Row=array<int,4>;
struct Edge {int u,v;};
struct Score {int q=0,loss=0;};
struct Answer {int q=0,loss=0,from_base=0;};

static void check(bool ok,const char *msg){
    if(!ok)throw invalid_argument(msg);
}
static int top(Word x){
#ifdef _MSC_VER
    unsigned long k; _BitScanReverse64(&k,x); return int(k);
#else
    return 63-__builtin_clzll(x);
#endif
}
static int low(Word x){
#ifdef _MSC_VER
    unsigned long k; _BitScanForward64(&k,x); return int(k);
#else
    return __builtin_ctzll(x);
#endif
}

// Most projected spaces fit in one word *after* two-term relations
// have been contracted. The same elimination works with arbitrary width.
struct Wide {
    vector<Word> a;
    explicit operator bool()const{return !a.empty();}
    Wide& operator^=(const Wide& other){
        if(a.size()<other.a.size())a.resize(other.a.size());
        for(size_t i=0;i<other.a.size();++i)a[i]^=other.a[i];
        while(!a.empty()&&!a.back())a.pop_back();
        return *this;
    }
};
static int top(const Wide& x){return int(64*(x.a.size()-1))+top(x.a.back());}
template<class X> X unit(int j);
template<> Word unit<Word>(int j){return Word(1)<<(j%64);}
template<> Wide unit<Wide>(int j){
    Wide x; x.a.resize(1+j/64);x.a.back()=unit<Word>(j);return x;
}

struct Forest {
    vector<int> parent;
    void reset(int n){parent.assign(n,-1);}
    int find(int x){
        while(parent[x]>=0){
            if(parent[parent[x]]>=0)parent[x]=parent[parent[x]];
            x=parent[x];
        }
        return x;
    }
    bool merge(int x,int y){
        x=find(x);y=find(y);if(x==y)return false;
        if(parent[x]>parent[y])swap(x,y);
        parent[x]+=parent[y];parent[y]=x;
        return true;
    }
};

// Flat tables on small panels; avoid a quadratic allocation on sparse panels.
template<class T> struct Table {
    vector<T> dense;
    unordered_map<Key,T> sparse;
    void init(int n,size_t m){
        Key n2=Key(n)*n;
        if(n2<=1048576 || n2<=16*m)dense.resize(size_t(n2));
    }
    T& ref(Key key){return dense.empty()?sparse[key]:dense[size_t(key)];}
    T get(Key key) const{
        if(!dense.empty())return dense[size_t(key)];
        auto p=sparse.find(key);
        return p==sparse.end()?T{}:p->second;
    }
};

struct Arc {int u,v; Key key;};
struct Request {Team vertex; int k,index; double threshold;};
struct QueryBase {
    Score ans;
    int components=0;
    vector<pair<int,int>> terminals;
};
struct Need {int vertex; Key edge;};
struct Plan {
    int n;
    vector<Request> tasks;
    vector<int> last;
    vector<int> rank;
    vector<double> cuts;
    vector<QueryBase> fixed;
    Table<int> base_birth;
    vector<Key> keys;
    vector<vector<Need>> needed;
    explicit Plan(int n_):n(n_){}
    Key key(int u,int v)const{return Key(u)*n+v;}
    int count()const{return int(tasks.size());}
    // Visit highly connected vertices first in the exterior bitset search.
    // This is an internal permutation, never a change to the resampling order.
    void arrange(const vector<Edge>& ref,const vector<double>& w){
        check(ref.size()==w.size(),"Arc count does not match weights");
        vector<int> deg(n),order(n);
        for(size_t i=0;i<ref.size();++i){
            auto [u,v]=ref[i];
            check(u>=0&&v>=0&&u<n&&v<n,"Unknown arc endpoint");
            if(abs(w[i])<=cuts.back()){++deg[u];++deg[v];}
        }
        iota(order.begin(),order.end(),0);
        stable_sort(order.begin(),order.end(),[&](int i,int j){return deg[i]>deg[j];});
        rank.resize(n);
        for(int i=0;i<n;++i)rank[order[i]]=i;
        auto original=last;
        for(int i=0;i<n;++i)last[rank[i]]=original[i];
        for(auto& t:tasks)for(int j=0;j<t.k;++j)t.vertex[j]=rank[t.vertex[j]];
    }
    void setup(const vector<Team>& groups,const vector<double>& t){
        check(n>0 && groups.size()==t.size() && !t.empty(),"Invalid query dimensions");
        last.assign(n,-1);
        for(int i=0;i<int(t.size());++i){
            auto g=groups[i];int k=g[3]==-1?3:4;
            check(isfinite(t[i]) && t[i]>=0,"A query threshold must be finite and nonnegative");
            for(int j=0;j<k;++j){
                check(g[j]>=0 && g[j]<n,"Unknown query vertex");
                for(int l=0;l<j;++l)check(g[l]!=g[j],"Repeated query vertex");
            }
            tasks.push_back({g,k,i,t[i]});
        }
        stable_sort(tasks.begin(),tasks.end(),[](const auto& x,const auto& y){
            return x.threshold<y.threshold;
        });
        for(int i=0;i<count();++i){
            auto& r=tasks[i];
            cuts.push_back(r.threshold);
            for(int j=0;j<r.k;++j)last[r.vertex[j]]=i;
        }
    }
    int stage(double w)const{
        return int(lower_bound(cuts.begin(),cuts.end(),w)-cuts.begin());
    }
    int birth(const Table<int>& a,Key key)const{
        int x=a.get(key);return x?x-1:count();
    }
};

struct Extra {int i,a,b;};

// The projection onto arcs incident to T kills exactly the cycles avoiding T.
// First form coordinates modulo the projected boundaries. In this quotient
// the face spaces are spanned by pairs of arcs to one exterior component.
template<class X> struct Elim {
    vector<X> row,tag,carry,next;
    vector<int> used;
    void clear(){
        for(int p:used)row[p]=X{};
        used.clear();
    }
    void add(X x){
        while(x){
            int i=top(x);
            if(!row[i]){row[i]=move(x);used.push_back(i);return;}
            x^=row[i];
        }
    }
    X lift(X x){
        X y=x;
        while(x){
            int i=top(x);
            if(!row[i]){row[i]=move(x);tag[i]=move(y);used.push_back(i);return X{};}
            x^=row[i];y^=tag[i];
        }
        return y;
    }
    Score solve(int d,int k,int rankInc,const vector<int>& slot,
                const vector<Row>& constraints,const vector<Extra>& extra,
                const array<int,4>& nExtra){
        row.assign(d,X{});used.clear();
        for(auto& r:constraints){
            X x=unit<X>(slot[r[0]]);
            x^=unit<X>(slot[r[1]]);x^=unit<X>(slot[r[2]]);
            if(r[3])x^=unit<X>(slot[r[3]]);
            add(move(x));
        }
        int loss=d-int(used.size())-rankInc;
        check(loss>=0,"Negative projected loss");
        if(loss==0)return {};
        for(int j=0;j<k;++j)if(!nExtra[j])return {0,loss};
        // Replace each pivot by the coordinates on the remaining free columns.
        for(int i=0;i<d;++i){
            if(!row[i]){row[i]=unit<X>(i);continue;}
            X x=move(row[i]), y{};
            x^=unit<X>(i);
            while(x){
                int j=top(x);y^=row[j];x^=unit<X>(j);
            }
            row[i]=move(y);
        }
        array<int,4> order{0,1,2,3};
        for(int i=1;i<k;++i)
            for(int j=i;j>0&&nExtra[order[j]]<nExtra[order[j-1]];--j)
                swap(order[j],order[j-1]);
        normal.swap(row);
        row.assign(d,X{});used.clear();tag.resize(d);
        for(int a=0;a<k;++a){
            clear();
            for(auto& z:extra)if(z.i==order[a]){
                X x=normal[slot[z.a]];x^=normal[slot[z.b]];add(move(x));
            }
            if(used.empty())return {0,loss};
            if(!a){
                carry.clear();
                for(int i:used)carry.push_back(row[i]);
            }else{
                for(int i:used)tag[i]=X{};
                next.clear();
                for(auto& v:carry){
                    X x=lift(v);
                    if(x)next.push_back(move(x));
                }
                carry.swap(next);
                if(carry.empty())return {0,loss};
            }
        }
        check(int(carry.size())<=loss,"Intersection exceeds loss");
        return {int(carry.size()),loss};
    }
    vector<X> normal;
};

struct Half {int other,id;};
struct Route {int a=0,b=0;};

// A short online quotient removes redundant generators before any team sees
// them. A forest edge has label 0; each nonforest edge creates a coordinate.
// Killing one pivot updates only labels containing it. If the inline scratch
// space fills, emit every subsequent boundary; no dimension is truncated.
struct GeneratorFilter {
    static constexpr int blocks=4;
    using Label=array<Word,blocks>;
    vector<Label> labels;
    array<vector<int>,64*blocks> owners;
    Label free;
    bool active=true;
    void init(size_t m){
        labels.resize(m+1);
        free.fill(~Word(0));
    }
    void birth(int e){
        if(!active)return;
        for(int b=0;b<blocks;++b)if(free[b]){
            int k=low(free[b]);
            free[b]&=free[b]-1;
            labels[e][b]=unit<Word>(k);
            owners[64*b+k].push_back(e);
            return;
        }
        active=false;
    }
    bool accept(const Row& r){
        if(!active)return true;
        Label x;
        for(int b=0;b<blocks;++b)
            x[b]=labels[r[0]][b]^labels[r[1]][b]^labels[r[2]][b]^labels[r[3]][b];
        int w=blocks-1;
        while(w>=0&&!x[w])--w;
        if(w<0)return false;
        int k=top(x[w]);
        Word bit=unit<Word>(k);
        auto& hit=owners[64*w+k];
        for(int i:hit){
            auto& a=labels[i];
            if(!(a[w]&bit))continue;
            for(int b=0;b<=w;++b){
                a[b]^=x[b];
                for(Word z=a[b]&x[b];z;z&=z-1)owners[64*b+low(z)].push_back(i);
            }
        }
        hit.clear();free[w]|=bit;
        return true;
    }
};

// Compute only the partition of exterior neighbours, not all of H1(G-T).
// A long path can change that partition without touching any marked vertex.
struct Exterior {
    int n,blocks;
    vector<Word> adj,unseen,target,pending;
    vector<int> label,queue,visit,terminal;
    int epoch=0;
    explicit Exterior(int n_):n(n_),blocks(n<=1024?(n+63)/64:0),
        adj(size_t(n)*blocks),unseen(blocks),target(blocks),pending(blocks),
        label(n),visit(n),terminal(n){}
    void link(int u,int v){
        if(!blocks)return;
        adj[u*blocks+v/64]|=unit<Word>(v);
        adj[v*blocks+u/64]|=unit<Word>(u);
    }
    template<int B> int dense(const Request& r){
        const int b=B?B:blocks;
        fill_n(target.data(),b,0);
        fill_n(unseen.data(),b,~Word(0));
        for(int j=0;j<r.k;++j){
            int v=r.vertex[j];
            unseen[v/64]&=~unit<Word>(v);
            for(int i=0;i<b;++i)target[i]|=adj[v*b+i];
        }
        for(int i=0;i<b;++i)target[i]&=unseen[i];
        int count=0;
        for(int w=0;w<b;++w)while(target[w]){
            int v=w*64+low(target[w]);
            fill_n(pending.data(),b,0);pending[w]=unit<Word>(v);
            unseen[w]&=~pending[w];
            while(true){
                int block=0;
                while(block<b&&!pending[block])++block;
                if(block==b)break;
                v=block*64+low(pending[block]);pending[block]&=pending[block]-1;
                Word left=0;
                for(int i=0;i<b;++i){
                    Word fresh=adj[v*b+i]&unseen[i];
                    unseen[i]^=fresh;pending[i]|=fresh;left|=target[i]&unseen[i];
                }
                if(!left)break;
            }
            for(int i=w;i<b;++i){
                Word x=target[i]&~unseen[i];target[i]^=x;
                for(;x;x&=x-1)label[i*64+low(x)]=count;
            }
            ++count;
        }
        return count;
    }
    int components(const Request& r,const vector<vector<Half>>& at){
        if(blocks==4)return dense<4>(r);
        if(blocks)return dense<0>(r);
        ++epoch;
        for(int j=0;j<r.k;++j)visit[r.vertex[j]]=epoch;
        int count=0;terminal.clear();
        for(int j=0;j<r.k;++j)for(auto e:at[r.vertex[j]])
            if(visit[e.other]!=epoch)terminal.push_back(e.other);
        sort(terminal.begin(),terminal.end());
        for(int v:terminal){
            if(visit[v]==epoch)continue;
            queue.clear();queue.push_back(v);visit[v]=epoch;
            for(size_t a=0;a<queue.size();++a){
                int u=queue[a];label[u]=count;
                for(auto e:at[u])if(visit[e.other]!=epoch){
                    queue.push_back(e.other);visit[e.other]=epoch;
                }
            }
            ++count;
        }
        return count;
    }
};

struct Sweep {
    const Plan& p;
    Plan* build;
    bool compare;
    int stage=0;
    vector<int> head,link,until,marked,slot,compress;
    vector<Arc> edges;
    vector<vector<Half>> star,out,in;
    vector<Row> residual;
    vector<vector<Row>> rowsAt;
    vector<array<int,4>> anchor;
    vector<int> here,changes;
    int last_change=-1;
    vector<Extra> extra;
    Forest weak,equal;
    Exterior exterior;
    Table<Route> route;
    Table<int> active;
    Elim<Word> small;
    Elim<Wide> large;
    GeneratorFilter filter;

    Sweep(const Plan& plan,Plan* save,bool cached):p(plan),build(save),compare(cached),
        head(p.count(),-1),until(p.n),marked(p.n),star(p.n),out(p.n),in(p.n),
        rowsAt(p.n),exterior(p.n){
        weak.reset(p.n);
        if(build){
            build->fixed.resize(p.count());
            build->needed.resize(p.count());
        }
        if(compare)changes.assign(p.count()+1,0);
    }
    void changed(int t,int s){
        if(s==t)return;
        if(t>s)swap(t,s);
        ++changes[t];--changes[s];last_change=max(last_change,s-1);
    }
    void schedule(vector<Edge>& ed,const vector<double>& w){
        check(ed.size()==w.size(),"Arc count does not match weights");
        link.resize(ed.size());edges.reserve(ed.size()+1);
        edges.push_back({0,0,0});
        vector<int> degOut(p.n),degIn(p.n);
        active.init(p.n,ed.size());
        for(int i=int(ed.size())-1;i>=0;--i){
            auto [u,v]=ed[i];
            check(u>=0&&u<p.n&&v>=0&&v<p.n&&u!=v,"Invalid directed edge");
            check(isfinite(w[i]),"Invalid weight");
            double x=abs(w[i]);
            if(x==0||x>p.cuts.back())continue;
            if(!p.rank.empty()){
                u=p.rank[u];v=p.rank[v];ed[i]={u,v};
            }
            Key key=p.key(u,v);
            int t;
            if(compare){
                int s=p.birth(p.base_birth,key);
                t=(s<p.count()&&p.cuts[s]>=x&&(!s||p.cuts[s-1]<x))?s:p.stage(x);
                changed(s,t);
            }else t=p.stage(x);
            if(build)build->keys.push_back(key);
            int& mark=active.ref(key);
            check(!mark,"Duplicate directed edge");
            mark=t+1;link[i]=head[t];head[t]=i;
            ++degOut[u];++degIn[v];
        }
        if(compare){
            for(auto key:p.keys)if(!active.get(key))changed(p.birth(p.base_birth,key),p.count());
            partial_sum(changes.begin(),changes.end(),changes.begin());
            if(last_change<0)return;
        }
        slot.resize(ed.size()+1);route.init(p.n,ed.size());
        filter.init(ed.size());
        for(int j=0;j<p.n;++j){
            out[j].reserve(degOut[j]);in[j].reserve(degIn[j]);
            star[j].reserve(degOut[j]+degIn[j]);
            if(p.last[j]>=0)rowsAt[j].reserve(2*(degOut[j]+degIn[j]));
        }
    }

    // An edge/row that still lacks a witness in the other graph invalidates
    // reuse at every marked vertex it touches, up to the last missing edge.
    void support(int v,Key e){
        if(build && p.last[v]>=stage)build->needed[stage].push_back({v,e});
        if(compare)until[v]=max(until[v],p.birth(p.base_birth,e));
    }
    void relation(int u,int v,int x,int y,Row ids){
        if(p.last[u]<stage&&p.last[v]<stage&&(x<0||p.last[x]<stage)
            &&(y<0||p.last[y]<stage))return;
        if(!filter.accept(ids))return;
        int vertices[4]={u,v,x,y};
        int n=y>=0?4:(x>=0?3:2);
        for(int j=0;j<n;++j){
            int vertex=vertices[j];
            if(p.last[vertex]<stage)continue;
            Row hit{};int here=0,other=2;
            for(int i=0;i<n;++i){
                auto& e=edges[ids[i]];
                if(e.u==vertex||e.v==vertex)hit[here++]=ids[i];
                else{
                    hit[other++]=ids[i];
                    if(build||compare)support(vertex,e.key);
                }
            }
            rowsAt[vertex].push_back(hit);
        }
    }

    // One earliest route per ordered pair suffices. All differences with it
    // span the differences between arbitrary active routes, including ties.
    void path(int u,int x,int v,int a,int b){
        Route& old=route.ref(p.key(u,v));
        if(!old.a){old={a,b};return;}
        if(!old.b)relation(u,v,x,-1,{a,b,old.a,0});
        else relation(u,v,x,edges[old.a].v,{a,b,old.a,old.b});
    }
    void insert(Edge e){
        int u=e.u,v=e.v,a=int(edges.size());
        Key key=p.key(u,v);
        edges.push_back({u,v,key});
        if(!weak.merge(u,v))filter.birth(a);
        exterior.link(u,v);
        if(build||compare){support(u,key);support(v,key);}
        Route& prev=route.ref(key);
        if(prev.a)relation(u,v,edges[prev.a].v,-1,{a,prev.a,prev.b,0});
        // Keep the first two-step witness if the direct edge was later.
        else prev={a,0};
        for(auto h:out[v]){
            if(h.other==u)relation(u,v,-1,-1,{a,h.id,0,0});
            else path(u,v,h.other,a,h.id);
        }
        for(auto h:in[u])if(h.other!=v)path(h.other,u,v,h.id,a);
        out[u].push_back({v,a});in[v].push_back({u,a});
        star[u].push_back({v,a});star[v].push_back({u,a});
    }
    int full_components(const Request& r){
        int k=0,roots[4];
        for(int j=0;j<r.k;++j){
            int u=weak.find(r.vertex[j]),i=0;
            while(i<k&&roots[i]!=u)++i;
            if(i==k)roots[k++]=u;
        }
        return k;
    }
    void record(const Request& r,int nc,Score s){
        QueryBase& ref=build->fixed[stage];ref.components=nc;ref.ans=s;
        if(nc>1)for(int i=0;i<r.k;++i)
            for(auto a:star[r.vertex[i]])if(!marked[a.other])
                ref.terminals.emplace_back(a.other,exterior.label[a.other]);
    }
    bool same_parts(int nc)const{
        const QueryBase& ref=p.fixed[stage];
        if(nc!=ref.components)return false;
        for(auto& item:ref.terminals)if(exterior.label[item.first]!=item.second)return false;
        return true;
    }
    Score solve(const Request& r,int components){
        here.clear();extra.clear();residual.clear();
        array<int,4> nExtra{};
        anchor.assign(components,{});
        for(int i=0;i<r.k;++i){
            for(auto a:star[r.vertex[i]]){
                if(!slot[a.id]){
                    here.push_back(a.id);slot[a.id]=int(here.size());
                }
                if(marked[a.other])continue;
                int& first=anchor[exterior.label[a.other]][i];
                if(!first)first=a.id;
                else {extra.push_back({i,first,a.id});++nExtra[i];}
            }
        }
        equal.reset(int(here.size())+1);
        for(int i=0;i<r.k;++i)for(auto& a:rowsAt[r.vertex[i]]){
            // The first two slots always touch this vertex. A row touching
            // multiple stars is evaluated once at its first marked vertex.
            int c=slot[a[2]],d=slot[a[3]];
            if(!(c|d)){equal.merge(slot[a[0]],slot[a[1]]);continue;}
            int skip=0;
            for(int e:a)if(e)skip=max(skip,max(marked[edges[e].u],marked[edges[e].v]));
            if(skip!=r.k-i)continue;
            residual.push_back({a[0],a[1],c?a[2]:a[3],c&&d?a[3]:0});
        }
        int dim=0;
        compress.assign(here.size()+1,-1);
        for(int eid:here){
            int& z=compress[equal.find(slot[eid])];
            if(z<0)z=dim++;
            slot[eid]=z;
        }
        int rankInc=r.k+components-full_components(r);
        Score value=dim<=64
          ?small.solve(dim,r.k,rankInc,slot,residual,extra,nExtra)
          :large.solve(dim,r.k,rankInc,slot,residual,extra,nExtra);
        for(int eid:here)slot[eid]=0;
        return value;
    }

    void run(vector<Edge> ed,const vector<double>& w,vector<Answer>& result){
        schedule(ed,w);
        for(stage=0;stage<p.count();++stage){
            auto& request=p.tasks[stage];
            if(!compare||stage<=last_change){
                for(int a=head[stage];a>=0;a=link[a])insert(ed[a]);
                if(compare)for(auto& c:p.needed[stage])
                    until[c.vertex]=max(until[c.vertex],p.birth(active,c.edge));
            }
            if(compare&&!changes[stage]){
                auto v=p.fixed[stage].ans;
                result[request.index]={v.q,v.loss,2};
                continue;
            }
            bool clean=compare;
            for(int j=0;j<request.k;++j){
                int v=request.vertex[j];marked[v]=request.k-j;
                if(until[v]>stage)clean=false;
            }
            int nc=exterior.components(request,star);
            if(clean)clean=same_parts(nc);
            Score s=clean?p.fixed[stage].ans:solve(request,nc);
            if(build)record(request,nc,s);
            result[request.index]={s.q,s.loss,int(clean)};
            for(int j=0;j<request.k;++j)marked[request.vertex[j]]=0;
        }
        if(build)build->base_birth=move(active);
    }
};

template<class T> static vector<T> data_copy(const char* bytes,Py_ssize_t len){
    check(len>=0&&size_t(len)%sizeof(T)==0&&size_t(len)/sizeof(T)<size_t(numeric_limits<int>::max()),
          "Invalid input array size");
    vector<T> v(size_t(len)/sizeof(T));
    if(len)memcpy(v.data(),bytes,size_t(len));
    return v;
}
constexpr const char* capsule="sscr.PointPlan";
static void release_plan(PyObject* obj){
    delete static_cast<Plan*>(PyCapsule_GetPointer(obj,capsule));
}
static PyObject* make_plan(PyObject*,PyObject* args){
    const char *g,*t,*e,*w;
    Py_ssize_t gl,tl,el,wl;
    int n,keep;
    if(!PyArg_ParseTuple(args,"iiy#y#y#y#",&n,&keep,&g,&gl,&t,&tl,&e,&el,&w,&wl))return nullptr;
    try{
        auto plan=make_unique<Plan>(n);
        plan->setup(data_copy<Team>(g,gl),data_copy<double>(t,tl));
        if(keep){
            vector<Answer> output(plan->count());
            auto ref=data_copy<Edge>(e,el);
            auto weights=data_copy<double>(w,wl);
            plan->arrange(ref,weights);
            Sweep engine(*plan,plan.get(),false);
            engine.run(move(ref),weights,output);
        }
        PyObject* handle=PyCapsule_New(plan.get(),capsule,release_plan);
        if(handle)plan.release();
        return handle;
    }catch(const bad_alloc&){return PyErr_NoMemory();}
    catch(const exception& x){PyErr_SetString(PyExc_ValueError,x.what());return nullptr;}
}
static PyObject* evaluate(PyObject*,PyObject* args){
    const char *e,*w;
    Py_ssize_t el,wl;
    PyObject* handle;
    int reuse;
    if(!PyArg_ParseTuple(args,"Oiy#y#",&handle,&reuse,&e,&el,&w,&wl))return nullptr;
    auto plan=static_cast<const Plan*>(PyCapsule_GetPointer(handle,capsule));
    if(!plan)return nullptr;
    try{
        vector<Answer> answers(plan->count());
        auto* saved=PyEval_SaveThread();
        try{
            Sweep engine(*plan,nullptr,reuse&&!plan->fixed.empty());
            engine.run(data_copy<Edge>(e,el),data_copy<double>(w,wl),answers);
        }catch(...){PyEval_RestoreThread(saved);throw;}
        PyEval_RestoreThread(saved);
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(answers.data()),
                                        Py_ssize_t(answers.size()*sizeof(Answer)));
    }catch(const bad_alloc&){return PyErr_NoMemory();}
    catch(const exception& x){PyErr_SetString(PyExc_ValueError,x.what());return nullptr;}
}
static PyMethodDef methods[]={
    {"prepare",make_plan,METH_VARARGS,"Prepare fixed queries and an optional reference."},
    {"scores",evaluate,METH_VARARGS,"Integer q, loss and reuse status for each fixed query."},
    {nullptr,nullptr,0,nullptr}
};
static PyModuleDef module={PyModuleDef_HEAD_INIT,"_point_core",nullptr,-1,methods};
static_assert(sizeof(Team)==16&&sizeof(Edge)==8&&sizeof(Answer)==12);
}
PyMODINIT_FUNC PyInit__point_core(void){return PyModule_Create(&module);}
