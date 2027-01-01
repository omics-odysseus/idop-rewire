// Higher order inherited H1 over F2. Enumerate local obstructions, then project
// cycles for marked teams. Both algorithms act on completed filtration levels.
#define PY_SSIZE_T_CLEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Python.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <climits>
#include <sstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace {
using namespace std;
static void require(bool ok) {
    if (!ok) throw invalid_argument("Invalid higher-order filtration data");
}
static int read_int(istream& in, int lo, int hi) {
    int x;
    in >> x;
    require(lo <= x && x <= hi);
    return x;
}
using U=uint64_t;
static int lead(U x) {
#ifdef _MSC_VER
    unsigned long k; _BitScanReverse64(&k,x); return int(k);
#else
    return 63-__builtin_clzll(x);
#endif
}
struct Big {
    vector<U> w;
    explicit operator bool()const{return !w.empty();}
    Big& operator^=(const Big &z) {
        if(w.size()<z.w.size()) w.resize(z.w.size());
        for(size_t i=0;i<z.w.size();i++) w[i]^=z.w[i];
        while(!w.empty()&&!w.back())w.pop_back();
        return *this;
    }
};
static int lead(const Big &x){return 64*int(x.w.size()-1)+lead(x.w.back());}
template<class X> X unit(int k);
template<> U unit<U>(int k){return U(1)<<k;}
template<> Big unit<Big>(int k){Big z; z.w.resize(1+k/64); z.w.back()=unit<U>(k%64);return z;}
template<class X> struct Basis {
    vector<X> row, tag;
    vector<int> used;
    void clear(int size,bool tracked=false) {
        for(int i:used) row[i]=X{};
        used.clear();
        if(int(row.size())<size) row.resize(size);
        if(tracked&&int(tag.size())<size) tag.resize(size);
    }
    bool add(X x) {
        while(x) {
            int k=lead(x);
            if(!row[k]){row[k]=move(x);used.push_back(k);return true;}
            x^=row[k];
        }
        return false;
    }
    X eliminate(X x) const {
        X rem{};
        while(x) {
            int k=lead(x);
            if(row[k]) x^=row[k];
            else {X a=unit<X>(k); rem^=a; x^=a;}
        }
        return rem;
    }
    X lift(X x,X y) {
        while(x) {
            int k=lead(x);
            if(!row[k]){row[k]=move(x);tag[k]=move(y);used.push_back(k);return X{};}
            x^=row[k];y^=tag[k];
        }
        return y;
    }
};
struct DSU {
    vector<int> p;
    void reset(int n){p.assign(n,-1);}
    int root(int i){
        while(p[i]>=0){if(p[p[i]]>=0)p[i]=p[p[i]];i=p[i];}
        return i;
    }
    bool join(int a,int b){
        a=root(a);b=root(b);if(a==b)return false;
        if(p[a]>p[b])swap(a,b);p[a]+=p[b];p[b]=a;return true;
    }
};
struct Edge{int u,v,t;};
struct Hit{int v,a,b; vector<int> cycles;};
struct Rel{int cnt;array<Hit,4> hits;};
struct Link{int activation,first,last;vector<int> rel;};
struct Filtration {
    int n,last;
    vector<int> dates;
    vector<Edge> edges;
    vector<Rel> rows;
    vector<vector<int>> nbr;
    vector<Link> links;
    vector<vector<int>> lookup;
    Link& at(int i,int j) { return links[lookup[i][j]]; }
    void connect(int i,int j) {
        if (lookup[i][j]) return;
        lookup[i][j]=int(links.size());links.push_back({last+1,last+1,0,{}});
        lookup[j][i]=int(links.size());links.push_back({last+1,last+1,0,{}});
    }
    void read(istream& in, int bound) {
        n=read_int(in,1,bound);
        int m=read_int(in,1,bound);
        int levels=read_int(in,1,m);
        last=read_int(in,1,levels);
        int d=read_int(in,0,m), h=read_int(in,0,bound);
        int contacts=read_int(in,0,bound);
        edges.resize(m);
        for(auto& e:edges) {
            e.u=read_int(in,0,n-1); e.v=read_int(in,0,n-1);
            e.t=read_int(in,1,levels);
        }
        dates.resize(h);
        for(auto& t:dates)t=read_int(in,1,last);
        nbr.resize(n);
        lookup.resize(n);
        for(auto& row:lookup)row.resize(n);
        links.push_back({last+1,last+1,0,{}});
        rows.resize(d);
        for(int r=0;r<d;r++) {
            Rel& row=rows[r];row.cnt=read_int(in,2,4);
            for(int j=0;j<row.cnt;j++){
                auto& x=row.hits[j];
                x.v=read_int(in,0,n-1);x.a=read_int(in,0,n-1);x.b=read_int(in,0,n-1);
                int b=read_int(in,0,h);
                x.cycles.resize(b);
                for(auto& k:x.cycles)k=read_int(in,0,h-1);
                for(int u=0;u<j;u++){
                    auto& y=row.hits[u];
                    require(x.v!=y.v);
                    if(x.cycles.empty()&&y.cycles.empty())continue;
                    connect(x.v,y.v);
                    at(x.v,y.v).rel.push_back(r);at(y.v,x.v).rel.push_back(r);
                }
            }
        }
        for(int e=0;e<contacts;e++) {
            int i=read_int(in,0,n-1),j=read_int(in,i+1,n-1);
            connect(i,j);
            auto &a=at(i,j),&b=at(j,i);
            require(a.activation>last);
            a.activation=b.activation=read_int(in,1,last);
            a.first=read_int(in,0,last+1); b.first=read_int(in,0,last+1);
            a.last=read_int(in,0,last); b.last=read_int(in,0,last);
            nbr[i].push_back(j);nbr[j].push_back(i);
        }
    }
};
struct HitGroup{int count;const Hit* inc[4];};
struct Marker{int a,b;};
struct Run{int lo,hi,q;};
template<class X> struct Local {
    vector<X> F,meet,work;
    vector<vector<X>> coords;
    vector<int> order,updates;
    vector<Marker> labels;
    Basis<X> base,part;
    vector<pair<int,int>> agenda;
    Basis<Big> colors;
    DSU dsu;
    int consumed,dim;
    Local(int nc,int k):F(nc),coords(k),order(k){iota(order.begin(),order.end(),0);}
    void rows(const Filtration& g,const vector<int>& idx,const vector<HitGroup>& hits){
        labels.clear();updates.clear();agenda.clear();
        for(auto &u:coords)u.clear();
        dim=0;
        for(const auto& group:hits){
            X root{};
            for(int j=group.count-1;j>=0;j--){
                auto& z=*group.inc[j];X x{};
                if(j){
                    x=unit<X>(dim++);root^=x;labels.push_back({z.a,z.b});
                }else x=root;
                coords[idx[z.v]].push_back(x);
                for(int c:z.cycles) {
                    if(!F[c])updates.push_back(c);
                    F[c]^=x;
                }
            }
        }
        // Each coordinate functional at a fixed vertex uses a different relation block.
        for(int f:updates)agenda.emplace_back(g.dates[f],f);
        sort(agenda.begin(),agenda.end());
        sort(order.begin(),order.end(),[&](int i,int j){return coords[i].size()<coords[j].size();});
        base.clear(dim);consumed=-1;
    }
    void intersection() {
        meet.clear();
        for(int g:order){
            part.clear(dim,true);
            for(const X& f:coords[g])part.add(base.eliminate(f));
            if(part.used.empty()){meet.clear();return;}
            if(g==order.front()){
                for(int i:part.used)meet.push_back(part.row[i]);
                continue;
            }
            for(int i:part.used)part.tag[i]=X{};
            work.clear();
            for(const X& x:meet){
                X z=part.lift(x,x);
                if(z)work.push_back(move(z));
            }
            meet.swap(work);if(meet.empty())return;
        }
    }
    // Evaluate a dual obstruction on potentials constant on each exterior component.
    // Potentials at marked vertices vanish, since a whole star itself evaluates to zero.
    int corrected(const Filtration& g,const vector<int>& idx) {
        colors.clear(g.n);
        for(X z:meet) {
            Big y;
            while(z){
                int i=lead(z);z^=unit<X>(i);
                auto a=labels[i];
                if(idx[a.a]<0)y^=unit<Big>(dsu.root(a.a));
                if(idx[a.b]<0)y^=unit<Big>(dsu.root(a.b));
            }
            colors.add(move(y));
        }
        return int(meet.size()-colors.used.size());
    }
    static void append(vector<Run>& runs,int t,int end,int q){
        if(!q || end<t)return;
        if(!runs.empty() && runs.back().hi+1==t && runs.back().q==q)runs.back().hi=end;
        else runs.push_back({t,end,q});
    }
    void sweep(const Filtration& g,const vector<int>& idx,int lo,int hi,vector<Run>& runs){
        if(meet.empty()||hi<lo)return;

        if(consumed<0){dsu.reset(g.n);consumed=0;}
        auto link=[&](const Edge& e){return idx[e.u]<0 && idx[e.v]<0 && dsu.join(e.u,e.v);};
        int m=int(g.edges.size());
        while(consumed<m&&g.edges[consumed].t<=lo)link(g.edges[consumed++]);
        int value=corrected(g,idx), start=lo;

        while(consumed<m && value<int(meet.size()) && g.edges[consumed].t<=hi){
            int t=g.edges[consumed].t;
            bool changed=false;
            do {changed|=link(g.edges[consumed++]);} while(consumed<m&&g.edges[consumed].t==t);
            if(!changed)continue;
            int q=corrected(g,idx);
            if(q!=value){append(runs,start,t-1,value);start=t;value=q;}
        }
        append(runs,start,hi,value);
    }
    void scan(const Filtration& g,const vector<int>& idx,const vector<HitGroup>& hit,int lo,int hi,vector<Run>& runs){
        rows(g,idx,hit);
        int start=-1;
        for(size_t p=0;p<agenda.size();){
            int date=max(lo,agenda[p].first);
            if(date>hi)break;
            bool changed=false;
            do {changed|=base.add(F[agenda[p++].second]);} while(p<agenda.size()&&agenda[p].first<=date);
            if(!changed)continue;
            if(start>=0)sweep(g,idx,start,date-1,runs);
            start=-1;
            if(int(base.used.size())==dim)break;

            intersection();
            if(!meet.empty())start=max(date,lo);
        }
        if(start>=0)sweep(g,idx,start,hi,runs);
        for(int f:updates) F[f]=X{};
    }
};


struct Enumerator {
    Filtration& g;
    int k;
    vector<int> T,idx,locked;
    vector<U> seen;
    vector<HitGroup> hit;
    vector<Run> runs;
    Local<U> narrow;
    Local<Big> wide;
    U stamp=0;
    ostream& out;
    Enumerator(Filtration& graph,int order,ostream& stream):g(graph),k(order),idx(g.n,-1),locked(g.n,0),
        seen(g.rows.size(),0),narrow(int(g.dates.size()),k),wide(int(g.dates.size()),k),out(stream) {}
    void candidate() {
        int lo=1,hi=g.last;
        for(int u:T){
            int first=g.last+1, second=g.last+1, leaf=g.last+1, end=0;
            for(int v:T)if(u!=v){
                auto& l=g.at(u,v);
                if(l.activation<first){second=first;first=l.activation;}
                else second=min(second,l.activation);
                leaf=min(leaf,l.first);end=max(end,l.last);
            }
            // Before its second contact, a vertex must be able to obstruct a pair move.
            lo=max(lo,min(second,leaf));
            if(second>g.last)hi=min(hi,end);
            if(lo>hi)return;
        }
        ++stamp;
        int m=0;
        hit.clear();
        for(int i=0;i<k;i++)for(int j=0;j<i;j++){
            for(int r:g.at(T[i],T[j]).rel){
                if(seen[r]==stamp)continue;
                seen[r]=stamp;
                auto& row=g.rows[r];
                HitGroup h{};
                for(int z=0;z<row.cnt;z++){
                    auto& p=row.hits[z];
                    if(idx[p.v]>=0)h.inc[h.count++]=&p;
                }
                hit.push_back(h);m+=h.count-1;
            }
        }
        runs.clear();
        if(m<=64)narrow.scan(g,idx,hit,lo,hi,runs);
        else {wide.scan(g,idx,hit,lo,hi,runs);}
        if(!runs.empty()){
            vector<int> sorted=T;
            sort(sorted.begin(),sorted.end());
            for(int v:sorted)out<<v<<' ';
            out<<'\n';
        }
    }
    // Extend a connected set, excluding all frontier vertices skipped at a previous step.
    void grow(int start,const vector<int>& frontier){
        for(size_t a=0;a<frontier.size();a++){
            int v=frontier[a];idx[v]=int(T.size());T.push_back(v);
            if(int(T.size())==k)candidate();
            else{
                vector<int> next(frontier.begin()+a+1,frontier.end());
                auto old=next.size();
                for(int u:g.nbr[v])if(u>start&&!locked[u]){
                    next.push_back(u);locked[u]=1;
                }
                grow(start,next);
                for(size_t b=old;b<next.size();b++)locked[next[b]]=0;
            }
            T.pop_back();idx[v]=-1;
        }
    }
    void run(){
        for(int v=0;v<=g.n-k;v++){
            vector<int> frontier;
            for(int u:g.nbr[v])if(u>v){frontier.push_back(u);locked[u]=1;}
            T.push_back(v);idx[v]=0;
            grow(v,frontier);
            for(int u:frontier)locked[u]=0;
            T.pop_back();idx[v]=-1;
        }
    }
};

// Quotient by cycles avoiding T and by the projections of the old boundaries.
// Each restored vertex contributes one subspace. The stacked map imposes
// equal images; two-vertex intersections use ordinary dimension subtraction.
namespace projection {
struct Space {
    int depth=0,words=0;
    vector<U> a,x;
    vector<int> stamps;
    int serial=0;
    void reset(int d){
        words=(d+63)/64;
        size_t nm=size_t(d)*words;
        if(a.size()<nm)a.resize(nm);
        if(stamps.size()<size_t(d))stamps.resize(d);
        depth=0;serial++;x.resize(words);
    }
    void add(const int *cols,int len) {
        if(!len)return;
        fill(x.begin(),x.end(),0);
        for(int j=0;j<len;j++) x[cols[j]>>6]^=U(1)<<(cols[j]&63);
        for(int b=words-1;b>=0;b--){
            while(x[b]){
                int p=64*b+lead(x[b]);
                U* row=a.data()+size_t(p)*words;
                if(stamps[p]!=serial){
                    stamps[p]=serial;depth++;
                    copy_n(x.data(),b+1,row);
                    return;
                }
                for(int j=0;j<=b;j++)x[j]^=row[j];
            }
        }
    }
};
struct Edge {int i,j;};
struct Relation { int m;int e[4]; };
struct State {
    int q=0,loss=0;
    array<int,6> h{};
    bool operator==(const State& b) const{return q==b.q&&loss==b.loss&&h==b.h;}
};
struct Direct {
    int n,m,nt,k,mask,L,outside_cycles;
    vector<int> cycles;
    vector<vector<int>> edges_at;
    vector<vector<Relation>> rel_at;
    vector<Edge> E;
    vector<int> pos,group,slot,parent;
    vector<array<int,4>> anchor;
    Space b[16],stack;
    ostream& out;
    explicit Direct(ostream& dst):out(dst){}
    int root(int i){
        while(parent[i]>=0){if(parent[parent[i]]>=0)parent[i]=parent[parent[i]];i=parent[i];}
        return i;
    }
    void extra(int i,int x,int y){
        int v[6]={x,y};
        for(int z=1;z<=mask;z++)if(z&(1<<i))b[z].add(v,2);
        if(i==0){
            for(int z=1;z<k-1;z++){v[2*z]=x+z*L;v[2*z+1]=y+z*L;}
            stack.add(v,2*(k-1));
        }else{
            v[0]+=(i-1)*L;v[1]+=(i-1)*L;
            stack.add(v,2);
        }
    }
    bool insert_arc(int e) {
        int u=E[e].i,v=E[e].j,i=pos[u],j=pos[v];
        if(i>=0 && j>=0)return false;
        if(i>=0 || j>=0){
            if(i<0){swap(i,j);swap(u,v);}
            int &r=anchor[root(v)][i];
            if(r==-1){r=slot[e];return false;}
            extra(i,r,slot[e]);return true;
        }
        u=root(u);v=root(v);
        if(u==v){outside_cycles++;return false;}
        if(parent[u]>parent[v])swap(u,v);
        parent[u]+=parent[v];parent[v]=u;
        bool changed=false;
        for(int a=0;a<k;a++){
            int &x=anchor[u][a],y=anchor[v][a];
            if(x==-1)x=y;
            else if(y>=0){extra(a,x,y);changed=true;}
        }
        return changed;
    }
    bool insert_boundary(const Relation& z){
        int v[4],l=0;
        for(int a=0;a<z.m;a++){
            int x=slot[z.e[a]];if(x>=0)v[l++]=x;
        }
        if(!l)return false;
        int before=b[0].depth;
        b[0].add(v,l);
        if(b[0].depth==before)return false;
        for(int a=1;a<=mask;a++)b[a].add(v,l);
        for(int a=0;a<k-1;a++){
            stack.add(v,l);
            for(int i=0;i<l;i++)v[i]+=L;
        }
        return true;
    }
    State value(int t){
        State a;
        int dim=-stack.depth-b[0].depth;
        for(int i=0;i<k;i++)dim+=b[1<<i].depth;
        if(dim<0)throw runtime_error("negative image defect");
        a.q=dim;
        a.loss=cycles[t]-outside_cycles-b[0].depth;
        if(a.loss<a.q)throw runtime_error("invalid dimension");
        int col=0;
        for(int i=0;i<k;i++) for(int j=i+1;j<k;j++) {
            int x=1<<i,y=1<<j;
            int q=b[x].depth+b[y].depth-b[x|y].depth-b[0].depth;
            if(q<dim)throw runtime_error("Invalid conditional dimension");
            a.h[col++]=q;
        }
        return a;
    }
    void emit(const State &a,int t,int end){
        if(end<t || *max_element(a.h.begin(),a.h.end())==0)return;
        for(int i:group)out<<i<<' ';
        out<<t<<' '<<end<<' '<<a.q<<' '<<a.loss;
        for(int j=0;j<k*(k-1)/2;j++)out<<' '<<a.h[j];
        out<<'\n';
    }
    void perform(){
        for(int j=0;j<k;j++)pos[group[j]]=j;
        L=0;
        for(int e=0;e<m;e++)slot[e]=(pos[E[e].i]>=0||pos[E[e].j]>=0)?L++:-1;
        for(int z=0;z<=mask;z++)b[z].reset(L);
        stack.reset(L*(k-1));
        parent.assign(n,-1);anchor.assign(n,{-1,-1,-1,-1});
        State old;
        outside_cycles=0;
        int t0=1;
        for(int t=1;t<=nt;t++){
            bool update=false;
            for(int e:edges_at[t])update|=insert_arc(e);
            for(const auto& rel:rel_at[t])update|=insert_boundary(rel);
            if(!update && old.loss==cycles[t]-outside_cycles-b[0].depth)continue;
            State a=value(t);
            if(!(a==old)){emit(old,t0,t-1);old=a;t0=t;}
        }
        emit(old,t0,nt);
        for(int i:group)pos[i]=-1;
    }
    void run(istream& in, int order, int bound) {
        k=order;
        n=read_int(in,1,bound);m=read_int(in,1,bound);nt=read_int(in,1,m);
        int r=read_int(in,0,m),count=read_int(in,0,bound);
        mask=(1<<k)-1;pos.assign(n,-1);slot.resize(m);
        E.resize(m);edges_at.resize(nt+1);rel_at.resize(nt+1);
        for(int i=0;i<m;i++) {
            E[i].i=read_int(in,0,n-1); E[i].j=read_int(in,0,n-1);
            int t=read_int(in,1,nt);edges_at[t].push_back(i);
        }
        for(int i=0;i<r;i++) {
            Relation z{};
            int t=read_int(in,1,nt);
            z.m=read_int(in,2,4);
            for(int j=0;j<z.m;j++)z.e[j]=read_int(in,0,m-1);
            rel_at[t].push_back(z);
        }
        cycles.assign(nt+1,0);parent.assign(n,-1);
        for(int t=1;t<=nt;t++){
            cycles[t]=cycles[t-1];
            for(int e:edges_at[t]){
                int i=root(E[e].i),j=root(E[e].j);
                if(i==j)cycles[t]++;else parent[i]=j;
            }
        }
        group.resize(k);
        for(int j=0;j<count;j++){
            int last=-1;
            for(int &i:group){i=read_int(in,last+1,n-1);last=i;}
            perform();
        }
    }
};
}

static PyObject* dispatch(PyObject* args, bool scan) {
    int order;
    const char* bytes;
    Py_ssize_t length;
    if (!PyArg_ParseTuple(args, "iy#", &order, &bytes, &length)) return nullptr;
    if ((order!=3 && order!=4) || length>INT_MAX/4) {
        PyErr_SetString(PyExc_ValueError, "Expected order 3 or 4 and a packed graph");
        return nullptr;
    }
    try {
        istringstream in(string(bytes, size_t(length)));
        in.exceptions(ios::failbit|ios::badbit);
        ostringstream out;
        PyThreadState* saved=PyEval_SaveThread();
        try {
            if (scan) {
                Filtration g;
                g.read(in,int(length));
                Enumerator(g,order,out).run();
            } else {
                projection::Direct(out).run(in,order,int(length));
            }
        } catch (...) {
            PyEval_RestoreThread(saved);
            throw;
        }
        PyEval_RestoreThread(saved);
        string s=out.str();
        return PyBytes_FromStringAndSize(s.data(),Py_ssize_t(s.size()));
    } catch (const bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const exception& e) {
        PyErr_SetString(PyExc_ValueError,e.what());
        return nullptr;
    }
}
static PyObject* discover(PyObject*,PyObject* args){return dispatch(args,true);}
static PyObject* assess(PyObject*,PyObject* args){return dispatch(args,false);}
static PyMethodDef methods[]={
    {"discover",discover,METH_VARARGS,"Teams with nonzero joint dimension at one or more levels."},
    {"assess",assess,METH_VARARGS,"Full and conditional dimensions for selected teams."},
    {nullptr,nullptr,0,nullptr}
};
static PyModuleDef module={PyModuleDef_HEAD_INIT,"_higher",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__higher(void){return PyModule_Create(&module);}
