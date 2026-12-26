// Shared-support cycle reduction for regular directed path H1 over F2.
#define PY_SSIZE_T_CLEAN
#define NOMINMAX
#include <Python.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <climits>
#include <stdexcept>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

using namespace std;
using U = uint64_t;
inline U one(int k) { return U(1) << k; }
inline int lead(U x) {
#ifdef _MSC_VER
    unsigned long i;
    _BitScanReverse64(&i,x);
    return static_cast<int>(i);
#else
    return 63 - __builtin_clzll(x);
#endif
}
inline int low(U x) {
#ifdef _MSC_VER
    unsigned long i;
    _BitScanForward64(&i,x);
    return static_cast<int>(i);
#else
    return __builtin_ctzll(x);
#endif
}

struct DSU{
    vector<int> a;
    void reset(int n){a.assign(n,-1);}
    int root(int v){
        int p=v;
        while(a[p]>=0)p=a[p];
        while(v!=p){int t=a[v];a[v]=p;v=t;}
        return p;
    }
    bool link(int i,int j){
        int u=root(i),v=root(j);if(u==v)return false;
        if(a[u]>a[v])swap(u,v);
        a[u]+=a[v];a[v]=u;return true;
    }
};
struct Edge {int u,v,t;};
struct Rel {int last,len;array<int,4> arc;};
struct Hit {int r,x,y,inc;};
struct Node {
    vector<int> endpoint;
    vector<Hit> event;
    int degree()const{return int(endpoint.size());}
};
struct Graph {
    int n,m,levels;
    vector<Edge> e;
    vector<int> stop;

    Graph(int vertices, const char* data, Py_ssize_t bytes) : n(vertices) {
        static_assert(sizeof(Edge)==12 && sizeof(int)==4);
        if(n<2 || n>INT_MAX/2 || bytes%12 || bytes/12>=INT_MAX)
            throw invalid_argument("Invalid graph dimensions.");
        m=int(bytes/12);
        e.resize(m);
        if (bytes) memcpy(e.data(),data,bytes);
        levels=m ? e.back().t : 0;
        if(levels<0 || levels>m)
            throw invalid_argument("Invalid filtration levels.");
        ++levels;
        stop.assign(levels,0);
        vector<vector<int>> targets(n);
        for(int k=0;k<m;++k) {
            const auto& a=e[k];
            if(a.t<1 || a.t>=levels ||
               a.u<0 || a.u>=n || a.v<0 || a.v>=n || a.u==a.v || (k && e[k-1].t>a.t))
                throw invalid_argument("Invalid edge or decreasing entry level.");
            targets[a.u].push_back(a.v);
            stop[a.t]=k+1;
        }
        for(auto& v:targets){
            sort(v.begin(),v.end());
            if(adjacent_find(v.begin(),v.end())!=v.end())
                throw invalid_argument("Duplicate directed edge.");
        }
        for(int t=1;t<levels;++t)stop[t]=max(stop[t],stop[t-1]);
    }
};
struct Output {
    vector<int> row;
    vector<array<int,5>> runs;
    explicit Output(int levels):row(levels){}
    void write(int i,int j) {
        for(int t=1;t<int(row.size());){
            if(row[t]==0){++t;continue;}
            const int f=t++;
            while(t<int(row.size()) && row[t]==row[f])++t;
            runs.push_back({i,j,f,t,row[f]});
        }
    }
};

// For each ordered endpoint pair, take the earliest one- or two-step path.
// Any other route yields one independent-generator candidate at its own entry.
// No n by n adjacency matrix or m by m boundary reduction is needed.
struct Events {
    vector<Rel> rel;
    vector<Node> node;
    struct Path {int x,y;int last()const{return max(x,y);}};
    explicit Events(const Graph& g):node(g.n){
        vector<vector<int>> out(g.n);
        vector<array<int,2>> slot(g.m);
        for(int k=0;k<g.m;++k){
            auto [u,v,t]=g.e[k]; out[u].push_back(k);
            slot[k]={node[u].degree(),node[v].degree()};
            node[u].endpoint.push_back(v);
            node[v].endpoint.push_back(u+g.n);
        }
        vector<vector<Path>> paths(g.n);
        vector<int> targets;
        auto enqueue=[&](int w,int f,int s){
            if(paths[w].empty())targets.push_back(w);
            paths[w].push_back({f,s});
        };
        for(int u=0;u<g.n;u++){
            for(int a:out[u]){
                int v=g.e[a].v;enqueue(v,a,-1);
                for(int b:out[v]){
                    int w=g.e[b].v;
                    if(u==w){if(a<b)rel.push_back({b,2,{a,b}});}
                    else enqueue(w,a,b);
                }
            }
            for(int w:targets){
                auto& ps=paths[w];
                swap(ps[0],*min_element(ps.begin(),ps.end(),[](Path a,Path b){return a.last()<b.last();}));
                for(size_t j=1;j<ps.size();++j){
                    auto a=ps[0],b=ps[j];
                    int k=b.last();
                    if(a.y<0)rel.push_back({k,3,{a.x,b.x,b.y}});
                    else if(b.y<0)rel.push_back({k,3,{a.x,a.y,b.x}});
                    else rel.push_back({k,4,{a.x,a.y,b.x,b.y}});
                }
                ps.clear();
            }
            targets.clear();
        }
        sort(rel.begin(),rel.end(),[](const Rel& a,const Rel& b){return a.last<b.last;});
        vector<int> first(g.n,-1);
        for(int r=0;r<int(rel.size());++r){
            auto visit=[&](int u,int z){
                if(first[u]<0)first[u]=z;
                else{node[u].event.push_back({r,first[u],z,0});first[u]=-1;}
            };
            for(int k=0;k<rel[r].len;++k){
                int a=rel[r].arc[k];
                visit(g.e[a].u,slot[a][0]);visit(g.e[a].v,slot[a][1]);
            }
        }
        {
            DSU s;
            for(auto& v:node){
                s.reset(v.degree());
                for(auto& a:v.event)a.inc=s.link(a.x,a.y);
            }
        }
    }
};

namespace sscr {
struct PairCol {int a,b,x,y,t;};
struct Cycle {U mask;int t,next;};
struct Corner {int node,next,end;};
struct Arc {int to,next,id;};

// An occurrence = one projected boundary at one vertex. In the local
// multigraph the incident arc slots are vertices and occurrences are edges.
struct Index {
    vector<Corner> corner;
    vector<int> terms,begin;
    vector<Cycle> eq;
    int first(int a)const{return a?corner[a-1].end:0;}
    Index(const Graph& g,const Events& b):begin(g.n){
        vector<int> last(b.rel.size(),-1);
        int total=0,rows=0;
        for(auto& v:b.node){
            total+=int(v.event.size());
            for(auto a:v.event)rows+=!a.inc;
        }
        corner.reserve(total);terms.reserve(3*rows);eq.reserve(rows);
        vector<int> adj,parent,up,depth,order;
        vector<Arc> edges;
        auto push=[&](int x,int y,int a){
            edges.push_back({y,adj[x],a});adj[x]=int(edges.size())-1;
        };
        // Occurrences of r form a linked list, in increasing node order.
        for(int v=g.n-1;v>=0;--v){
            const Node& node=b.node[v];
            int k=begin[v]=int(corner.size());
            if(node.event.empty())continue;
            const int d=node.degree();
            adj.assign(d,-1);edges.clear();int non=0;
            for(auto a:node.event){
                corner.push_back({v,last[a.r],0});last[a.r]=k;
                if(a.inc){push(a.x,a.y,k);push(a.y,a.x,k);}else ++non;
                ++k;
            }
            if(non==0){
                for(int h=begin[v];h<k;++h)corner[h].end=int(terms.size());
                continue;
            }
            parent.assign(d,-1);up.resize(d);depth.resize(d);
            for(int s=0;s<d;++s)if(parent[s]<0&&adj[s]>=0){
                order.clear();order.push_back(s);parent[s]=s;depth[s]=0;
                for(int u=0;u<int(order.size());++u){
                    int x=order[u];
                    for(int e=adj[x];e>=0;e=edges[e].next){
                        int y=edges[e].to;
                        if(y==parent[x])continue;
                        parent[y]=x;up[y]=edges[e].id;depth[y]=depth[x]+1;
                        order.push_back(y);
                    }
                }
            }
            // Walk once to count, once to fill the transposed sparse index.
            // The tree path of a skipped edge uses only previous forest edges.
            auto paths=[&](auto emit){
                int a=begin[v],id=int(eq.size());
                for(auto z:node.event){
                    if(!z.inc){
                        emit(a,id);
                        int x=z.x,y=z.y;
                        while(x!=y){
                            if(depth[x]<depth[y])swap(x,y);
                            emit(up[x],id);x=parent[x];
                        }
                        ++id;
                    }
                    ++a;
                }
            };
            paths([&](int a,int){++corner[a].end;});
            int p=int(terms.size());
            for(int a=begin[v];a<k;++a){int cnt=corner[a].end;corner[a].end=p;p+=cnt;}
            terms.resize(p);
            paths([&](int a,int id){terms[corner[a].end++]=id;});
            for(auto a:node.event)if(!a.inc)eq.push_back({0,g.e[b.rel[a.r].last].t,-1});
        }
    }
};

// The original weak Kruskal forest connects the external colors of
// all active links by this threshold. If that path avoids i,j it also
// certifies connectivity after deletion. Otherwise use the exact DSUs.
struct Certificate {
    vector<int> in,end,parent;
    explicit Certificate(const Graph& g):in(g.n,-1),end(g.n),parent(g.n,-1){
        DSU s;s.reset(g.n);
        vector<int> adj(g.n,-1),todo;
        vector<Arc> edges;
        auto put=[&](int a,int b){
            edges.push_back({b,adj[a],0});adj[a]=int(edges.size())-1;
        };
        for(auto z:g.e)if(s.link(z.u,z.v)){put(z.u,z.v);put(z.v,z.u);}
        int tick=0;
        for(int root=0;root<g.n;++root)if(in[root]<0){
            todo.push_back(root);
            while(!todo.empty()){
                int x=todo.back();todo.pop_back();
                if(x<0){end[~x]=tick;continue;}
                in[x]=tick++;todo.push_back(~x);
                for(int a=adj[x];a>=0;a=edges[a].next){
                    int y=edges[a].to;
                    if(y!=parent[x]){parent[y]=x;todo.push_back(y);}
                }
            }
        }
    }
    bool below(int u,int a)const{return in[a]<=in[u]&&in[u]<end[a];}
    bool avoids(int u,int v,int a)const{
        if(!below(u,a))return !below(v,a);
        if(!below(v,a))return false;
        while(parent[u]!=a)u=parent[u];
        return below(v,u);
    }
    bool safe(int x,int y,int i,int j)const{
        return x==y||(avoids(x,y,i)&&avoids(x,y,j));
    }
};

// For more than 64 joint events keep sparse row contents until the
// constraint enters, then reduce in a contiguous multiword pivot pool.
struct Large {
    struct Cell {int bit,prev;};
    vector<Cell> list;
    vector<int> piv;
    vector<U> storage,buf;
    int rank=0,words=0;
    void reset(int n){
        words=(n+63)/64;rank=0;piv.assign(n,-1);list.clear();storage.clear();buf.resize(words);
    }
    void append(U& id,int x){list.push_back({x,int(id)-1});id=list.size();}
    void add(U id){
        fill(buf.begin(),buf.end(),0);
        int w=0;
        for(int k=int(id)-1;k>=0;k=list[k].prev){
            int x=list[k].bit;buf[x>>6]|=one(x&63);w=max(w,x>>6);
        }
        for(;w>=0;--w)while(buf[w]){
            int h=w*64+lead(buf[w]);
            int r=piv[h];
            if(r<0){
                piv[h]=int(storage.size());++rank;
                storage.insert(storage.end(),buf.begin(),buf.begin()+w+1);
                return;
            }
            for(int k=0;k<=w;++k)buf[k]^=storage[r+k];
        }
    }
};
struct Small {
    U piv[64];
    int rank=0;
    void reset(int n){rank=0;fill(piv,piv+n,U(0));}
    void append(U& x,int bit){x|=one(bit);}
    void add(U x){
        while(x){
            int p=lead(x);
            if(!piv[p]){piv[p]=x;++rank;return;}
            x^=piv[p];
        }
    }
};

struct Solver {
    const Graph& g;
    Index& c;
    Certificate tree;
    DSU weak,aug;
    vector<int> start;
    Small wordBasis;
    Large large;
    Solver(const Graph& graph,Index& idx):g(graph),c(idx),tree(g),start(g.levels,-1){}
    int direct(int x)const{return x>=g.n?1<<(x-g.n):0;}
    int dc(const PairCol& x)const{return direct(x.x)^direct(x.y);}

    // A single shared coordinate is free until the first constraint.
    bool singleton(int i,int j,PairCol z,int* row){
        if(dc(z))return false;
        int end=g.levels;
        for(int a:{z.a,z.b}){
            int p=c.first(a);
            if(p<c.corner[a].end)end=min(end,c.eq[c.terms[p]].t);
        }
        if(end<=z.t)return false;
        int from=z.t;
        if(!tree.safe(z.x,z.y,i,j)){
            weak.reset(g.n);from=end;
            for(int k=0;k<g.stop[end-1];++k){
                auto [x,y,t]=g.e[k];
                if(x!=i&&y!=i&&x!=j&&y!=j&&weak.link(x,y)
                   &&weak.root(z.x)==weak.root(z.y)){
                    from=max(t,z.t);break;
                }
            }
            if(from>=end)return false;
        }
        fill(row+1,row+from,0);fill(row+from,row+end,1);fill(row+end,row+g.levels,0);
        return true;
    }

    template<class BasisType>
    bool many(int i,int j,const vector<PairCol>& cols,int* row,BasisType& basis){
        int s=int(cols.size());
        if(s==2&&dc(cols[0])&&dc(cols[1])&&dc(cols[0])!=dc(cols[1]))return false;
        basis.reset(s);
        for(int k=0;k<s;++k){
            for(int a:{cols[k].a,cols[k].b}){
                for(int p=c.first(a);p<c.corner[a].end;++p){
                    int id=c.terms[p];
                    auto& h=c.eq[id];
                    if(!h.mask){h.next=start[h.t];start[h.t]=id;}
                    basis.append(h.mask,k);
                }
            }
        }
        int done=0,pos=0,corr=0,total=0,dr=0,first=0,anchor=-1;
        bool live=false,any=false,ok=true;
        fill(row+1,row+cols.front().t,0);
        for(int t=cols.front().t;t<g.levels;++t){
            while(total<s&&cols[total].t<=t){
                auto e=cols[total++];
                int col=dc(e);
                if(col&&dr<2){
                    if(!first){first=col;dr=1;}
                    else if(col!=first)dr=2;
                }
                if(ok)for(int x:{e.x,e.y})if(x<g.n){
                    if(anchor<0)anchor=x;
                    else if(!tree.safe(anchor,x,i,j)){ok=false;break;}
                }
            }
            for(int id=start[t];id>=0;){
                auto& z=c.eq[id];basis.add(z.mask);z.mask=0;id=z.next;
            }
            start[t]=-1;
            int upper=total-basis.rank;
            if(upper==dr){row[t]=0;continue;}
            if(ok){
                row[t]=upper-dr;any=true;
                continue;
            }
            if(!live){live=true;weak.reset(g.n+2);aug.reset(g.n+2);}
            for(;done<total;++done)corr+=aug.link(cols[done].x,cols[done].y);
            while(pos<g.stop[t]&&corr>dr){
                auto [u,v,w]=g.e[pos++];
                if(u!=i&&u!=j&&v!=i&&v!=j&&weak.link(u,v))corr-=!aug.link(u,v);
            }
            row[t]=upper-corr;
            any|=row[t]!=0;
        }
        return any;
    }
    bool evaluate(int i,int j,const vector<PairCol>& s,int* row){
        if(s.size()==1)return singleton(i,j,s[0],row);
        if(s.size()<=64)return many(i,j,s,row,wordBasis);
        return many(i,j,s,row,large);
    }
};

void solve(const Graph& g,Output& out){
    Events b(g);
    Index c(g,b);
    Solver solver(g,c);
    vector<vector<PairCol>> buckets(g.n);
    vector<U> mark((g.n+63)/64);
    for(int i=0;i<g.n;++i){
        const Node& a=b.node[i];
        int id=c.begin[i];
        for(auto z:a.event){
            for(int y=c.corner[id].next;y!=-1;y=c.corner[y].next){
                int j=c.corner[y].node;
                auto color=[&](int s){
                    int v=a.endpoint[s];return v%g.n==j?g.n+v/g.n:v%g.n;
                };
                mark[j>>6]|=one(j&63);
                buckets[j].push_back({id,y,color(z.x),color(z.y),g.e[b.rel[z.r].last].t});
            }
            ++id;
        }
        for(int block=i/64;block<int(mark.size());++block){
            U bits=mark[block];mark[block]=0;
            while(bits){
                int h=low(bits);bits&=bits-1;
                int j=64*block+h;
                auto& s=buckets[j];
                if(solver.evaluate(i,j,s,out.row.data()))out.write(i,j);
                s.clear();
            }
        }
    }
}
}

static PyObject* joint(PyObject*,PyObject* args) {
    int n;
    const char* data;
    Py_ssize_t len;
    if (!PyArg_ParseTuple(args,"iy#",&n,&data,&len))return nullptr;
    try {
        Graph g(n,data,len);
        Output out(g.levels);
        sscr::solve(g,out);
        static_assert(sizeof(array<int,5>)==20);
        return PyBytes_FromStringAndSize(out.runs.empty() ? "" :
            reinterpret_cast<const char*>(out.runs.data()),Py_ssize_t(out.runs.size())*20);
    } catch(const bad_alloc&) {
        return PyErr_NoMemory();
    } catch(const invalid_argument& e) {
        PyErr_SetString(PyExc_ValueError,e.what());
        return nullptr;
    } catch(const exception& e) {
        PyErr_SetString(PyExc_RuntimeError,e.what());
        return nullptr;
    }
}

static PyMethodDef methods[] = {
    {"joint",joint,METH_VARARGS,"Compute runs of joint loss on a ranked edge list."},
    {nullptr,nullptr,0,nullptr}
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT,"_sscr",nullptr,-1,methods};
PyMODINIT_FUNC PyInit__sscr(void) { return PyModule_Create(&module); }
