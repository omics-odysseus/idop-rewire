// Terminal regular path boundary over F2.
#define PY_SSIZE_T_CLEAN
#define NOMINMAX
#include <Python.h>
#include <cstring>
#include <new>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#ifdef _MSC_VER
#include <intrin.h>
static int highest(uint64_t w) {
    unsigned long k;
    _BitScanReverse64(&k,w);
    return int(k);
}
#else
static int highest(uint64_t w) { return 63-__builtin_clzll(w); }
#endif

using std::vector;
struct Event { int pivot, step, start, end; };
struct Slice { int start=-1, end=0; };

// Only for testing membership. Neither the pivot order nor the representative
// is computed in the quotient. A sentinel denotes the zero vector.
struct Relations {
    vector<int> parent, size;
    int zero;
    explicit Relations(int count):parent(count+1),size(count+1,1),zero(count) {
        std::iota(parent.begin(),parent.end(),0);
    }
    int root(int v) {
        if (v<0) v=zero;
        while (parent[v]!=v) {
            parent[v]=parent[parent[v]];
            v=parent[v];
        }
        return v;
    }
    void join(int a,int b) {
        if (a==b) return;
        if (size[a]<size[b]) std::swap(a,b);
        parent[b]=a;
        size[a]+=size[b];
    }
    bool cancels(int a,int b,int c,int d) {
        a=root(a); b=root(b); c=root(c); d=root(d);
        return (a==b && c==d) || (a==c && b==d) || (a==d && b==c);
    }
    void learn(int lead,const int* first,int n) {
        // Very long relations are left to ordinary reduction.
        if (n>15) return;
        int ids[16], len=0, z=root(zero);
        auto toggle=[&](int i) {
            int a=root(i);
            if (a==z) return;
            for (int j=0;j<len;++j) {
                if (ids[j]==a) { ids[j]=ids[--len]; return; }
            }
            ids[len++]=a;
        };
        toggle(lead);
        for (int k=0;k<n;++k) toggle(first[k]);
        if (len==1) join(ids[0],z);
        if (len==2) join(ids[0],ids[1]);
    }
};

struct Sweep {
    const int n, q;
    const bool skip;
    int next;
    vector<int> face;
    vector<Slice> reducer;
    vector<int> tails;
    vector<uint64_t> scratch;
    Relations known;
    const double* birth;
    vector<unsigned char> killed;
    vector<Event> events;
    uint64_t paths=0,dropped=0,xorLow=0,xorHigh=0,nstored=0;
    Sweep(int n_,int q_,int cap,bool skip_,const double* b):
        n(n_),q(q_),skip(skip_),next(q),face(n*n*n,-2),reducer(cap),
        scratch((cap+63)/64),known(skip?cap:0),birth(b),killed(q_,0) {
        tails.reserve(4*cap);
    }
    int& slot(int i,int j,int k) { return face[(i*n+j)*n+k]; }
    int id(int i,int j,int k) {
        int& s=slot(i,j,k);
        if (s==-2) {
            if (next>=int(reducer.size())) throw std::length_error("face capacity");
            s=next++;
        }
        return s;
    }
    void toggle(int i) { scratch[i>>6]^=uint64_t(1)<<(i&63); }
    void column(int a,int b,int c,int d,int step,double time) {
        ++paths;
        // Match _faces exactly. The order of first appearance of missing
        // triples determines their pivot order. Repeated neighbours vanish.
        const int x=id(b,c,d), y=id(a,b,c);
        const int z=(a==c)?-1:id(a,c,d);
        const int w=(b==d)?-1:id(a,b,d);
        if (skip && known.cancels(x,y,z,w)) { ++dropped; return; }
        int top=std::max(std::max(x,y),std::max(z,w));
        if (top<0) return;
        if (x>=0) toggle(x);
        if (y>=0) toggle(y);
        if (z>=0) toggle(z);
        if (w>=0) toggle(w);
        // One mutable bitset, immutable sparse tails. Every update strictly
        // decreases the leading row so that higher words need no reset.
        int block=top>>6;
        while (true) {
            while (block>=0 && scratch[block]==0) --block;
            if (block<0) return;
            int p=64*block+highest(scratch[block]);
            toggle(p);
            Slice& r=reducer[p];
            if (r.start<0) {
                r.start=int(tails.size());
                for (int j=block;j>=0;--j) {
                    auto bits=scratch[j];
                    while (bits) {
                        int t=highest(bits);
                        tails.push_back(64*j+t);
                        bits^=uint64_t(1)<<t;
                    }
                    scratch[j]=0;
                }
                r.end=int(tails.size());
                ++nstored;
                if (skip) known.learn(p,tails.data()+r.start,r.end-r.start);
                if (p<q) {
                    if (birth[p]<0 || killed[p]) throw std::logic_error("not a birth");
                    killed[p]=1;
                    if (birth[p]<time)
                        events.push_back({p,step,r.start,r.end});
                }
                return;
            }
            if (p<q) ++xorLow; else ++xorHigh;
            for (int j=r.start;j<r.end;++j) toggle(tails[j]);
        }
    }
};


static PyObject* pack(const Sweep& r, bool want) {
    PyObject* events = PyList_New(0);
    if (!events) return nullptr;
    for (const auto& ev : r.events) {
        const int len = want ? ev.end-ev.start : 0;
        PyObject* tail = PyBytes_FromStringAndSize(
            len ? reinterpret_cast<const char*>(r.tails.data()+ev.start) : "", len*sizeof(int));
        if (!tail) { Py_DECREF(events); return nullptr; }
        PyObject* item = Py_BuildValue("(iiN)",ev.pivot,ev.step,tail);
        if (!item || PyList_Append(events,item)<0) {
            Py_XDECREF(item); Py_DECREF(events); return nullptr;
        }
        Py_DECREF(item);
    }
    return Py_BuildValue("(Ny#(KKKKKKi))",events,
        r.q ? reinterpret_cast<const char*>(r.killed.data()) : "", Py_ssize_t(r.q),
        (unsigned long long)r.paths, (unsigned long long)r.dropped,
        (unsigned long long)r.xorLow, (unsigned long long)r.xorHigh,
        (unsigned long long)r.nstored, (unsigned long long)r.tails.size(),r.next-r.q);
}

template<class T> static vector<T> unpack(const char* ptr, Py_ssize_t len) {
    vector<T> result(len/sizeof(T));
    if (len) std::memcpy(result.data(),ptr,len);
    return result;
}

static PyObject* sweep3(PyObject*, PyObject* args) {
    static_assert(sizeof(int)==4 && sizeof(double)==8);
    int n,skip,want;
    const char *ep,*tp,*fp,*ip,*bp;
    Py_ssize_t el,tl,fl,il,bl;
    if (!PyArg_ParseTuple(args,"iy#y#y#y#y#pp",&n,&ep,&el,&tp,&tl,&fp,&fl,&ip,&il,&bp,&bl,&skip,&want))
        return nullptr;
    if (n<1 || n>128 || el<0 || el>8*n*n || el%8 || el!=tl || il<0 || il>4*n*n*n ||
        il%4 || fl!=3*il || bl<0 || bl%8 || bl>2*il) {
        PyErr_SetString(PyExc_ValueError,"Invalid terminal buffer dimensions");
        return nullptr;
    }
    const int ne=int(tl/8),nf=int(il/4),q=int(bl/8);
    try {
        const auto edges=unpack<int>(ep,el);
        const auto time=unpack<double>(tp,tl);
        const auto triples=unpack<int>(fp,fl);
        const auto ids=unpack<int>(ip,il);
        const auto birth=unpack<double>(bp,bl);
        vector<vector<int>> in(n),out(n);
        vector<bool> seen(n*n);
        auto good=[n](int i){return i>=0 && i<n;};
        for (int k=0;k<ne;++k) {
            int i=edges[2*k],j=edges[2*k+1];
            if (!good(i)||!good(j)||i==j||seen[i*n+j])
                throw std::invalid_argument("Invalid edge");
            seen[i*n+j]=true;
        }
        Sweep r(n,q,n*n*n,skip!=0,birth.data());
        for (int k=0;k<nf;++k) {
            int a=triples[3*k],b=triples[3*k+1],c=triples[3*k+2];
            if (!good(a)||!good(b)||!good(c)||ids[k]<-1||ids[k]>=q)
                throw std::invalid_argument("Invalid face");
            r.slot(a,b,c)=ids[k];
        }
        for (int k=0;k<ne;++k) {
            int u=edges[2*k],v=edges[2*k+1];
            in[v].push_back(u); out[u].push_back(v);
            for (int a:out[v]) for (int b:out[a]) r.column(u,v,a,b,k,time[k]);
            for (int a:in[u]) for (int b:out[v]) r.column(a,u,v,b,k,time[k]);
            for (int b:in[u]) for (int a:in[b])
                if (a!=u || b!=v) r.column(a,b,u,v,k,time[k]);
        }
        return pack(r,want!=0);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& exc) {
        PyErr_SetString(PyExc_RuntimeError,exc.what());
        return nullptr;
    }
}

static PyMethodDef methods[] = {
    {"reduce", sweep3, METH_VARARGS, "Reduce ordered three-path boundaries."},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_sweep", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__sweep(void) { return PyModule_Create(&module); }
