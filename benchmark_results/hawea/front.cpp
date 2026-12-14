// Fixed-graph multifrontal LU. The caller supplies SciPy's LP64 BLAS functions.
// In each front the leading block is eliminated with partial row pivoting.
#include <algorithm>
#include <vector>
using std::vector;
using D = double;
using F = void (*)(int *, int *, D *, int *, int *, int *);
using T = void (*)(char *, char *, char *, char *, int *, int *, D *, D *,
                   int *, D *, int *);
using M = void (*)(char *, char *, int *, int *, int *, D *, D *, int *, D *,
                   int *, D *, D *, int *);
struct Front {
  int k, n, b;
  vector<int> ids, idx, ptr, piv, child, put;
  vector<D> a;
  Front(int size, int length, int *rows)
      : k(size), n(length), b(n - k), ids(rows, rows + n), piv(k), a(n * n) {}
};
struct Engine {
  F lu;
  T tri;
  M mul;
  int nn;
  vector<Front> tree;
  vector<int> temp;
  vector<D> w;
  D one = 1., neg = -1.;
  char N = 'N', left = 'L', right = 'R', unit = 'U', upper = 'U', lower = 'L';
  Engine(int n, F f, T t, M m) : lu(f), tri(t), mul(m), nn(n), temp(n, -1) {}
  void add(int k, int n, int *rows, int nchild, int *children, int npos,
           int *src, int *i, int *j) {
    tree.emplace_back(k, n, rows);
    auto &p = tree.back();
    for (int h = 0; h < n; h++)
      temp[rows[h]] = h;
    for (int h = 0; h < npos; h++) {
      p.idx.push_back(src[h]);
      p.ptr.push_back(temp[i[h]] + n * temp[j[h]]);
    }
    for (int c = 0; c < nchild; c++) {
      p.child.push_back(children[c]);
      Front &q = tree[children[c]];
      for (int h = q.k; h < q.n; h++)
        p.put.push_back(temp[q.ids[h]]);
    }
  }
  int factor(const D *val) {
    for (auto &p : tree) {
      int k = p.k, n = p.n, b = p.b;
      D *a = p.a.data(), *u = a + n * k, *l = a + k;
      std::fill(p.a.begin(), p.a.end(), 0.);
      for (int h = 0; h < (int)p.idx.size(); h++)
        a[p.ptr[h]] += val[p.idx[h]];
      // Assemble the Schur complements passed up by both child fronts.
      int pos = 0;
      for (auto c : p.child) {
        auto &q = tree[c];
        if (q.b == 0)
          continue;
        int *dest = p.put.data() + pos;
        for (int j = 0; j < q.b; j++) {
          D *d = a + n * dest[j], *s = q.a.data() + (q.k + j) * q.n + q.k;
          for (int i = 0; i < q.b; i++)
            d[dest[i]] += s[i];
        }
        pos += q.b;
      }
      int info = 0;
      lu(&k, &k, a, &n, p.piv.data(), &info);
      if (info)
        return info;
      if (!b)
        continue;
      for (int j = 0; j < b; j++)
        for (int i = 0; i < k; i++)
          std::swap(u[j * n + i], u[j * n + p.piv[i] - 1]);
      // A = P^-1 LU, U12 = L^-1 P B, L21 = C U^-1.
      tri(&left, &lower, &N, &unit, &k, &b, &one, a, &n, u, &n);
      tri(&right, &upper, &N, &N, &b, &k, &one, a, &n, l, &n);
      mul(&N, &N, &b, &b, &k, &neg, l, &n, u, &n, &one, u + k, &n);
    }
    return 0;
  }
  void apply(D *x, int nrhs, bool back) {
    for (int g = 0; g < (int)tree.size(); g++) {
      auto &p = tree[back ? tree.size() - 1 - g : g];
      int k = p.k, n = p.n, b = p.b;
      D *a = p.a.data();
      w.resize(n * nrhs);
      for (int r = 0; r < nrhs; r++) {
        D *y = w.data() + n * r;
        for (int i = 0; i < n; i++)
          y[i] = x[r * nn + p.ids[i]];
        if (!back)
          for (int i = 0; i < k; i++)
            std::swap(y[i], y[p.piv[i] - 1]);
      }
      D *z = w.data();
      // Forward substitution visits children first. Back substitution
      // visits parents first, with the interface solution already in x.
      if (!back) {
        tri(&left, &lower, &N, &unit, &k, &nrhs, &one, a, &n, z, &n);
        if (b)
          mul(&N, &N, &b, &nrhs, &k, &neg, a + k, &n, z, &n, &one, z + k, &n);
      } else {
        if (b)
          mul(&N, &N, &k, &nrhs, &b, &neg, a + n * k, &n, z + k, &n, &one, z,
              &n);
        tri(&left, &upper, &N, &N, &k, &nrhs, &one, a, &n, z, &n);
      }
      for (int r = 0; r < nrhs; r++)
        for (int i = 0; i < (back ? k : n); i++)
          x[r * nn + p.ids[i]] = w[n * r + i];
    }
  }
};
extern "C" {
Engine *init_engine(int n, F f, T t, M m) { return new Engine(n, f, t, m); }
void release_engine(Engine *e) { delete e; }
void add(Engine *e, int k, int n, int *r, int nc, int *ch, int np, int *v,
         int *i, int *j) {
  e->add(k, n, r, nc, ch, np, v, i, j);
}
int factor(Engine *e, double *val) { return e->factor(val); }
void apply(Engine *e, double *x, int nrhs) {
  e->apply(x, nrhs, false);
  e->apply(x, nrhs, true);
}
}
