/* Drives scipy's LSODA as solve_ivp does: one step per call (itask=5, tcrit=t_end),
 * full internally generated Jacobian (jt=2), one recorded output per accepted step. */
#include <stdlib.h>
#include <string.h>
#include "lsoda/lsoda.h"

typedef void (*ModelFn)(int, double, double *, double *, double *);
static ModelFn g_model;
static double *g_pars;
static int g_n_steps;
static double *g_out;
static int g_cap;

void lsoda_set_model(ModelFn fn) { g_model = fn; }
int lsoda_n_steps(void) { return g_n_steps; }

static void thunk(int *neq, double *t, double *y, double *ydot) {
    g_model(*neq, *t, y, ydot, g_pars);
}

static void record(int n, double t, const double *y) {
    if (g_n_steps == g_cap) {
        g_cap = g_cap ? 2 * g_cap : 1000;
        g_out = realloc(g_out, sizeof(double) * (size_t)g_cap * (size_t)(n + 1));
    }
    double *row = g_out + (size_t)g_n_steps * (size_t)(n + 1);
    row[0] = t;
    memcpy(row + 1, y, sizeof(double) * (size_t)n);
    g_n_steps++;
}

int run_lsoda(int n, double t0, double t_end, double *y, double *pars, double rtol,
              double atol, double h0, int nmax) {
    (void)nmax;
    int lrw = 22 + 9 * n + n * n, lrn = 20 + 16 * n, liw = 20 + n;
    if (lrn > lrw) lrw = lrn;
    double *rwork = calloc((size_t)lrw, sizeof(double));
    int *iwork = calloc((size_t)liw, sizeof(int));
    rwork[0] = t_end;
    rwork[4] = h0;
    iwork[5] = 500;
    iwork[7] = 12;
    iwork[8] = 5;
    g_pars = pars;
    g_n_steps = 0;
    lsoda_common_struct_t S;
    memset(&S, 0, sizeof S);
    double t = t0, tout = t_end;
    int itask = 5, istate = 1, iopt = 1;
    while (t < t_end) {
        lsoda(thunk, n, y, &t, &tout, 1, &rtol, &atol, &itask, &istate, &iopt, rwork, lrw,
              iwork, liw, NULL, 2, &S);
        if (istate < 0) break;
        record(n, t, y);
    }
    free(rwork);
    free(iwork);
    free(g_out);
    g_out = NULL;
    g_cap = 0;
    return istate < 0 ? istate : 1;
}
