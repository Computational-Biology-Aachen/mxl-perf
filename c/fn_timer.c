/* Times single RHS / Jacobian evaluations in C (no ctypes per call), and counts the
 * calls a solver makes, by standing in front of the compiled functions.
 * Built as a shared library by mxl_perf.jac_native. */
#include <stdint.h>
#include <time.h>

typedef void (*ModelFn)(int, double, const double *, double *, const double *);
typedef void (*JacLdFn)(int, double, const double *, double *, int, const double *);

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Seconds per call, ModelFn signature (Native's model and Jacobian, codegen_c's fcn). */
double time_model(intptr_t fn, int n, const double *y, double *out, const double *pars, long reps) {
    ModelFn f = (ModelFn)fn;
    f(n, 0.0, y, out, pars);
    double t0 = now();
    for (long i = 0; i < reps; i++) f(n, 0.0, y, out, pars);
    return (now() - t0) / (double)reps;
}

/* Seconds per call of codegen_c's `jac(n, t, y, dfy, ld, pars)`. */
double time_jac_ld(intptr_t fn, int n, const double *y, double *out, const double *pars, long reps) {
    JacLdFn f = (JacLdFn)fn;
    f(n, 0.0, y, out, n, pars);
    double t0 = now();
    for (long i = 0; i < reps; i++) f(n, 0.0, y, out, n, pars);
    return (now() - t0) / (double)reps;
}

static ModelFn real_f, real_j;
static long n_f, n_j;

void shim_set(intptr_t f, intptr_t j) {
    real_f = (ModelFn)f;
    real_j = (ModelFn)j;
    n_f = n_j = 0;
}
long shim_nf(void) { return n_f; }
long shim_nj(void) { return n_j; }
void shim_f(int n, double t, const double *y, double *out, const double *pars) {
    n_f++;
    real_f(n, t, y, out, pars);
}
void shim_j(int n, double t, const double *y, double *out, const double *pars) {
    n_j++;
    real_j(n, t, y, out, pars);
}
