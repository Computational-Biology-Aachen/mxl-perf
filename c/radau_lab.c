/* Runs Hairer's RADAU5 with explicit tuning parameters and reports its own counters.
 * usage: radau_lab INPUT T_END RTOL ATOL SAMPLES BUDGET_S [key=value ...]
 * Keys: thet fnewt quot1 quot2 safe facl facr nit startn pred hess growth anjac. Unset keeps Hairer's default. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "f2c.h"

extern int radau5_(integer *, U_fp, doublereal *, doublereal *, doublereal *, doublereal *, doublereal *,
                   doublereal *, integer *, U_fp, integer *, integer *, integer *, U_fp, integer *, integer *,
                   integer *, U_fp, integer *, doublereal *, integer *, integer *, integer *, doublereal *,
                   integer *, integer *);
void fcn(int, double, const double *, double *, const double *);
extern double radau5_jac_growth;
#ifdef ANALYTIC_JAC
void jac(int, double, const double *, double *, int, const double *);
static int jac_d(integer *n, doublereal *x, doublereal *y, doublereal *dfy, integer *ldfy, doublereal *rpar, integer *ipar) {
    (void)ipar;
    jac((int)*n, *x, y, dfy, (int)*ldfy, rpar);
    return 0;
}
#else
static int jac_d(void) { return 0; }
#endif

static int fcn_d(integer *n, doublereal *x, doublereal *y, doublereal *f, doublereal *rpar, integer *ipar) {
    (void)ipar;
    fcn((int)*n, *x, y, f, rpar);
    return 0;
}
static int nomas(void) { return 0; }
static int solout(integer *nr, doublereal *xold, doublereal *x, doublereal *y, doublereal *cont, integer *lrc,
                  integer *n, doublereal *rpar, integer *ipar, integer *irtrn) {
    *irtrn = 1;
    return 0;
}
static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static int cmp(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}

int main(int argc, char **argv) {
    double t_end = atof(argv[2]), rtol = atof(argv[3]), atol = atof(argv[4]);
    int samples = atoi(argv[5]);
    double budget = atof(argv[6]);
    FILE *in = fopen(argv[1], "r");
    int n, np;
    if (!in || fscanf(in, "%d %d", &n, &np) != 2) return 3;
    double *y0 = malloc(sizeof(double) * n), *y = malloc(sizeof(double) * n), *pars = malloc(sizeof(double) * (np + 1));
    for (int i = 0; i < n; i++) if (fscanf(in, "%lf", &y0[i]) != 1) return 3;
    for (int i = 0; i < np; i++) if (fscanf(in, "%lf", &pars[i]) != 1) return 3;
    fclose(in);

    integer N = n, itol = 0, ijac = 0, mljac = n, mujac = n, imas = 0, mlmas = n, mumas = n, iout = 1, idid = 0, ipar = 0;
    integer lwork = 4 * N * N + 12 * N + 20, liwork = 3 * N + 20;
    doublereal *work = malloc(sizeof(doublereal) * lwork);
    integer *iwork = malloc(sizeof(integer) * liwork);
    double thet = 0, fnewt = 0, quot1 = 0, quot2 = 0, safe = 0, facl = 0, facr = 0;
    int nit = 0, startn = 0, pred = 0, hess = 0;
    for (int i = 7; i < argc; i++) {
        char *eq = strchr(argv[i], '=');
        double v = atof(eq + 1);
        size_t k = (size_t)(eq - argv[i]);
#define KEY(NAME) (k == strlen(#NAME) && !strncmp(argv[i], #NAME, k))
        if (KEY(thet)) thet = v; else if (KEY(fnewt)) fnewt = v; else if (KEY(quot1)) quot1 = v;
        else if (KEY(quot2)) quot2 = v; else if (KEY(safe)) safe = v; else if (KEY(facl)) facl = v;
        else if (KEY(facr)) facr = v; else if (KEY(nit)) nit = (int)v; else if (KEY(startn)) startn = (int)v;
        else if (KEY(pred)) pred = (int)v; else if (KEY(hess)) hess = (int)v; else if (KEY(growth)) radau5_jac_growth = v; else if (KEY(anjac)) ijac = (integer)v; else return 4;
    }
#define ONCE() do { \
        memset(work, 0, sizeof(doublereal) * lwork); memset(iwork, 0, sizeof(integer) * liwork); \
        memcpy(y, y0, sizeof(double) * n); \
        iwork[0] = hess; iwork[1] = 2000000; iwork[2] = nit; iwork[3] = startn; iwork[7] = pred; \
        work[1] = safe; work[2] = thet; work[3] = fnewt; work[4] = quot1; work[5] = quot2; work[7] = facl; work[8] = facr; \
        doublereal x = 0, h = 0, xe = t_end, rt = rtol, at = atol; \
        radau5_(&N, (U_fp)fcn_d, &x, y, &xe, &h, &rt, &at, &itol, (U_fp)jac_d, &ijac, &mljac, &mujac, (U_fp)nomas, \
                &imas, &mlmas, &mumas, (U_fp)solout, &iout, work, &lwork, iwork, &liwork, pars, &ipar, &idid); \
    } while (0)
    ONCE();
    double t0 = now();
    ONCE();
    double single = now() - t0;
    long batch = single >= 0.005 ? 1 : (long)(0.005 / (single > 1e-7 ? single : 1e-7)) + 1;
    double *res = malloc(sizeof(double) * samples);
    int got = 0;
    double started = now();
    for (int i = 0; i < samples; i++) {
        if (i >= 3 && now() - started > budget) break;
        t0 = now();
        for (long b = 0; b < batch; b++) ONCE();
        res[got++] = (now() - t0) / (double)batch;
    }
    qsort(res, got, sizeof(double), cmp);
    printf("{\"idid\":%d,\"median_s\":%.9e,\"nfcn\":%d,\"njac\":%d,\"nstep\":%d,\"naccpt\":%d,\"nrejct\":%d,\"ndec\":%d,\"nsol\":%d,\"y_end\":[",
           (int)idid, res[got / 2], (int)iwork[13], (int)iwork[14], (int)iwork[15], (int)iwork[16], (int)iwork[17], (int)iwork[18], (int)iwork[19]);
    for (int i = 0; i < n; i++) printf("%s%.17g", i ? "," : "", y[i]);
    printf("]}\n");
    return 0;
}
