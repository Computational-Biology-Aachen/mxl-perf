/* Pure-C timing driver: no Python in the process. C0/C1 run here.
 * usage: driver SOLVER INPUT T_END RTOL ATOL SAMPLES BUDGET_S NMAX
 * INPUT is text: n npars, then y0, then pars. Prints a JSON result. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*ModelFn)(int, double, double *, double *, double *);
void set_model_fn_ptr(ModelFn);
void init_output(int, int);
void free_output(void);
int get_out_n(void);
int run_radau5(int, double, double, double *, double *, double, double, double, int);
int run_dop853(int, double, double, double *, double *, double, double, double, int);
int run_dopri5(int, double, double, double *, double *, double, double, double, int);
int run_lsoda(int, double, double, double *, double *, double, double, double, int);
void lsoda_set_model(ModelFn);
int lsoda_n_steps(void);
void fcn(int, double, const double *, double *, const double *);
void shim_set(ModelFn);
long shim_count(void);
void shim_fcn(int, double, double *, double *, double *);

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 9) return 2;
    const char *solver = argv[1];
    double t_end = atof(argv[3]), rtol = atof(argv[4]), atol = atof(argv[5]);
    int samples = atoi(argv[6]);
    double budget = atof(argv[7]);
    int nmax = atoi(argv[8]);
    int (*run)(int, double, double, double *, double *, double, double, double, int) =
        !strcmp(solver, "lsoda") ? run_lsoda : !strcmp(solver, "radau5") ? run_radau5 : !strcmp(solver, "dop853") ? run_dop853 : run_dopri5;

    FILE *in = fopen(argv[2], "r");
    int n, np;
    if (!in || fscanf(in, "%d %d", &n, &np) != 2) return 3;
    double *y0 = malloc(sizeof(double) * n), *y = malloc(sizeof(double) * n);
    double *dy = malloc(sizeof(double) * n), *pars = malloc(sizeof(double) * (np + 1));
    for (int i = 0; i < n; i++) if (fscanf(in, "%lf", &y0[i]) != 1) return 3;
    for (int i = 0; i < np; i++) if (fscanf(in, "%lf", &pars[i]) != 1) return 3;
    fclose(in);

    int idid = 0, steps = 0, is_lsoda = !strcmp(solver, "lsoda");
#define ONCE(FN) do { \
        memcpy(y, y0, sizeof(double) * n); \
        set_model_fn_ptr((ModelFn)(FN)); \
        lsoda_set_model((ModelFn)(FN)); \
        init_output(1000, n); \
        idid = run(n, 0.0, t_end, y, pars, rtol, atol, 0.0, nmax); \
        steps = is_lsoda ? lsoda_n_steps() : get_out_n(); \
        free_output(); \
    } while (0)

    ONCE(fcn);
    double t0 = now();
    ONCE(fcn);
    double single = now() - t0;
    long batch = single >= 0.005 ? 1 : (long)(0.005 / (single > 1e-7 ? single : 1e-7)) + 1;

    double *res = malloc(sizeof(double) * samples);
    int got = 0;
    double started = now();
    for (int i = 0; i < samples; i++) {
        if (i >= 3 && now() - started > budget) break;
        t0 = now();
        for (long b = 0; b < batch; b++) ONCE(fcn);
        res[got++] = (now() - t0) / (double)batch;
    }

    memcpy(y, y0, sizeof(double) * n);
    long calls = 2000000;
    t0 = now();
    for (long i = 0; i < calls; i++) {
        fcn(n, 0.0, y, dy, pars);
        __asm__ volatile("" : : : "memory");
    }
    double rhs_ns = (now() - t0) / (double)calls * 1e9;

    shim_set((ModelFn)fcn);
    ONCE(shim_fcn);
    /* ru_maxrss survives exec, so it would report the parent Python process. */
    long hwm_kb = 0;
    char line[256];
    FILE *st = fopen("/proc/self/status", "r");
    while (st && fgets(line, sizeof line, st))
        if (sscanf(line, "VmHWM: %ld", &hwm_kb) == 1) break;
    if (st) fclose(st);

    printf("{\"idid\":%d,\"n_steps\":%d,\"nfev\":%ld,\"batch\":%ld,\"rhs_ns\":%.3f,\"peak_rss_kb\":%ld,\"samples_s\":[",
           idid, steps, shim_count(), batch, rhs_ns, hwm_kb);
    for (int i = 0; i < got; i++) printf("%s%.9e", i ? "," : "", res[i]);
    printf("],\"y_end\":[");
    for (int i = 0; i < n; i++) printf("%s%.17g", i ? "," : "", y[i]);
    printf("]}\n");
    return 0;
}
