/* Counts RHS evaluations without touching the vendored wrapper, which frees
 * IWORK (and with it the solver's own counters) before returning. */
typedef void (*ModelFn)(int, double, double *, double *, double *);
static ModelFn inner;
static long count;

void shim_set(ModelFn fn) { inner = fn; count = 0; }
long shim_count(void) { return count; }
void shim_fcn(int n, double t, double *y, double *dydt, double *pars) {
    count++;
    inner(n, t, y, dydt, pars);
}
